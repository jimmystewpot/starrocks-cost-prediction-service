use crate::api::{AppState, build_router, build_split_routers};
use crate::config::{AppConfig, ServiceMode};
use crate::http_client::CentralHttpClient;
use crate::ingest::forwarder::{ForwarderConfig, run_forwarder_loop};
use crate::ingest::tailer::{FileTailer, MAX_LINES_PER_POLL};
use crate::model::ensemble::RetrainReport;
use crate::model::sync::run_snapshot_sync_loop;
use crate::storage::sqlite::StorageError;
use std::future::Future;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};

pub struct NoDelayTcpListener(pub TcpListener);

impl axum::serve::Listener for NoDelayTcpListener {
    type Io = TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.0.accept().await {
                Ok((stream, addr)) => {
                    let _ = stream.set_nodelay(true);
                    return (stream, addr);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "TCP accept error; retrying");
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> tokio::io::Result<Self::Addr> {
        self.0.local_addr()
    }
}

pub async fn run_retrain_iteration(state: &Arc<AppState>) -> Result<RetrainReport, StorageError> {
    let Some(engine) = state.engine.local_engine().cloned() else {
        return Ok(RetrainReport {
            promoted: false,
            model_version: state.engine.status().model_version,
            training_samples: 0,
            holdout_metrics: Default::default(),
        });
    };
    let state_for_refresh = state.clone();
    let report = tokio::task::spawn_blocking(move || {
        let report = engine.retrain_and_promote()?;
        if report.promoted {
            let _ = state_for_refresh.refresh_published_snapshot();
        }
        Ok::<_, StorageError>(report)
    })
    .await
    .map_err(|err| StorageError::Io(std::io::Error::other(err)))??;
    if report.promoted {
        tracing::info!(
            model_version = report.model_version,
            training_samples = report.training_samples,
            pinball_p90 = report.holdout_metrics.pinball_p90,
            "promoted challenger GBDT model set"
        );
    }
    Ok(report)
}

pub async fn run_tailer_iteration(log_path: &Path, state: &Arc<AppState>) -> std::io::Result<u64> {
    let (Some(engine), Some(store)) = (
        state.engine.local_engine().cloned(),
        state.engine.local_store().cloned(),
    ) else {
        return Ok(0);
    };
    let poll_path = log_path.to_path_buf();
    let poll_state = state.clone();
    tokio::task::spawn_blocking(move || {
        if !poll_path.exists() {
            return Ok(0);
        }
        let mut ingested = 0_u64;
        if let Some(batch) =
            FileTailer::read_batch_with_limit(&poll_path, &store, MAX_LINES_PER_POLL)?
        {
            if !batch.samples.is_empty() {
                ingested = batch.samples.len() as u64;
                let should_retrain = engine
                    .observe_executions_batch(&batch.samples)
                    .map_err(std::io::Error::other)?;
                poll_state
                    .ingest_features_total
                    .fetch_add(ingested, Ordering::Relaxed);
                if should_retrain {
                    poll_state.retrain_notify.notify_one();
                }
            }
            FileTailer::commit_batch(&poll_path, &store, &batch)?;
        }
        Ok(ingested)
    })
    .await
    .map_err(std::io::Error::other)?
}

pub fn spawn_background_tasks(
    state: Arc<AppState>,
    shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> Vec<tokio::task::JoinHandle<()>> {
    let mut handles = Vec::new();

    match state.config.mode {
        ServiceMode::Standalone | ServiceMode::Central => {
            let retrain_interval_secs = state.config.retrain_interval_secs.max(1);
            let publish_interval_secs = state.config.snapshot_publish_interval_secs.max(1);
            let features_log_path = state.config.features_log_path.clone();

            let trainer_state = state.clone();
            let mut trainer_shutdown = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                let mut interval =
                    tokio::time::interval(Duration::from_secs(retrain_interval_secs));
                interval.tick().await;
                loop {
                    tokio::select! {
                        _ = trainer_shutdown.changed() => break,
                        _ = trainer_state.retrain_notify.notified() => {},
                        _ = interval.tick() => {},
                    }
                    if let Err(err) = run_retrain_iteration(&trainer_state).await {
                        tracing::warn!(error = %err, "background retrain failed");
                    }
                }
            }));

            let pub_state = state.clone();
            let mut pub_shutdown = shutdown_rx.clone();
            handles.push(tokio::spawn(async move {
                let mut interval =
                    tokio::time::interval(Duration::from_secs(publish_interval_secs));
                interval.tick().await;
                loop {
                    tokio::select! {
                        _ = pub_shutdown.changed() => break,
                        _ = interval.tick() => {},
                    }
                    let needs_refresh = pub_state
                        .published_snapshot
                        .as_ref()
                        .map(|slot| {
                            let cur = slot.load();
                            let status = pub_state.engine.status();
                            cur.ingested_samples != status.ingested_samples
                                || cur.model_version != status.model_version
                        })
                        .unwrap_or(false);
                    if needs_refresh {
                        let refresh_state = pub_state.clone();
                        match tokio::task::spawn_blocking(move || {
                            refresh_state.refresh_published_snapshot()
                        })
                        .await
                        {
                            Ok(Ok(_)) => {}
                            Ok(Err(err)) => {
                                tracing::warn!(error = %err, "periodic snapshot publish failed");
                            }
                            Err(err) => {
                                tracing::warn!(error = %err, "periodic snapshot publish task panicked");
                            }
                        }
                    }
                }
            }));

            if let Some(log_path) = features_log_path {
                let tailer_state = state;
                let mut tailer_shutdown = shutdown_rx;
                handles.push(tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(Duration::from_secs(2));
                    loop {
                        tokio::select! {
                            _ = tailer_shutdown.changed() => break,
                            _ = ticker.tick() => {},
                        }
                        if let Err(err) = run_tailer_iteration(&log_path, &tailer_state).await {
                            tracing::warn!(
                                path = %log_path.display(),
                                error = %err,
                                "file tailer poll error"
                            );
                        }
                    }
                }));
            }
        }
        ServiceMode::Sidecar => {
            let Some(central_url) = state.config.central_url.clone() else {
                tracing::error!(
                    "sidecar mode missing central_url; background sync/forward disabled"
                );
                return handles;
            };
            let timeout = Duration::from_secs(state.config.http_client_timeout_secs.max(1));
            let client = match CentralHttpClient::new(
                central_url,
                state.config.auth_token.clone(),
                timeout,
            ) {
                Ok(c) => c,
                Err(err) => {
                    tracing::error!(error = %err, "invalid sidecar central_url; background tasks disabled");
                    return handles;
                }
            };

            if let Some(sidecar_engine) = state.engine.sidecar_engine().cloned() {
                let sync_client = client.clone();
                let cache_path = state.config.snapshot_cache_path.clone();
                let poll_interval =
                    Duration::from_secs(state.config.snapshot_poll_interval_secs.max(1));
                let sync_counters = state.sync_counters.clone();
                let sync_shutdown = shutdown_rx.clone();
                handles.push(tokio::spawn(async move {
                    run_snapshot_sync_loop(
                        sync_client,
                        sidecar_engine,
                        cache_path,
                        poll_interval,
                        sync_counters,
                        sync_shutdown,
                    )
                    .await;
                }));
            }

            if let Some(log_path) = state.config.features_log_path.clone() {
                let checkpoint_path = state.config.checkpoint_path.clone().unwrap_or_else(|| {
                    std::env::temp_dir().join("starrocks-cost-predictor-checkpoint.json")
                });
                let fwd_cfg = ForwarderConfig {
                    log_path,
                    checkpoint_path,
                    interval: Duration::from_millis(state.config.forward_interval_ms.max(100)),
                    max_lines: state.config.forward_batch_max_lines.max(1),
                    max_batch_bytes: state.config.forward_batch_max_bytes.max(64),
                };
                let fwd_counters = state.forward_counters.clone();
                handles.push(tokio::spawn(async move {
                    run_forwarder_loop(fwd_cfg, client, fwd_counters, shutdown_rx).await;
                }));
            }
        }
    }

    handles
}

pub async fn serve_with_listeners<F>(
    primary_listener: TcpListener,
    admin_listener: Option<TcpListener>,
    state: Arc<AppState>,
    shutdown_signal: F,
) -> std::io::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let bg_handles = spawn_background_tasks(state.clone(), shutdown_rx.clone());

    let shutdown_tx_for_signal = shutdown_tx.clone();
    tokio::spawn(async move {
        shutdown_signal.await;
        let _ = shutdown_tx_for_signal.send(true);
    });

    let res = if let Some(admin_tcp) = admin_listener {
        let (primary_app, admin_app) = build_split_routers(state.clone());
        let mut p_rx = shutdown_rx.clone();
        let mut a_rx = shutdown_rx.clone();

        let primary_srv = axum::serve(NoDelayTcpListener(primary_listener), primary_app)
            .with_graceful_shutdown(async move {
                if !*p_rx.borrow() {
                    let _ = p_rx.changed().await;
                }
            });
        let admin_srv = axum::serve(NoDelayTcpListener(admin_tcp), admin_app)
            .with_graceful_shutdown(async move {
                if !*a_rx.borrow() {
                    let _ = a_rx.changed().await;
                }
            });
        tokio::try_join!(primary_srv, admin_srv).map(|((), ())| ())
    } else {
        let app = build_router(state.clone());
        let mut p_rx = shutdown_rx.clone();
        axum::serve(NoDelayTcpListener(primary_listener), app)
            .with_graceful_shutdown(async move {
                if !*p_rx.borrow() {
                    let _ = p_rx.changed().await;
                }
            })
            .await
    };

    let _ = shutdown_tx.send(true);
    for handle in bg_handles {
        let _ = handle.await;
    }

    if let Some(local_engine) = state.engine.local_engine() {
        tracing::info!("shutting down; persisting latest model snapshot to SQLite");
        if let Err(err) = local_engine.persist_snapshot() {
            tracing::warn!(error = %err, "failed to persist model snapshot on shutdown");
        }
    }

    res
}

pub async fn serve_with_shutdown<F>(
    listener: TcpListener,
    state: Arc<AppState>,
    shutdown_signal: F,
) -> std::io::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    serve_with_listeners(listener, None, state, shutdown_signal).await
}

pub async fn run_with_config<F>(
    config: AppConfig,
    shutdown_signal: F,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: Future<Output = ()> + Send + 'static,
{
    config
        .validate()
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg))?;

    let mode = config.mode;
    let bind_addr = config.bind_addr.clone();
    let admin_bind_addr = config.admin_bind_addr.clone();
    let state = Arc::new(AppState::new(config)?);

    let primary_listener = TcpListener::bind(&bind_addr).await?;
    let admin_listener = match admin_bind_addr {
        Some(ref addr) => {
            let l = TcpListener::bind(addr).await?;
            tracing::info!(
                mode = mode.as_str(),
                admin_bind_addr = %addr,
                "Admin/metrics listener bound with TCP_NODELAY enabled"
            );
            Some(l)
        }
        None => None,
    };

    tracing::info!(
        mode = mode.as_str(),
        bind_addr = %bind_addr,
        "StarRocks Cost Prediction Service listening with TCP_NODELAY enabled"
    );
    serve_with_listeners(primary_listener, admin_listener, state, shutdown_signal).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppConfig;
    use axum::serve::Listener;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn test_nodelay_tcp_listener_sets_tcp_nodelay_and_graceful_shutdown_persists_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = AppConfig {
            db_path: dir.path().join("runtime_serve.db"),
            ..AppConfig::default()
        };
        let state = Arc::new(AppState::new(cfg).unwrap());

        let direct_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut direct_nodelay = NoDelayTcpListener(direct_listener);
        let direct_addr = direct_nodelay.local_addr().unwrap();
        let client_fut = TcpStream::connect(direct_addr);
        let ((accepted_stream, _), client_res) = tokio::join!(direct_nodelay.accept(), client_fut);
        let _client = client_res.unwrap();
        assert!(accepted_stream.nodelay().unwrap());

        let raw_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let nodelay_listener = NoDelayTcpListener(raw_listener);
        let addr = nodelay_listener.local_addr().unwrap();

        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let server_state = state.clone();
        let server_handle = tokio::spawn(async move {
            serve_with_shutdown(nodelay_listener.0, server_state, async move {
                let _ = rx.await;
            })
            .await
        });

        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(
                b"GET /health_check HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let resp = String::from_utf8_lossy(&buf);
        assert!(resp.contains("200 OK"));
        assert!(resp.ends_with("ok\n"));

        let _ = tx.send(());
        server_handle.await.unwrap().unwrap();

        let saved_blob = state
            .engine
            .local_store()
            .unwrap()
            .load_latest_snapshot_blob()
            .unwrap();
        assert!(saved_blob.is_some());

        // Also exercise run_with_config on an ephemeral port
        let cfg2 = AppConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            db_path: dir.path().join("runtime_cfg2.db"),
            ..AppConfig::default()
        };
        run_with_config(cfg2, async {}).await.unwrap();
    }

    #[tokio::test]
    async fn test_run_tailer_and_retrain_iterations_and_background_tasks() {
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("fe.features.log");
        let cfg = AppConfig {
            db_path: dir.path().join("runtime_bg.db"),
            features_log_path: Some(log_path.clone()),
            min_new_samples_for_retrain: 25,
            retrain_interval_secs: 1,
            ..AppConfig::default()
        };
        let state = Arc::new(AppState::new(cfg).unwrap());

        // Missing file returns Ok(0)
        assert_eq!(run_tailer_iteration(&log_path, &state).await.unwrap(), 0);

        // Write 35 lines to trigger retrain notification
        let mut content = String::new();
        for i in 0..35 {
            let mem = 20_000_000 + i * 1_000_000;
            content.push_str(&format!(
                "digest=d{i}|cpuCostNs=50000000|memCostBytes={mem}|scanBytes=4096000|scanRows=2000|returnRows=50|spilledBytes=0|time=15|state=EOF|catalog=default_catalog|database=db1|tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n"
            ));
        }
        std::fs::write(&log_path, &content).unwrap();

        let ingested = run_tailer_iteration(&log_path, &state).await.unwrap();
        assert_eq!(ingested, 35);
        assert_eq!(state.ingest_features_total.load(Ordering::Relaxed), 35);

        // Subsequent poll with no new lines returns Ok(0)
        assert_eq!(run_tailer_iteration(&log_path, &state).await.unwrap(), 0);

        // Run retrain iteration directly and verify model promotion
        let report = run_retrain_iteration(&state).await.unwrap();
        assert!(report.promoted);
        assert_eq!(report.model_version, 1);

        // Exercise background tasks spawn + notify + clean shutdown (retrain + snapshot publisher + tailer)
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handles = spawn_background_tasks(state.clone(), shutdown_rx);
        assert_eq!(handles.len(), 3);

        state.retrain_notify.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        shutdown_tx.send(true).unwrap();
        for h in handles {
            h.await.unwrap();
        }
    }
}
