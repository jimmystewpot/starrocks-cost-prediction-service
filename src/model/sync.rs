use crate::http_client::{CentralHttpClient, SnapshotFetchResponse};
use crate::model::ensemble::{ModelSnapshot, SnapshotInferenceEngine};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Default)]
pub struct SyncCounters {
    pub sync_total: Arc<AtomicU64>,
    pub sync_errors_total: Arc<AtomicU64>,
    pub last_sync_epoch_secs: Arc<AtomicU64>,
}

fn write_snapshot_cache_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("msgpack.tmp");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

pub async fn sync_snapshot_once(
    client: &CentralHttpClient,
    engine: &Arc<SnapshotInferenceEngine>,
    cache_path: Option<&Path>,
    counters: &SyncCounters,
) -> bool {
    let current_etag = engine.current_etag();
    match client.get_snapshot(current_etag.as_deref()).await {
        Ok(SnapshotFetchResponse::NotModified) => {
            if engine.retired_snapshot_count() > 0 {
                let reclaim_engine = engine.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    reclaim_engine.reclaim_retired_snapshots();
                })
                .await;
            }
            false
        }
        Ok(SnapshotFetchResponse::Updated { bytes, etag }) => {
            let cache_path_owned = cache_path.map(Path::to_path_buf);
            let swap_engine = engine.clone();
            let swap_res = tokio::task::spawn_blocking(move || {
                let snapshot: ModelSnapshot = rmp_serde::from_slice(&bytes)?;
                let version = snapshot.model_version;
                // Build ReadOnlySnapshot and drop the previous Arc<ReadOnlySnapshot> on the
                // blocking pool so Tokio async /predict_csv workers are never stalled.
                swap_engine.swap_snapshot(snapshot, etag);
                if let Some(ref path) = cache_path_owned
                    && let Err(err) = write_snapshot_cache_atomic(path, &bytes)
                {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "failed to write local snapshot cache"
                    );
                }
                Ok::<u64, rmp_serde::decode::Error>(version)
            })
            .await;

            match swap_res {
                Ok(Ok(version)) => {
                    counters.sync_total.fetch_add(1, Ordering::Relaxed);
                    let now_secs = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    counters
                        .last_sync_epoch_secs
                        .store(now_secs, Ordering::Relaxed);
                    tracing::info!(
                        model_version = version,
                        "hot-swapped sidecar model snapshot from central"
                    );
                    true
                }
                Ok(Err(err)) => {
                    counters.sync_errors_total.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        error = %err,
                        "received corrupt model snapshot from central; retaining previous snapshot"
                    );
                    false
                }
                Err(err) => {
                    counters.sync_errors_total.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(error = %err, "snapshot decode task panicked");
                    false
                }
            }
        }
        Err(err) => {
            counters.sync_errors_total.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                error = %err,
                "failed to poll central model snapshot; retaining previous snapshot"
            );
            false
        }
    }
}

pub async fn run_snapshot_sync_loop(
    client: CentralHttpClient,
    engine: Arc<SnapshotInferenceEngine>,
    cache_path: Option<PathBuf>,
    interval: Duration,
    counters: SyncCounters,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) {
    let poll_interval = interval.max(Duration::from_secs(1));
    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let _ = sync_snapshot_once(&client, &engine, cache_path.as_deref(), &counters).await;
        tokio::select! {
            _ = shutdown_rx.changed() => break,
            _ = tokio::time::sleep(poll_interval) => {},
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppConfig;
    use crate::model::ensemble::ModelSnapshot;
    use crate::model::rls::OnlineRlsCalibrator;
    use axum::{
        Router,
        http::{HeaderMap, StatusCode, header},
        response::IntoResponse,
        routing::get,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn test_snapshot_sync_handles_200_304_and_corrupt_payload() {
        let snap = ModelSnapshot {
            model_version: 3,
            gbdt: None,
            sketch_entries: Vec::new(),
            rls_state: OnlineRlsCalibrator::new().to_state(),
            table_profiles: Vec::new(),
            ingested_samples: 42,
            live_q_error_ewma: 0.25,
        };
        let valid_bytes = rmp_serde::to_vec(&snap).unwrap();
        let etag = "\"v3-r1-abcdef\"".to_string();

        let call_num = Arc::new(AtomicUsize::new(0));
        let c = call_num.clone();
        let vb = valid_bytes.clone();
        let et = etag.clone();

        let app = Router::new().route(
            "/v1/models/snapshot",
            get(move |headers: HeaderMap| {
                let c = c.clone();
                let vb = vb.clone();
                let et = et.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::SeqCst);
                    if n == 2 {
                        return (
                            StatusCode::OK,
                            [(header::ETAG, "\"v4-r1-corrupt\"")],
                            b"corrupt-msgpack".to_vec(),
                        )
                            .into_response();
                    }
                    if headers
                        .get(header::IF_NONE_MATCH)
                        .and_then(|v| v.to_str().ok())
                        == Some(et.as_str())
                    {
                        return (StatusCode::NOT_MODIFIED, [(header::ETAG, et)]).into_response();
                    }
                    (
                        StatusCode::OK,
                        [
                            (header::CONTENT_TYPE, "application/x-msgpack".to_string()),
                            (header::ETAG, et),
                        ],
                        vb,
                    )
                        .into_response()
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let cache_path = dir.path().join("snapshot.msgpack");
        let engine = SnapshotInferenceEngine::new(AppConfig::default());
        let client =
            CentralHttpClient::new(format!("http://{addr}"), None, Duration::from_secs(5)).unwrap();
        let counters = SyncCounters::default();

        // 1. First sync -> 200 OK, swaps snapshot, writes cache
        assert!(sync_snapshot_once(&client, &engine, Some(&cache_path), &counters).await);
        assert_eq!(engine.status().model_version, 3);
        assert_eq!(engine.status().ingested_samples, 42);
        assert_eq!(engine.current_etag().as_deref(), Some(etag.as_str()));
        assert_eq!(counters.sync_total.load(Ordering::Relaxed), 1);
        assert!(counters.last_sync_epoch_secs.load(Ordering::Relaxed) > 0);
        assert!(cache_path.exists());

        // 2. Second sync -> 304 Not Modified
        assert!(!sync_snapshot_once(&client, &engine, Some(&cache_path), &counters).await);
        assert_eq!(counters.sync_total.load(Ordering::Relaxed), 1);
        assert_eq!(counters.sync_errors_total.load(Ordering::Relaxed), 0);

        // 3. Third sync -> corrupt payload -> error incremented, previous snapshot preserved
        assert!(!sync_snapshot_once(&client, &engine, Some(&cache_path), &counters).await);
        assert_eq!(counters.sync_errors_total.load(Ordering::Relaxed), 1);
        assert_eq!(engine.status().model_version, 3);
        assert_eq!(engine.current_etag().as_deref(), Some(etag.as_str()));

        server.abort();
    }
}
