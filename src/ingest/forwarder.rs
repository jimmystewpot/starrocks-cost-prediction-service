use crate::http_client::{CentralHttpClient, ForwardResponse};
use crate::ingest::tailer::{FileCheckpointStore, FileTailer, MAX_LINE_BYTES};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

const INITIAL_BACKOFF_SECS: u64 = 1;
const MAX_BACKOFF_SECS: u64 = 60;

#[derive(Clone, Debug)]
pub struct ForwarderConfig {
    pub log_path: PathBuf,
    pub checkpoint_path: PathBuf,
    pub interval: Duration,
    pub max_lines: usize,
    pub max_batch_bytes: usize,
}

#[derive(Clone, Default)]
pub struct ForwarderCounters {
    pub batches_total: Arc<AtomicU64>,
    pub lines_total: Arc<AtomicU64>,
    pub errors_total: Arc<AtomicU64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardOutcome {
    Idle,
    Forwarded { lines: usize, full_batch: bool },
    RetryAfter(Duration),
    Error,
}

pub async fn forward_once(
    cfg: &ForwarderConfig,
    client: &CentralHttpClient,
    counters: &ForwarderCounters,
) -> ForwardOutcome {
    let log_path = cfg.log_path.clone();
    let checkpoint_path = cfg.checkpoint_path.clone();
    let max_lines = cfg.max_lines.max(1);
    let max_batch_bytes = cfg.max_batch_bytes.max(64);

    let batch_res = tokio::task::spawn_blocking(move || {
        if !log_path.exists() {
            return Ok(None);
        }
        let store = FileCheckpointStore::new(checkpoint_path);
        FileTailer::read_raw_lines_batch(
            &log_path,
            &store,
            max_lines,
            max_batch_bytes,
            MAX_LINE_BYTES,
        )
    })
    .await;

    let batch = match batch_res {
        Ok(Ok(Some(batch))) => batch,
        Ok(Ok(None)) => return ForwardOutcome::Idle,
        Ok(Err(err)) => {
            tracing::warn!(
                path = %cfg.log_path.display(),
                error = %err,
                "failed to read fe.features.log batch for forwarding"
            );
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            return ForwardOutcome::Error;
        }
        Err(err) => {
            tracing::warn!(error = %err, "forwarder tailer task panicked");
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            return ForwardOutcome::Error;
        }
    };

    if batch.payload.is_empty() {
        let log_path = cfg.log_path.clone();
        let checkpoint_path = cfg.checkpoint_path.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let store = FileCheckpointStore::new(checkpoint_path);
            FileTailer::commit_raw_batch(&log_path, &store, &batch)
        })
        .await;
        return ForwardOutcome::Idle;
    }

    let line_count = batch.line_count;
    let payload_len = batch.payload.len();
    match client.post_features(batch.payload.clone()).await {
        Ok(ForwardResponse::Accepted) => {
            let log_path = cfg.log_path.clone();
            let checkpoint_path = cfg.checkpoint_path.clone();
            let commit_res = tokio::task::spawn_blocking(move || {
                let store = FileCheckpointStore::new(checkpoint_path);
                FileTailer::commit_raw_batch(&log_path, &store, &batch)
            })
            .await;
            match commit_res {
                Ok(Ok(())) => {
                    counters.batches_total.fetch_add(1, Ordering::Relaxed);
                    counters
                        .lines_total
                        .fetch_add(line_count as u64, Ordering::Relaxed);
                    let full_batch = line_count >= max_lines || payload_len >= max_batch_bytes;
                    ForwardOutcome::Forwarded {
                        lines: line_count,
                        full_batch,
                    }
                }
                Ok(Err(err)) => {
                    tracing::warn!(
                        path = %cfg.checkpoint_path.display(),
                        error = %err,
                        "forwarded batch accepted but failed to commit checkpoint"
                    );
                    counters.errors_total.fetch_add(1, Ordering::Relaxed);
                    ForwardOutcome::Error
                }
                Err(err) => {
                    tracing::warn!(error = %err, "checkpoint commit task panicked");
                    counters.errors_total.fetch_add(1, Ordering::Relaxed);
                    ForwardOutcome::Error
                }
            }
        }
        Ok(ForwardResponse::RateLimited { retry_after_secs }) => {
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            let wait = Duration::from_secs(
                retry_after_secs
                    .unwrap_or(INITIAL_BACKOFF_SECS)
                    .clamp(1, MAX_BACKOFF_SECS),
            );
            tracing::warn!(
                retry_after_secs = wait.as_secs(),
                "central returned 429 Too Many Requests; backing off without advancing checkpoint"
            );
            ForwardOutcome::RetryAfter(wait)
        }
        Ok(ForwardResponse::ServerError(code)) => {
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                status = code,
                "central returned server error on /v1/ingest/features; will retry without advancing checkpoint"
            );
            ForwardOutcome::Error
        }
        Err(err) => {
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                error = %err,
                "failed to forward feature batch to central; will retry without advancing checkpoint"
            );
            ForwardOutcome::Error
        }
    }
}

pub async fn run_forwarder_loop(
    cfg: ForwarderConfig,
    client: CentralHttpClient,
    counters: ForwarderCounters,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) {
    let mut backoff_secs = INITIAL_BACKOFF_SECS;
    let poll_interval = cfg.interval.max(Duration::from_millis(100));

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let sleep_dur = match forward_once(&cfg, &client, &counters).await {
            ForwardOutcome::Forwarded { full_batch, .. } => {
                backoff_secs = INITIAL_BACKOFF_SECS;
                if full_batch {
                    continue;
                }
                poll_interval
            }
            ForwardOutcome::Idle => {
                backoff_secs = INITIAL_BACKOFF_SECS;
                poll_interval
            }
            ForwardOutcome::RetryAfter(wait) => {
                backoff_secs = (backoff_secs * 2).min(MAX_BACKOFF_SECS);
                wait
            }
            ForwardOutcome::Error => {
                let wait = Duration::from_secs(backoff_secs);
                backoff_secs = (backoff_secs * 2).min(MAX_BACKOFF_SECS);
                wait
            }
        };

        tokio::select! {
            _ = shutdown_rx.changed() => break,
            _ = tokio::time::sleep(sleep_dur) => {},
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::tailer::{CheckpointStore, FileCheckpointStore};
    use axum::{
        Router,
        http::{HeaderMap, StatusCode, header},
        response::IntoResponse,
        routing::post,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn test_forwarder_commits_checkpoint_on_200_and_holds_on_503_and_429() {
        let attempt = Arc::new(AtomicUsize::new(0));
        let seen_auth = Arc::new(std::sync::Mutex::new(Vec::<Option<String>>::new()));
        let seen_bodies = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

        let a = attempt.clone();
        let auth_cap = seen_auth.clone();
        let body_cap = seen_bodies.clone();
        let app = Router::new().route(
            "/v1/ingest/features",
            post(move |headers: HeaderMap, body: String| {
                let a = a.clone();
                let auth_cap = auth_cap.clone();
                let body_cap = body_cap.clone();
                async move {
                    let n = a.fetch_add(1, Ordering::SeqCst);
                    auth_cap.lock().unwrap().push(
                        headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string),
                    );
                    body_cap.lock().unwrap().push(body);
                    match n {
                        0 => (StatusCode::SERVICE_UNAVAILABLE, "db error").into_response(),
                        1 => (
                            StatusCode::TOO_MANY_REQUESTS,
                            [(header::RETRY_AFTER, "2")],
                            "busy",
                        )
                            .into_response(),
                        _ => (StatusCode::OK, r#"{"ingested":2,"errors":0}"#).into_response(),
                    }
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("fe.features.log");
        let ckpt_path = dir.path().join("ckpt.json");
        std::fs::write(
            &log_path,
            "digest=d1|memCostBytes=100\ndigest=d2|memCostBytes=200\n",
        )
        .unwrap();

        let cfg = ForwarderConfig {
            log_path: log_path.clone(),
            checkpoint_path: ckpt_path.clone(),
            interval: Duration::from_millis(100),
            max_lines: 100,
            max_batch_bytes: 65_536,
        };
        let client = CentralHttpClient::new(
            format!("http://{addr}"),
            Some("secret-token".to_string()),
            Duration::from_secs(5),
        )
        .unwrap();
        let counters = ForwarderCounters::default();

        // 1. 503 -> Error, checkpoint NOT committed
        assert_eq!(
            forward_once(&cfg, &client, &counters).await,
            ForwardOutcome::Error
        );
        assert_eq!(counters.errors_total.load(Ordering::Relaxed), 1);
        assert_eq!(
            FileCheckpointStore::new(ckpt_path.clone())
                .get_checkpoint(&log_path.to_string_lossy())
                .unwrap(),
            None
        );

        // 2. 429 Retry-After: 2 -> RetryAfter(2s), checkpoint NOT committed
        assert_eq!(
            forward_once(&cfg, &client, &counters).await,
            ForwardOutcome::RetryAfter(Duration::from_secs(2))
        );
        assert_eq!(counters.errors_total.load(Ordering::Relaxed), 2);
        assert_eq!(
            FileCheckpointStore::new(ckpt_path.clone())
                .get_checkpoint(&log_path.to_string_lossy())
                .unwrap(),
            None
        );

        // 3. 200 OK -> Forwarded(2), checkpoint committed
        assert_eq!(
            forward_once(&cfg, &client, &counters).await,
            ForwardOutcome::Forwarded {
                lines: 2,
                full_batch: false
            }
        );
        assert_eq!(counters.batches_total.load(Ordering::Relaxed), 1);
        assert_eq!(counters.lines_total.load(Ordering::Relaxed), 2);
        assert!(
            FileCheckpointStore::new(ckpt_path)
                .get_checkpoint(&log_path.to_string_lossy())
                .unwrap()
                .is_some()
        );

        // 4. Subsequent poll with no new lines -> Idle
        assert_eq!(
            forward_once(&cfg, &client, &counters).await,
            ForwardOutcome::Idle
        );

        // Verify Bearer token was sent on every request
        let auths = seen_auth.lock().unwrap();
        assert_eq!(auths.len(), 3);
        assert!(
            auths
                .iter()
                .all(|h| h.as_deref() == Some("Bearer secret-token"))
        );

        server.abort();
    }
}
