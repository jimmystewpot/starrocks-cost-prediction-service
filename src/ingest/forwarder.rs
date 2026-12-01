use crate::http_client::{CentralHttpClient, ForwardResponse};
use crate::ingest::tailer::{
    CheckpointStore, FileCheckpointStore, FileTailer, MAX_LINE_BYTES, RawTailBatch, file_inode,
};
use std::fs::File;
use std::path::{Path, PathBuf};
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

struct OpenLogFile {
    file: File,
    inode: u64,
    offset: u64,
}

#[derive(Default)]
pub struct ForwarderState {
    pending_batch: Option<RawTailBatch>,
    active_file: Option<OpenLogFile>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardOutcome {
    Idle,
    Forwarded { lines: usize, full_batch: bool },
    RetryAfter(Duration),
    Error,
}

fn read_next_batch_from_state(
    log_path: &Path,
    checkpoint_path: &Path,
    max_lines: usize,
    max_batch_bytes: usize,
    active_file: &mut Option<OpenLogFile>,
) -> std::io::Result<Option<RawTailBatch>> {
    let path_key = log_path.to_string_lossy();
    let store = FileCheckpointStore::new(checkpoint_path.to_path_buf());

    // 1. If we already have an open file descriptor, drain it first (even if rotated away).
    if let Some(open) = active_file.as_mut() {
        let open_len = open.file.metadata()?.len();
        let path_inode = std::fs::metadata(log_path).ok().map(|m| file_inode(&m));
        let rotated = path_inode.is_some_and(|ino| ino != open.inode) || path_inode.is_none();

        if !rotated && open_len < open.offset {
            // In-place truncation (copytruncate): reset offset to 0 on the same inode.
            open.offset = 0;
        }

        if let Some(mut batch) = FileTailer::read_raw_lines_from_open_file(
            &mut open.file,
            open.inode,
            open.offset,
            &path_key,
            max_lines,
            max_batch_bytes,
            MAX_LINE_BYTES,
        )? {
            if rotated && path_inode.is_some() {
                batch.has_more = true;
            }
            return Ok(Some(batch));
        }

        // Current fd is at EOF (or only has an incomplete trailing line).
        // If the path was rotated to a new inode, close the drained old fd and switch.
        if rotated {
            *active_file = None;
        } else {
            return Ok(None);
        }
    }

    // 2. Open the current path and resume from saved checkpoint if inode matches.
    if !log_path.exists() {
        return Ok(None);
    }
    let mut file = File::open(log_path)?;
    let meta = file.metadata()?;
    let current_inode = file_inode(&meta);
    let file_len = meta.len();
    let saved = store.get_checkpoint(&path_key)?;
    let start_offset = match saved {
        Some((saved_inode, saved_offset))
            if saved_inode == current_inode && file_len >= saved_offset =>
        {
            saved_offset
        }
        _ => 0,
    };

    if file_len == start_offset && saved != Some((current_inode, start_offset)) {
        store.set_checkpoint(&path_key, current_inode, start_offset)?;
    }

    let batch = FileTailer::read_raw_lines_from_open_file(
        &mut file,
        current_inode,
        start_offset,
        &path_key,
        max_lines,
        max_batch_bytes,
        MAX_LINE_BYTES,
    )?;
    *active_file = Some(OpenLogFile {
        file,
        inode: current_inode,
        offset: start_offset,
    });
    Ok(batch)
}

pub async fn forward_once(
    cfg: &ForwarderConfig,
    client: &CentralHttpClient,
    counters: &ForwarderCounters,
) -> ForwardOutcome {
    let mut state = ForwarderState::default();
    forward_once_with_state(cfg, client, counters, &mut state).await
}

pub async fn forward_once_with_state(
    cfg: &ForwarderConfig,
    client: &CentralHttpClient,
    counters: &ForwarderCounters,
    state: &mut ForwarderState,
) -> ForwardOutcome {
    if state.pending_batch.is_none() {
        let log_path = cfg.log_path.clone();
        let checkpoint_path = cfg.checkpoint_path.clone();
        let max_lines = cfg.max_lines.max(1);
        let max_batch_bytes = cfg.max_batch_bytes.max(64);
        let mut active_file = state.active_file.take();

        let read_res = tokio::task::spawn_blocking(move || {
            let res = read_next_batch_from_state(
                &log_path,
                &checkpoint_path,
                max_lines,
                max_batch_bytes,
                &mut active_file,
            );
            (res, active_file)
        })
        .await;

        match read_res {
            Ok((Ok(Some(batch)), returned_file)) => {
                state.active_file = returned_file;
                if batch.payload.is_empty() {
                    if let Some(open) = state.active_file.as_mut()
                        && open.inode == batch.inode
                    {
                        open.offset = batch.new_offset;
                    }
                    let log_path = cfg.log_path.clone();
                    let checkpoint_path = cfg.checkpoint_path.clone();
                    let _ = tokio::task::spawn_blocking(move || {
                        let store = FileCheckpointStore::new(checkpoint_path);
                        FileTailer::commit_raw_batch(&log_path, &store, &batch)
                    })
                    .await;
                    return ForwardOutcome::Idle;
                }
                state.pending_batch = Some(batch);
            }
            Ok((Ok(None), returned_file)) => {
                state.active_file = returned_file;
                return ForwardOutcome::Idle;
            }
            Ok((Err(err), returned_file)) => {
                state.active_file = returned_file;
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
        }
    }

    let Some(batch_ref) = state.pending_batch.as_ref() else {
        return ForwardOutcome::Idle;
    };
    let payload = batch_ref.payload.clone();

    match client.post_features(payload).await {
        Ok(ForwardResponse::Accepted) => {
            let batch = state
                .pending_batch
                .take()
                .expect("pending_batch present on ack");
            let line_count = batch.line_count;
            let has_more = batch.has_more;
            if let Some(open) = state.active_file.as_mut()
                && open.inode == batch.inode
            {
                open.offset = batch.new_offset;
            }

            let log_path = cfg.log_path.clone();
            let checkpoint_path = cfg.checkpoint_path.clone();
            let commit_res = tokio::task::spawn_blocking(move || {
                // Only persist checkpoint if the live path still points to this inode,
                // avoiding clobbering offset 0 of a newly rotated file.
                let live_matches = std::fs::metadata(&log_path)
                    .ok()
                    .map(|m| file_inode(&m) == batch.inode)
                    .unwrap_or(false);
                if live_matches {
                    let store = FileCheckpointStore::new(checkpoint_path);
                    FileTailer::commit_raw_batch(&log_path, &store, &batch)?;
                }
                Ok::<(), std::io::Error>(())
            })
            .await;

            match commit_res {
                Ok(Ok(())) => {
                    counters.batches_total.fetch_add(1, Ordering::Relaxed);
                    counters
                        .lines_total
                        .fetch_add(line_count as u64, Ordering::Relaxed);
                    ForwardOutcome::Forwarded {
                        lines: line_count,
                        full_batch: has_more,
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
                "central returned 429 Too Many Requests; retaining pending batch and backing off"
            );
            ForwardOutcome::RetryAfter(wait)
        }
        Ok(ForwardResponse::ServerError(code)) => {
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                status = code,
                "central returned server error on /v1/ingest/features; retaining pending batch for retry"
            );
            ForwardOutcome::Error
        }
        Err(err) => {
            counters.errors_total.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                error = %err,
                "failed to forward feature batch to central; retaining pending batch for retry"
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
    let mut state = ForwarderState::default();

    loop {
        if *shutdown_rx.borrow() {
            break;
        }
        let sleep_dur = match forward_once_with_state(&cfg, &client, &counters, &mut state).await {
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

    #[tokio::test]
    async fn test_forwarder_preserves_pending_batch_and_drains_rotated_file() {
        use std::io::Write;

        let attempt = Arc::new(AtomicUsize::new(0));
        let received = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

        let a = attempt.clone();
        let rec = received.clone();
        let app = Router::new().route(
            "/v1/ingest/features",
            post(move |body: String| {
                let a = a.clone();
                let rec = rec.clone();
                async move {
                    let n = a.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return (StatusCode::SERVICE_UNAVAILABLE, "db down").into_response();
                    }
                    rec.lock().unwrap().push(body);
                    (StatusCode::OK, r#"{"ingested":1,"errors":0}"#).into_response()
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
        let rotated_path = dir.path().join("fe.features.log.1");
        let ckpt_path = dir.path().join("ckpt.json");
        std::fs::write(
            &log_path,
            "digest=d1|memCostBytes=100\ndigest=d2|memCostBytes=200\n",
        )
        .unwrap();

        let cfg = ForwarderConfig {
            log_path: log_path.clone(),
            checkpoint_path: ckpt_path,
            interval: Duration::from_millis(50),
            max_lines: 100,
            max_batch_bytes: 65_536,
        };
        let client =
            CentralHttpClient::new(format!("http://{addr}"), None, Duration::from_secs(5)).unwrap();
        let counters = ForwarderCounters::default();
        let mut state = ForwarderState::default();

        // 1. Central returns 503 -> batch (d1, d2) is retained in state.pending_batch
        assert_eq!(
            forward_once_with_state(&cfg, &client, &counters, &mut state).await,
            ForwardOutcome::Error
        );

        // 2. While Central was failing, FE appends d3 to the old log, Log4j2 rotates it, and writes d4 to a new file
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&log_path)
                .unwrap();
            f.write_all(b"digest=d3|memCostBytes=300\n").unwrap();
        }
        std::fs::rename(&log_path, &rotated_path).unwrap();
        std::fs::write(&log_path, "digest=d4|memCostBytes=400\n").unwrap();

        // 3. Retry delivers pending (d1, d2), then drains d3 from old fd, then switches to new inode for d4
        for _ in 0..5 {
            if matches!(
                forward_once_with_state(&cfg, &client, &counters, &mut state).await,
                ForwardOutcome::Idle
            ) {
                break;
            }
        }

        let all_payloads = received.lock().unwrap().join("");
        assert!(
            all_payloads.contains("digest=d1"),
            "missing d1 in: {all_payloads}"
        );
        assert!(
            all_payloads.contains("digest=d2"),
            "missing d2 in: {all_payloads}"
        );
        assert!(
            all_payloads.contains("digest=d3"),
            "missing d3 (rotated tail) in: {all_payloads}"
        );
        assert!(
            all_payloads.contains("digest=d4"),
            "missing d4 (new file) in: {all_payloads}"
        );

        server.abort();
    }
}
