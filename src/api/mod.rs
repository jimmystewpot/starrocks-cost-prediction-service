pub mod admin;
pub mod ingest;
pub mod predict;

use crate::config::{AppConfig, ServiceMode};
use crate::ingest::correlator::InFlightCache;
use crate::ingest::forwarder::ForwarderCounters;
use crate::model::ensemble::{
    EnsembleEngine, ModelStatusReport, PublishedSnapshot, SnapshotInferenceEngine,
};
use crate::model::sync::SyncCounters;
use crate::storage::sqlite::{SqliteStore, StorageError};
use crate::types::{CanonicalPlanFeatures, PredictionOutput};
use arc_swap::ArcSwap;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::{Notify, Semaphore};

pub use admin::CircuitBreakerRequest;
pub use predict::PredictRequest;

const DEFAULT_MAX_SAMPLES_PER_STRATUM: usize = 10_000;
const DEFAULT_INFLIGHT_CAPACITY: usize = 50_000;
const DEFAULT_INFLIGHT_TTL_SECS: u64 = 1_800;
const PREDICT_BODY_LIMIT_BYTES: usize = 256 * 1024;
const INGEST_BODY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CONCURRENT_INGEST_REQUESTS: usize = 4;

pub enum EngineHandle {
    Local {
        engine: Arc<EnsembleEngine>,
        store: Arc<SqliteStore>,
    },
    Sidecar(Arc<SnapshotInferenceEngine>),
}

impl EngineHandle {
    pub fn predict(&self, plan: &CanonicalPlanFeatures, csv_fast_path: bool) -> PredictionOutput {
        match self {
            Self::Local { engine, .. } => engine.predict(plan, csv_fast_path),
            Self::Sidecar(engine) => engine.predict(plan, csv_fast_path),
        }
    }

    pub fn status(&self) -> ModelStatusReport {
        match self {
            Self::Local { engine, .. } => engine.status(),
            Self::Sidecar(engine) => engine.status(),
        }
    }

    pub fn set_circuit_breaker(&self, tripped: bool) {
        match self {
            Self::Local { engine, .. } => engine.set_circuit_breaker(tripped),
            Self::Sidecar(engine) => engine.set_circuit_breaker(tripped),
        }
    }

    pub fn is_circuit_breaker_tripped(&self) -> bool {
        match self {
            Self::Local { engine, .. } => engine.is_circuit_breaker_tripped(),
            Self::Sidecar(engine) => engine.is_circuit_breaker_tripped(),
        }
    }

    pub fn local_engine(&self) -> Option<&Arc<EnsembleEngine>> {
        match self {
            Self::Local { engine, .. } => Some(engine),
            Self::Sidecar(_) => None,
        }
    }

    pub fn local_store(&self) -> Option<&Arc<SqliteStore>> {
        match self {
            Self::Local { store, .. } => Some(store),
            Self::Sidecar(_) => None,
        }
    }

    pub fn sidecar_engine(&self) -> Option<&Arc<SnapshotInferenceEngine>> {
        match self {
            Self::Local { .. } => None,
            Self::Sidecar(engine) => Some(engine),
        }
    }
}

pub struct AppState {
    pub config: AppConfig,
    pub engine: EngineHandle,
    pub published_snapshot: Option<ArcSwap<PublishedSnapshot>>,
    pub snapshot_revision: AtomicU64,
    snapshot_publish_lock: std::sync::Mutex<()>,
    pub inflight: Arc<InFlightCache>,
    pub retrain_notify: Arc<Notify>,
    pub ingest_semaphore: Arc<Semaphore>,
    pub forward_counters: ForwarderCounters,
    pub sync_counters: SyncCounters,
    pub snapshot_served_total: AtomicU64,
    pub snapshot_not_modified_total: AtomicU64,
    pub predict_csv_requests_total: AtomicU64,
    pub predict_csv_fallback_total: AtomicU64,
    pub v1_predict_requests_total: AtomicU64,
    pub ingest_features_total: AtomicU64,
    pub ingest_audit_total: AtomicU64,
    pub ingest_profile_total: AtomicU64,
    pub predict_latency_ns_sum: AtomicU64,
    pub predict_latency_count: AtomicU64,
    pub predict_latency_bucket_10us: AtomicU64,
    pub predict_latency_bucket_25us: AtomicU64,
    pub predict_latency_bucket_50us: AtomicU64,
    pub predict_latency_bucket_100us: AtomicU64,
    pub predict_latency_bucket_250us: AtomicU64,
    pub predict_latency_bucket_1000us: AtomicU64,
}

impl AppState {
    pub fn new(config: AppConfig) -> Result<Self, StorageError> {
        let (engine, published_snapshot) = match config.mode {
            ServiceMode::Sidecar => {
                let sidecar = SnapshotInferenceEngine::new_with_cache(
                    config.clone(),
                    config.snapshot_cache_path.as_deref(),
                );
                (EngineHandle::Sidecar(sidecar), None)
            }
            ServiceMode::Standalone | ServiceMode::Central => {
                let store = Arc::new(SqliteStore::open(
                    &config.db_path,
                    DEFAULT_MAX_SAMPLES_PER_STRATUM,
                )?);
                let local = EnsembleEngine::new(config.clone(), store.clone())?;
                let initial_pub = local.build_published_snapshot(0)?;
                (
                    EngineHandle::Local {
                        engine: local,
                        store,
                    },
                    Some(ArcSwap::from_pointee(initial_pub)),
                )
            }
        };

        let inflight = Arc::new(InFlightCache::new(
            DEFAULT_INFLIGHT_CAPACITY,
            DEFAULT_INFLIGHT_TTL_SECS,
        ));

        Ok(Self {
            config,
            engine,
            published_snapshot,
            snapshot_revision: AtomicU64::new(0),
            snapshot_publish_lock: std::sync::Mutex::new(()),
            inflight,
            retrain_notify: Arc::new(Notify::new()),
            ingest_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_INGEST_REQUESTS)),
            forward_counters: ForwarderCounters::default(),
            sync_counters: SyncCounters::default(),
            snapshot_served_total: AtomicU64::new(0),
            snapshot_not_modified_total: AtomicU64::new(0),
            predict_csv_requests_total: AtomicU64::new(0),
            predict_csv_fallback_total: AtomicU64::new(0),
            v1_predict_requests_total: AtomicU64::new(0),
            ingest_features_total: AtomicU64::new(0),
            ingest_audit_total: AtomicU64::new(0),
            ingest_profile_total: AtomicU64::new(0),
            predict_latency_ns_sum: AtomicU64::new(0),
            predict_latency_count: AtomicU64::new(0),
            predict_latency_bucket_10us: AtomicU64::new(0),
            predict_latency_bucket_25us: AtomicU64::new(0),
            predict_latency_bucket_50us: AtomicU64::new(0),
            predict_latency_bucket_100us: AtomicU64::new(0),
            predict_latency_bucket_250us: AtomicU64::new(0),
            predict_latency_bucket_1000us: AtomicU64::new(0),
        })
    }

    pub fn refresh_published_snapshot(&self) -> Result<bool, StorageError> {
        let (Some(local), Some(published_slot)) =
            (self.engine.local_engine(), self.published_snapshot.as_ref())
        else {
            return Ok(false);
        };
        let _guard = self
            .snapshot_publish_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let rev = self.snapshot_revision.fetch_add(1, Ordering::SeqCst) + 1;
        let next = local.build_published_snapshot(rev)?;
        published_slot.store(Arc::new(next));
        Ok(true)
    }

    #[inline]
    pub(crate) fn observe_latency_ns(&self, elapsed_ns: u64) {
        self.predict_latency_ns_sum
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        self.predict_latency_count.fetch_add(1, Ordering::Relaxed);
        if elapsed_ns <= 10_000 {
            self.predict_latency_bucket_10us
                .fetch_add(1, Ordering::Relaxed);
        }
        if elapsed_ns <= 25_000 {
            self.predict_latency_bucket_25us
                .fetch_add(1, Ordering::Relaxed);
        }
        if elapsed_ns <= 50_000 {
            self.predict_latency_bucket_50us
                .fetch_add(1, Ordering::Relaxed);
        }
        if elapsed_ns <= 100_000 {
            self.predict_latency_bucket_100us
                .fetch_add(1, Ordering::Relaxed);
        }
        if elapsed_ns <= 250_000 {
            self.predict_latency_bucket_250us
                .fetch_add(1, Ordering::Relaxed);
        }
        if elapsed_ns <= 1_000_000 {
            self.predict_latency_bucket_1000us
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.bytes()
        .zip(b.bytes())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

async fn require_bearer_auth(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(ref expected) = state.config.auth_token else {
        return next.run(req).await;
    };
    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    match provided {
        Some(token) if constant_time_eq(token, expected) => next.run(req).await,
        _ => (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": "unauthorized" })),
        )
            .into_response(),
    }
}

fn build_primary_routes(state: Arc<AppState>) -> Router<Arc<AppState>> {
    let mode = state.config.mode;
    let mut public = Router::new()
        .route("/health_check", get(admin::handle_health_check))
        .route(
            "/v1/predict",
            post(predict::handle_v1_predict).layer(DefaultBodyLimit::max(PREDICT_BODY_LIMIT_BYTES)),
        );

    if matches!(mode, ServiceMode::Standalone | ServiceMode::Sidecar) {
        public = public.route(
            "/predict_csv",
            post(predict::handle_predict_csv)
                .layer(DefaultBodyLimit::max(PREDICT_BODY_LIMIT_BYTES)),
        );
    }

    if matches!(mode, ServiceMode::Standalone | ServiceMode::Central) {
        let protected = Router::new()
            .route(
                "/v1/ingest/features",
                post(ingest::handle_ingest_features)
                    .layer(DefaultBodyLimit::max(INGEST_BODY_LIMIT_BYTES)),
            )
            .route(
                "/v1/ingest/audit",
                post(ingest::handle_ingest_audit)
                    .layer(DefaultBodyLimit::max(INGEST_BODY_LIMIT_BYTES)),
            )
            .route(
                "/v1/ingest/profile",
                post(ingest::handle_ingest_profile)
                    .layer(DefaultBodyLimit::max(INGEST_BODY_LIMIT_BYTES)),
            )
            .route("/v1/models/snapshot", get(admin::handle_models_snapshot))
            .layer(middleware::from_fn_with_state(state, require_bearer_auth));
        public = public.merge(protected);
    }

    public
}

fn build_admin_routes(state: Arc<AppState>, include_health_check: bool) -> Router<Arc<AppState>> {
    let mode = state.config.mode;
    let mut public = Router::new()
        .route("/v1/models/status", get(admin::handle_models_status))
        .route("/metrics", get(admin::handle_metrics));

    if include_health_check {
        public = public.route("/health_check", get(admin::handle_health_check));
    }

    let mut protected = Router::new().route(
        "/v1/admin/circuit-breaker",
        post(admin::handle_admin_circuit_breaker),
    );
    if matches!(mode, ServiceMode::Standalone | ServiceMode::Central) {
        protected = protected.route("/v1/admin/retrain", post(admin::handle_admin_retrain));
    }
    let protected = protected.layer(middleware::from_fn_with_state(state, require_bearer_auth));

    public.merge(protected)
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let primary = build_primary_routes(state.clone());
    let admin = build_admin_routes(state.clone(), false);
    primary.merge(admin).with_state(state)
}

pub fn build_split_routers(state: Arc<AppState>) -> (Router, Router) {
    let primary = build_primary_routes(state.clone()).with_state(state.clone());
    let admin = build_admin_routes(state.clone(), true).with_state(state);
    (primary, admin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_observe_latency_ns_populates_all_histogram_buckets() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let state = AppState::new(cfg).unwrap();

        let latencies = [5_000, 20_000, 40_000, 80_000, 200_000, 500_000, 2_000_000];
        for lat in latencies {
            state.observe_latency_ns(lat);
        }

        assert_eq!(state.predict_latency_bucket_10us.load(Ordering::Relaxed), 1);
        assert_eq!(state.predict_latency_bucket_25us.load(Ordering::Relaxed), 2);
        assert_eq!(state.predict_latency_bucket_50us.load(Ordering::Relaxed), 3);
        assert_eq!(
            state.predict_latency_bucket_100us.load(Ordering::Relaxed),
            4
        );
        assert_eq!(
            state.predict_latency_bucket_250us.load(Ordering::Relaxed),
            5
        );
        assert_eq!(
            state.predict_latency_bucket_1000us.load(Ordering::Relaxed),
            6
        );
        assert_eq!(state.predict_latency_count.load(Ordering::Relaxed), 7);
        assert_eq!(
            state.predict_latency_ns_sum.load(Ordering::Relaxed),
            2_845_000
        );
    }

    #[tokio::test]
    async fn test_route_matrix_by_service_mode_and_split_routers() {
        use crate::config::ServiceMode;
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use tower::ServiceExt;

        let dir = tempfile::tempdir().unwrap();

        // Sidecar mode: no SQLite opened, ingest/snapshot/retrain return 404, /health_check on BOTH primary & admin
        let sidecar_cfg = AppConfig {
            mode: ServiceMode::Sidecar,
            central_url: Some("http://127.0.0.1:8080".to_string()),
            admin_bind_addr: Some("0.0.0.0:9090".to_string()),
            db_path: dir.path().join("should_not_be_created.db"),
            ..Default::default()
        };
        let sidecar_state = Arc::new(AppState::new(sidecar_cfg).unwrap());
        assert!(!dir.path().join("should_not_be_created.db").exists());

        let (primary, admin) = build_split_routers(sidecar_state);
        assert_eq!(
            primary
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/health_check")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            admin
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/health_check")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        // /metrics is on admin only when split
        assert_eq!(
            primary
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/metrics")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            admin
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/metrics")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        // Sidecar disables ingest, snapshot, and retrain
        assert_eq!(
            primary
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/ingest/features")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            primary
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/models/snapshot")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            admin
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/admin/retrain")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );

        // Central mode disables /predict_csv
        let central_cfg = AppConfig {
            mode: ServiceMode::Central,
            db_path: dir.path().join("central.db"),
            ..Default::default()
        };
        let central_app = build_router(Arc::new(AppState::new(central_cfg).unwrap()));
        assert_eq!(
            central_app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/predict_csv")
                        .body(Body::from("bad"))
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_protects_ingest_snapshot_admin_only() {
        use axum::body::Body;
        use axum::http::{Request, StatusCode, header};
        use tower::ServiceExt;

        let dir = tempfile::tempdir().unwrap();
        let cfg = AppConfig {
            db_path: dir.path().join("auth.db"),
            auth_token: Some("top-secret".to_string()),
            ..Default::default()
        };
        let app = build_router(Arc::new(AppState::new(cfg).unwrap()));

        // Unauthenticated protected routes -> 401
        for (method, uri) in [
            ("POST", "/v1/ingest/features"),
            ("GET", "/v1/models/snapshot"),
            ("POST", "/v1/admin/circuit-breaker"),
        ] {
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(uri)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                res.status(),
                StatusCode::UNAUTHORIZED,
                "expected 401 for {uri}"
            );
        }

        // Wrong token -> 401
        let wrong = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/snapshot")
                    .header(header::AUTHORIZATION, "Bearer wrong-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

        // Valid token -> 200
        let ok = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/snapshot")
                    .header(header::AUTHORIZATION, "Bearer top-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK);

        // Public routes stay 200 without auth
        for (method, uri) in [
            ("GET", "/health_check"),
            ("GET", "/metrics"),
            ("GET", "/v1/models/status"),
            ("POST", "/predict_csv"),
        ] {
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(uri)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK, "expected 200 for {uri}");
        }
    }

    #[tokio::test]
    async fn test_models_snapshot_etag_304_including_comma_list() {
        use crate::model::ensemble::ModelSnapshot;
        use axum::body::Body;
        use axum::http::{Request, StatusCode, header};
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let dir = tempfile::tempdir().unwrap();
        let cfg = AppConfig {
            db_path: dir.path().join("snap.db"),
            ..Default::default()
        };
        let app = build_router(Arc::new(AppState::new(cfg).unwrap()));

        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/snapshot")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let etag = res
            .headers()
            .get(header::ETAG)
            .expect("ETag header")
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(
            res.headers()
                .get("x-model-version")
                .and_then(|v| v.to_str().ok()),
            Some("0")
        );
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let decoded: ModelSnapshot = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(decoded.model_version, 0);

        // Exact If-None-Match -> 304
        let res_304 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/snapshot")
                    .header(header::IF_NONE_MATCH, etag.as_str())
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_304.status(), StatusCode::NOT_MODIFIED);

        // Comma-separated If-None-Match list -> 304
        let res_list = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/snapshot")
                    .header(header::IF_NONE_MATCH, format!("\"other-etag\", {etag}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res_list.status(), StatusCode::NOT_MODIFIED);
    }

    #[tokio::test]
    async fn test_ingest_features_returns_503_on_storage_error_and_200_on_parse_error() {
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("ingest_err.db");
        let cfg = AppConfig {
            db_path: db_path.clone(),
            ..Default::default()
        };
        let app = build_router(Arc::new(AppState::new(cfg).unwrap()));

        // 1. Malformed line -> 200 OK with errors == 1
        let parse_err_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/ingest/features")
                    .body(Body::from("digest=bad|state=EOF|tables=[1]|env=[1]\n"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(parse_err_res.status(), StatusCode::OK);
        let body = parse_err_res
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["errors"], 1);

        // 2. Drop telemetry_samples table to force a real SQLite persistence error -> 503 Service Unavailable
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch("DROP TABLE telemetry_samples;").unwrap();
        }
        let valid_line = "digest=d1|cpuCostNs=100|memCostBytes=10000000|scanBytes=1000|scanRows=10|returnRows=1|spilledBytes=0|time=10|state=EOF|catalog=c|database=d|tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]\n";
        let storage_err_res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/ingest/features")
                    .body(Body::from(valid_line))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(storage_err_res.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_sidecar_predict_does_not_populate_unused_inflight_cache() {
        use crate::config::ServiceMode;
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use tower::ServiceExt;

        let cfg = AppConfig {
            mode: ServiceMode::Sidecar,
            central_url: Some("http://127.0.0.1:8080".to_string()),
            ..Default::default()
        };
        let state = Arc::new(AppState::new(cfg).unwrap());
        let app = build_router(state.clone());

        let csv = "tables_0,tables_1,tables_2,env_0,env_1,env_2,var_0,operators_0,operators_1,operators_2,operators_3,operators_4,operators_5,operators_6,operators_7,operators_8,operators_9,operators_10\n0,0,1001,3,16,24,8,39,1,15,100,18,16,0,12,3,2,2";
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/predict_csv")
                    .body(Body::from(csv))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(
            state.inflight.len(),
            0,
            "sidecar mode must not allocate/lock unused InFlightCache entries on hot path"
        );
    }
}
