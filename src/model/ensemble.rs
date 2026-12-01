use crate::config::AppConfig;
use crate::features::catalog::{TableCatalog, TableProfile};
use crate::model::gbdt::{GbdtHyperparams, GbdtModelSet, GbdtPrediction};
use crate::model::rls::{OnlineRlsCalibrator, RlsState};
use crate::model::sketch::{PlanSketchCache, PlanSketchEntry};
use crate::storage::sqlite::{SqliteStore, StorageError};
use crate::trainer::{should_promote_challenger, train_and_evaluate_challenger};
use crate::types::{
    CanonicalPlanFeatures, PredictionOutput, TelemetrySample, compute_cluster_max_mem_bytes,
    watermark_mem_bytes,
};
use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;
use xxhash_rust::xxh3::xxh3_64;

const Q_ERROR_EWMA_ALPHA: f64 = 0.05;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HoldoutMetrics {
    pub pinball_p90: f64,
    pub q_error_p50: f64,
    pub q_error_p90: f64,
    pub validation_samples: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetrainReport {
    pub promoted: bool,
    pub model_version: u64,
    pub training_samples: usize,
    pub holdout_metrics: HoldoutMetrics,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelStatusReport {
    pub model_version: u64,
    pub gbdt_trained: bool,
    pub sketch_entries: usize,
    pub known_tables: usize,
    pub ingested_samples: u64,
    pub stratum_counts: [usize; 5],
    pub live_q_error_ewma: f64,
    pub circuit_breaker_tripped: bool,
    pub holdout_metrics: Option<HoldoutMetrics>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveGbdtSnapshot {
    pub version: u64,
    pub models: GbdtModelSet,
    pub holdout_metrics: HoldoutMetrics,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSnapshot {
    pub model_version: u64,
    pub gbdt: Option<ActiveGbdtSnapshot>,
    pub sketch_entries: Vec<(u64, PlanSketchEntry)>,
    pub rls_state: RlsState,
    pub table_profiles: Vec<(String, TableProfile)>,
    pub ingested_samples: u64,
    pub live_q_error_ewma: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedSnapshot {
    pub bytes: Vec<u8>,
    pub etag: String,
    pub model_version: u64,
    pub revision: u64,
    pub ingested_samples: u64,
}

pub struct ReadOnlySnapshot {
    pub model_version: u64,
    pub gbdt: Option<ActiveGbdtSnapshot>,
    pub sketch: PlanSketchCache,
    pub rls: OnlineRlsCalibrator,
    pub catalog: TableCatalog,
    pub ingested_samples: u64,
    pub live_q_error_ewma: f64,
    pub etag: Option<String>,
}

impl ReadOnlySnapshot {
    pub fn empty(max_sketch_entries: usize) -> Self {
        Self {
            model_version: 0,
            gbdt: None,
            sketch: PlanSketchCache::new(max_sketch_entries),
            rls: OnlineRlsCalibrator::new(),
            catalog: TableCatalog::new(),
            ingested_samples: 0,
            live_q_error_ewma: 0.0,
            etag: None,
        }
    }

    pub fn from_model_snapshot(
        snapshot: ModelSnapshot,
        max_sketch_entries: usize,
        etag: Option<String>,
    ) -> Self {
        let catalog = TableCatalog::new();
        catalog.import_profiles(snapshot.table_profiles);
        let sketch = PlanSketchCache::new(max_sketch_entries);
        sketch.import_entries(snapshot.sketch_entries);
        let rls = OnlineRlsCalibrator::from_state(snapshot.rls_state);
        let live_q_error_ewma = if snapshot.live_q_error_ewma.is_finite() {
            snapshot.live_q_error_ewma
        } else {
            0.0
        };
        Self {
            model_version: snapshot.model_version,
            gbdt: snapshot.gbdt,
            sketch,
            rls,
            catalog,
            ingested_samples: snapshot.ingested_samples,
            live_q_error_ewma,
            etag,
        }
    }
}

pub struct SnapshotInferenceEngine {
    config: AppConfig,
    active: ArcSwap<ReadOnlySnapshot>,
    retired: std::sync::Mutex<Vec<Arc<ReadOnlySnapshot>>>,
    circuit_breaker_tripped: AtomicBool,
}

impl SnapshotInferenceEngine {
    pub fn new(config: AppConfig) -> Arc<Self> {
        let empty = ReadOnlySnapshot::empty(config.max_sketch_entries);
        Arc::new(Self {
            config,
            active: ArcSwap::from_pointee(empty),
            retired: std::sync::Mutex::new(Vec::new()),
            circuit_breaker_tripped: AtomicBool::new(false),
        })
    }

    pub fn new_with_cache(config: AppConfig, cache_path: Option<&Path>) -> Arc<Self> {
        let engine = Self::new(config);
        if let Some(path) = cache_path
            && path.exists()
        {
            match std::fs::read(path) {
                Ok(bytes) => match rmp_serde::from_slice::<ModelSnapshot>(&bytes) {
                    Ok(snapshot) => {
                        tracing::info!(
                            path = %path.display(),
                            model_version = snapshot.model_version,
                            "hydrated sidecar snapshot from local cache"
                        );
                        engine.swap_snapshot(snapshot, None);
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = %path.display(),
                            error = %err,
                            "ignoring corrupt local snapshot cache; starting cold"
                        );
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "failed to read local snapshot cache; starting cold"
                    );
                }
            }
        }
        engine
    }

    pub fn predict(&self, plan: &CanonicalPlanFeatures, csv_fast_path: bool) -> PredictionOutput {
        let snap = self.active.load();
        predict_from_tiers(
            &self.config,
            &snap.sketch,
            snap.gbdt.as_ref(),
            &snap.rls,
            &snap.catalog,
            snap.model_version,
            plan,
            csv_fast_path,
        )
    }

    pub fn swap_snapshot(&self, snapshot: ModelSnapshot, etag: Option<String>) {
        let bundle =
            ReadOnlySnapshot::from_model_snapshot(snapshot, self.config.max_sketch_entries, etag);
        let old = self.active.swap(Arc::new(bundle));

        // Wait briefly on this background thread for fast (<25us) in-flight readers to release
        // `old` so it is usually reclaimed immediately without holding two snapshots in RAM.
        for _ in 0..4 {
            if Arc::strong_count(&old) == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(500));
        }

        let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        retired.retain(|snap| Arc::strong_count(snap) > 1);
        if Arc::strong_count(&old) > 1 {
            retired.push(old);
        }
    }

    pub fn reclaim_retired_snapshots(&self) -> usize {
        let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        retired.retain(|snap| Arc::strong_count(snap) > 1);
        retired.len()
    }

    pub fn retired_snapshot_count(&self) -> usize {
        self.retired.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn current_etag(&self) -> Option<String> {
        self.active.load().etag.clone()
    }

    pub fn status(&self) -> ModelStatusReport {
        let snap = self.active.load();
        let (gbdt_trained, holdout_metrics) = match snap.gbdt.as_ref() {
            Some(g) => (true, Some(g.holdout_metrics.clone())),
            None => (false, None),
        };
        ModelStatusReport {
            model_version: snap.model_version,
            gbdt_trained,
            sketch_entries: snap.sketch.len(),
            known_tables: snap.catalog.len(),
            ingested_samples: snap.ingested_samples,
            stratum_counts: [0; 5],
            live_q_error_ewma: snap.live_q_error_ewma,
            circuit_breaker_tripped: self.is_circuit_breaker_tripped(),
            holdout_metrics,
        }
    }

    pub fn set_circuit_breaker(&self, tripped: bool) {
        self.circuit_breaker_tripped
            .store(tripped, Ordering::Relaxed);
    }

    pub fn is_circuit_breaker_tripped(&self) -> bool {
        self.circuit_breaker_tripped.load(Ordering::Relaxed)
    }
}

pub struct RetrainGuard<'a>(&'a AtomicBool);

impl Drop for RetrainGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub struct EnsembleEngine {
    config: AppConfig,
    store: Arc<SqliteStore>,
    catalog: TableCatalog,
    sketch: PlanSketchCache,
    rls: OnlineRlsCalibrator,
    active_gbdt: ArcSwap<Option<ActiveGbdtSnapshot>>,
    model_version: AtomicU64,
    ingested_samples: AtomicU64,
    samples_since_retrain: AtomicUsize,
    live_q_error_ewma_bits: AtomicU64,
    circuit_breaker_tripped: AtomicBool,
    retrain_in_progress: AtomicBool,
}

fn log_to_u64(log_val: f64) -> u64 {
    if !log_val.is_finite() || log_val <= 0.0 {
        return 0;
    }
    let clamped = log_val.min(43.0);
    (clamped.exp() - 1.0).max(0.0).round() as u64
}

#[allow(clippy::too_many_arguments)]
fn predict_from_tiers(
    config: &AppConfig,
    sketch: &PlanSketchCache,
    gbdt: Option<&ActiveGbdtSnapshot>,
    rls: &OnlineRlsCalibrator,
    catalog: &TableCatalog,
    fallback_version: u64,
    plan: &CanonicalPlanFeatures,
    csv_fast_path: bool,
) -> PredictionOutput {
    let start = Instant::now();

    // Tier 1: Structural Plan-Signature Sketch
    let t1 = sketch.predict(plan);
    let c_1 = t1
        .as_ref()
        .map(|p| p.confidence)
        .unwrap_or(0.0)
        .clamp(0.0, 0.95);

    // Tier 2: Multi-Target Pure-Rust GBDT Ensemble
    let (t2_opt, c_2, active_ver) = if let Some(snap) = gbdt {
        let (dense, known_table_ratio) = catalog.build_dense_features(plan);
        let conf2 = (0.45 + 0.45 * known_table_ratio).clamp(0.0, 0.90);
        let pred = if csv_fast_path {
            let p90 = snap.models.predict_mem_p90(&dense);
            GbdtPrediction {
                log_mem_p90: p90,
                log_mem_p50: p90,
                log_scan_bytes: 0.0,
                log_return_rows: 0.0,
                log_cpu_ns: 0.0,
                spill_prob: 0.0,
            }
        } else {
            snap.models.predict_all(&dense)
        };
        (Some(pred), conf2, snap.version)
    } else {
        (None, 0.0, fallback_version)
    };

    // Tier 3: Online RLS CBO Calibrator
    let t3 = rls.predict(plan);

    // Continuous confidence weights
    let w_1 = c_1;
    let w_2 = ((1.0 - w_1) * c_2).clamp(0.0, 1.0 - w_1);
    let w_3 = (1.0 - w_1 - w_2).max(0.0);

    let (t1_p90, t1_p50, t1_scan, t1_rows, t1_cpu, t1_spill) = match t1 {
        Some(ref p) => (
            p.log_mem_p90,
            p.log_mem_p50,
            p.log_scan_bytes,
            p.log_return_rows,
            p.log_cpu_ns,
            p.spill_prob,
        ),
        None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    };

    let (t2_p90, t2_p50, t2_scan, t2_rows, t2_cpu, t2_spill) = match t2_opt {
        Some(ref p) => (
            p.log_mem_p90,
            p.log_mem_p50,
            p.log_scan_bytes,
            p.log_return_rows,
            p.log_cpu_ns,
            p.spill_prob,
        ),
        None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    };

    let log_mem_p90 = w_1 * t1_p90 + w_2 * t2_p90 + w_3 * t3.log_mem_p90;
    let log_mem_p50 = w_1 * t1_p50 + w_2 * t2_p50 + w_3 * t3.log_mem_p50;
    let log_scan_bytes = w_1 * t1_scan + w_2 * t2_scan + w_3 * t3.log_scan_bytes;
    let log_return_rows = w_1 * t1_rows + w_2 * t2_rows + w_3 * t3.log_return_rows;
    let log_cpu_ns = w_1 * t1_cpu + w_2 * t2_cpu + w_3 * t3.log_cpu_ns;
    let spill_probability = (w_1 * t1_spill + w_2 * t2_spill).clamp(0.0, 1.0);

    let max_mem = compute_cluster_max_mem_bytes(
        plan.num_be_nodes,
        plan.env_mem_log,
        config.max_cluster_mem_multiplier,
    )
    .max(config.min_predicted_mem_bytes);

    let raw_p50 = log_to_u64(log_mem_p50).clamp(config.min_predicted_mem_bytes, max_mem);
    let raw_p90 = log_to_u64(log_mem_p90)
        .max(raw_p50)
        .clamp(config.min_predicted_mem_bytes, max_mem);

    let predicted_mem_bytes_p90 =
        watermark_mem_bytes(raw_p90, plan.plan_hash, config.min_predicted_mem_bytes);
    let predicted_mem_bytes_p50 = raw_p50.min(predicted_mem_bytes_p90);

    let dominant_tier = if w_1 >= w_2 && w_1 >= w_3 && w_1 > 0.0 {
        "sketch_tier1"
    } else if w_2 >= w_1 && w_2 >= w_3 && w_2 > 0.0 {
        "gbdt_tier2"
    } else {
        "rls_tier3"
    };

    let confidence = (w_1 + w_2).clamp(0.10, 0.99);

    PredictionOutput {
        predicted_mem_bytes_p90,
        predicted_mem_bytes_p50,
        predicted_scan_bytes: if csv_fast_path {
            0
        } else {
            log_to_u64(log_scan_bytes)
        },
        predicted_return_rows: if csv_fast_path {
            0
        } else {
            log_to_u64(log_return_rows)
        },
        predicted_cpu_cost_ns: if csv_fast_path {
            0
        } else {
            log_to_u64(log_cpu_ns)
        },
        spill_probability,
        confidence,
        tier_weights: [w_1, w_2, w_3],
        dominant_tier,
        model_version: active_ver,
        latency_us: start.elapsed().as_micros() as u64,
    }
}

impl EnsembleEngine {
    pub fn new(config: AppConfig, store: Arc<SqliteStore>) -> Result<Arc<Self>, StorageError> {
        let catalog = TableCatalog::new();
        let sketch = PlanSketchCache::new(config.max_sketch_entries);
        let mut rls = OnlineRlsCalibrator::new();
        let mut gbdt_opt: Option<ActiveGbdtSnapshot> = None;
        let mut model_version = 0_u64;
        let mut ingested_samples = 0_u64;
        let mut live_q_error_ewma = 0.0_f64;

        if let Some((db_ver, _metrics_json, blob)) = store.load_latest_snapshot_blob()?
            && let Ok(snapshot) = rmp_serde::from_slice::<ModelSnapshot>(&blob)
        {
            catalog.import_profiles(snapshot.table_profiles);
            sketch.import_entries(snapshot.sketch_entries);
            rls = OnlineRlsCalibrator::from_state(snapshot.rls_state);
            gbdt_opt = snapshot.gbdt;
            model_version = db_ver.max(snapshot.model_version);
            ingested_samples = snapshot.ingested_samples;
            if snapshot.live_q_error_ewma.is_finite() {
                live_q_error_ewma = snapshot.live_q_error_ewma;
            }
        }

        Ok(Arc::new(Self {
            config,
            store,
            catalog,
            sketch,
            rls,
            active_gbdt: ArcSwap::from_pointee(gbdt_opt),
            model_version: AtomicU64::new(model_version),
            ingested_samples: AtomicU64::new(ingested_samples),
            samples_since_retrain: AtomicUsize::new(0),
            live_q_error_ewma_bits: AtomicU64::new(live_q_error_ewma.to_bits()),
            circuit_breaker_tripped: AtomicBool::new(false),
            retrain_in_progress: AtomicBool::new(false),
        }))
    }

    pub fn try_acquire_retrain_guard(&self) -> Option<RetrainGuard<'_>> {
        self.retrain_in_progress
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| RetrainGuard(&self.retrain_in_progress))
    }

    pub fn predict(&self, plan: &CanonicalPlanFeatures, csv_fast_path: bool) -> PredictionOutput {
        let gbdt_guard = self.active_gbdt.load();
        predict_from_tiers(
            &self.config,
            &self.sketch,
            (**gbdt_guard).as_ref(),
            &self.rls,
            &self.catalog,
            self.model_version.load(Ordering::Relaxed),
            plan,
            csv_fast_path,
        )
    }

    pub fn observe_execution(&self, sample: &TelemetrySample) -> Result<bool, StorageError> {
        self.observe_executions_batch(std::slice::from_ref(sample))
    }

    pub fn observe_executions_batch(
        &self,
        samples: &[TelemetrySample],
    ) -> Result<bool, StorageError> {
        if samples.is_empty() {
            let total_ingested = self.ingested_samples.load(Ordering::Relaxed);
            let since_retrain = self.samples_since_retrain.load(Ordering::Relaxed);
            let min_samples = self.config.min_new_samples_for_retrain.max(1);
            let ewma = self.live_q_error_ewma();
            return Ok(since_retrain >= min_samples
                || (total_ingested as usize >= min_samples
                    && ewma > self.config.drift_q_error_threshold));
        }

        let mut batch_rows = Vec::with_capacity(samples.len());
        for sample in samples {
            // 1. Evaluate current prediction error for live drift detector before updating models
            let pre_pred = self.predict(&sample.plan_features, true);
            let log_pred = (1.0 + pre_pred.predicted_mem_bytes_p90 as f64).ln();
            let log_actual = (1.0 + sample.effective_mem_bytes as f64).ln();
            let log_q_err = (log_pred - log_actual).abs().clamp(0.0, 10.0);
            self.update_q_error_ewma(log_q_err);

            // 2. Update TableCatalog, Tier 1 Sketch, and Tier 3 RLS Calibrator
            let spilled = sample.spilled_bytes > 0;
            let cbo_mem_log = sample.plan_features.plan_features_24[21];
            self.catalog.record_execution(
                &sample.plan_features.tables,
                sample.scan_bytes,
                sample.scan_rows,
                sample.effective_mem_bytes,
                cbo_mem_log,
                spilled,
            );
            self.sketch.update(
                &sample.plan_features,
                sample.effective_mem_bytes,
                sample.scan_bytes,
                sample.return_rows,
                sample.cpu_cost_ns,
                spilled,
            );
            self.rls.update(
                &sample.plan_features,
                sample.effective_mem_bytes,
                sample.scan_bytes,
                sample.return_rows,
                sample.cpu_cost_ns,
            );

            // 3. Build 39-dim dense features for batch persistence
            let (dense, _) = self.catalog.build_dense_features(&sample.plan_features);
            batch_rows.push((sample.plan_features.plan_hash, dense, sample));
        }

        self.store.insert_samples_batch(&batch_rows)?;

        let batch_len = samples.len();
        let total_ingested = self
            .ingested_samples
            .fetch_add(batch_len as u64, Ordering::Relaxed)
            + batch_len as u64;
        let since_retrain = self
            .samples_since_retrain
            .fetch_add(batch_len, Ordering::Relaxed)
            + batch_len;
        let min_samples = self.config.min_new_samples_for_retrain.max(1);
        let ewma = self.live_q_error_ewma();

        let should_retrain = since_retrain >= min_samples
            || (total_ingested as usize >= min_samples
                && ewma > self.config.drift_q_error_threshold);

        Ok(should_retrain)
    }

    pub fn retrain_and_promote(&self) -> Result<RetrainReport, StorageError> {
        let Some(_retrain_guard) = self.try_acquire_retrain_guard() else {
            return Ok(RetrainReport {
                promoted: false,
                model_version: self.model_version.load(Ordering::Relaxed),
                training_samples: 0,
                holdout_metrics: HoldoutMetrics::default(),
            });
        };

        let rows = self.store.load_training_rows()?;
        let training_samples = rows.len();
        let current_ver = self.model_version.load(Ordering::Relaxed);

        let params = GbdtHyperparams::default();
        let Some((challenger_models, challenger_metrics)) =
            train_and_evaluate_challenger(&rows, &params)
        else {
            return Ok(RetrainReport {
                promoted: false,
                model_version: current_ver,
                training_samples,
                holdout_metrics: HoldoutMetrics::default(),
            });
        };

        let champ_guard = self.active_gbdt.load();
        let champ_metrics = (**champ_guard).as_ref().map(|c| &c.holdout_metrics);

        if should_promote_challenger(champ_metrics, &challenger_metrics) {
            let new_version = self.model_version.fetch_add(1, Ordering::SeqCst) + 1;
            let new_active = ActiveGbdtSnapshot {
                version: new_version,
                models: challenger_models,
                holdout_metrics: challenger_metrics.clone(),
            };
            self.active_gbdt.store(Arc::new(Some(new_active)));
            self.samples_since_retrain.store(0, Ordering::Relaxed);
            self.live_q_error_ewma_bits
                .store(0.0_f64.to_bits(), Ordering::Relaxed);

            self.persist_snapshot()?;

            Ok(RetrainReport {
                promoted: true,
                model_version: new_version,
                training_samples,
                holdout_metrics: challenger_metrics,
            })
        } else {
            self.samples_since_retrain.store(0, Ordering::Relaxed);
            Ok(RetrainReport {
                promoted: false,
                model_version: current_ver,
                training_samples,
                holdout_metrics: challenger_metrics,
            })
        }
    }

    pub fn export_snapshot(&self) -> ModelSnapshot {
        let version = self.model_version.load(Ordering::Relaxed);
        let gbdt = (**self.active_gbdt.load()).clone();
        ModelSnapshot {
            model_version: version,
            gbdt,
            sketch_entries: self.sketch.export_entries(),
            rls_state: self.rls.to_state(),
            table_profiles: self.catalog.export_profiles(),
            ingested_samples: self.ingested_samples.load(Ordering::Relaxed),
            live_q_error_ewma: self.live_q_error_ewma(),
        }
    }

    pub fn build_published_snapshot(
        &self,
        revision: u64,
    ) -> Result<PublishedSnapshot, StorageError> {
        let snapshot = self.export_snapshot();
        let bytes =
            rmp_serde::to_vec(&snapshot).map_err(|e| StorageError::Serialization(e.to_string()))?;
        let digest = xxh3_64(&bytes);
        let etag = format!("\"v{}-r{revision}-{digest:016x}\"", snapshot.model_version);
        Ok(PublishedSnapshot {
            bytes,
            etag,
            model_version: snapshot.model_version,
            revision,
            ingested_samples: snapshot.ingested_samples,
        })
    }

    pub fn persist_snapshot(&self) -> Result<(), StorageError> {
        let snapshot = self.export_snapshot();
        let metrics_json = match snapshot.gbdt.as_ref() {
            Some(g) => serde_json::to_string(&g.holdout_metrics)
                .map_err(|e| StorageError::Serialization(e.to_string()))?,
            None => "{}".to_string(),
        };

        let blob =
            rmp_serde::to_vec(&snapshot).map_err(|e| StorageError::Serialization(e.to_string()))?;
        self.store
            .save_snapshot_blob(snapshot.model_version, &metrics_json, &blob)?;
        Ok(())
    }

    pub fn status(&self) -> ModelStatusReport {
        let gbdt_guard = self.active_gbdt.load();
        let (gbdt_trained, holdout_metrics) = match **gbdt_guard {
            Some(ref s) => (true, Some(s.holdout_metrics.clone())),
            None => (false, None),
        };
        let stratum_counts = self.store.sample_counts_by_stratum().unwrap_or([0; 5]);

        ModelStatusReport {
            model_version: self.model_version.load(Ordering::Relaxed),
            gbdt_trained,
            sketch_entries: self.sketch.len(),
            known_tables: self.catalog.len(),
            ingested_samples: self.ingested_samples.load(Ordering::Relaxed),
            stratum_counts,
            live_q_error_ewma: self.live_q_error_ewma(),
            circuit_breaker_tripped: self.is_circuit_breaker_tripped(),
            holdout_metrics,
        }
    }

    pub fn set_circuit_breaker(&self, tripped: bool) {
        self.circuit_breaker_tripped
            .store(tripped, Ordering::Relaxed);
    }

    pub fn is_circuit_breaker_tripped(&self) -> bool {
        self.circuit_breaker_tripped.load(Ordering::Relaxed)
    }

    pub fn catalog(&self) -> &TableCatalog {
        &self.catalog
    }

    fn live_q_error_ewma(&self) -> f64 {
        f64::from_bits(self.live_q_error_ewma_bits.load(Ordering::Relaxed))
    }

    fn update_q_error_ewma(&self, log_q_err: f64) {
        let mut prev_bits = self.live_q_error_ewma_bits.load(Ordering::Relaxed);
        loop {
            let prev = f64::from_bits(prev_bits);
            let next = if prev == 0.0 {
                log_q_err
            } else {
                (1.0 - Q_ERROR_EWMA_ALPHA) * prev + Q_ERROR_EWMA_ALPHA * log_q_err
            };
            match self.live_q_error_ewma_bits.compare_exchange_weak(
                prev_bits,
                next.to_bits(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev_bits = actual,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppConfig;
    use crate::features::decoder::parse_feature_string;

    #[test]
    fn test_ensemble_transitions_from_tier3_cold_start_to_tier1_and_tier2_gbdt() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            min_new_samples_for_retrain: 30,
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&cfg.db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg, store).unwrap();

        let plan_a = parse_feature_string(
            "tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,14,100,16,14,0,12,2,1,1]",
        )
        .unwrap();
        let pred_cold = engine.predict(&plan_a, false);
        assert_eq!(pred_cold.dominant_tier, "rls_tier3");

        for i in 0..40 {
            let rows_log = 12 + (i % 6);
            let pipe = format!(
                "tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[39,1,{},100,16,14,0,12,2,1,1]",
                rows_log
            );
            let pf = parse_feature_string(&pipe).unwrap();
            let sample = TelemetrySample {
                digest: format!("d{}", i),
                plan_features: pf,
                effective_mem_bytes: 50_000_000 + (rows_log as u64) * 10_000_000,
                scan_bytes: 20_000_000,
                scan_rows: 100_000,
                return_rows: 1_000,
                cpu_cost_ns: 200_000_000,
                spilled_bytes: 0,
                query_time_ms: 50,
                state: "EOF".to_string(),
                timestamp_s: 1700000000 + i as u64,
            };
            engine.observe_execution(&sample).unwrap();
        }
        let report = engine.retrain_and_promote().unwrap();
        assert!(report.promoted);
        assert_eq!(engine.status().model_version, 1);

        // Seen plan_a is now dominated by Tier 1 Sketch
        let pred_tier1 = engine.predict(&plan_a, false);
        assert_eq!(pred_tier1.dominant_tier, "sketch_tier1");

        // Unseen plan on known table 101 is dominated by Tier 2 GBDT
        let unseen_plan_on_101 = parse_feature_string(
            "tables=[0,0,101]|env=[3,16,24]|var=[8]|operators=[36,1,15,100,18,16,0,15,1,0,39,1,15,100,16,14,0,12,2,1,1]",
        )
        .unwrap();
        let pred_gbdt = engine.predict(&unseen_plan_on_101, false);
        assert_eq!(pred_gbdt.dominant_tier, "gbdt_tier2");
        assert!(pred_gbdt.predicted_mem_bytes_p90 >= pred_gbdt.predicted_mem_bytes_p50);
    }

    #[test]
    fn test_ensemble_snapshot_persistence_and_hydration_roundtrip() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&cfg.db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg.clone(), store.clone()).unwrap();

        for i in 0..30 {
            let rows_log = 10 + (i % 5);
            let pipe = format!(
                "tables=[0,0,202]|env=[3,16,24]|var=[8]|operators=[39,1,{},100,16,14,0,12,2,1,1]",
                rows_log
            );
            let pf = parse_feature_string(&pipe).unwrap();
            let sample = TelemetrySample {
                digest: format!("s{}", i),
                plan_features: pf,
                effective_mem_bytes: 80_000_000 + (rows_log as u64) * 5_000_000,
                scan_bytes: 15_000_000,
                scan_rows: 50_000,
                return_rows: 500,
                cpu_cost_ns: 100_000_000,
                spilled_bytes: 0,
                query_time_ms: 30,
                state: "EOF".to_string(),
                timestamp_s: 1700001000 + i as u64,
            };
            engine.observe_execution(&sample).unwrap();
        }
        let report = engine.retrain_and_promote().unwrap();
        assert!(report.promoted);

        let test_plan = parse_feature_string(
            "tables=[0,0,202]|env=[3,16,24]|var=[8]|operators=[36,1,14,100,17,15,0,14,1,0,39,1,14,100,16,14,0,12,2,1,1]",
        )
        .unwrap();
        let pred_before = engine.predict(&test_plan, false);

        // Hydrate a brand-new EnsembleEngine from SQLite snapshot
        let restored = EnsembleEngine::new(cfg, store).unwrap();
        let status = restored.status();
        assert_eq!(status.model_version, 1);
        assert!(status.gbdt_trained);
        assert_eq!(status.known_tables, 1);
        assert_eq!(status.sketch_entries, 1);

        let pred_after = restored.predict(&test_plan, false);
        assert_eq!(
            pred_before.predicted_mem_bytes_p90,
            pred_after.predicted_mem_bytes_p90
        );
        assert_eq!(pred_before.dominant_tier, pred_after.dominant_tier);

        // Verify circuit breaker toggle
        assert!(!restored.is_circuit_breaker_tripped());
        restored.set_circuit_breaker(true);
        assert!(restored.is_circuit_breaker_tripped());
        assert!(restored.status().circuit_breaker_tripped);
    }

    #[test]
    fn test_single_flight_retrain_guard_coalesces_concurrent_calls() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&cfg.db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg, store).unwrap();

        for i in 0..30 {
            let rows_log = 11 + (i % 5);
            let pipe = format!(
                "tables=[0,0,303]|env=[3,16,24]|var=[8]|operators=[39,1,{},100,16,14,0,12,2,1,1]",
                rows_log
            );
            let pf = parse_feature_string(&pipe).unwrap();
            let sample = TelemetrySample {
                digest: format!("g{}", i),
                plan_features: pf,
                effective_mem_bytes: 70_000_000 + (rows_log as u64) * 6_000_000,
                scan_bytes: 12_000_000,
                scan_rows: 40_000,
                return_rows: 400,
                cpu_cost_ns: 90_000_000,
                spilled_bytes: 0,
                query_time_ms: 25,
                state: "EOF".to_string(),
                timestamp_s: 1700002000 + i as u64,
            };
            engine.observe_execution(&sample).unwrap();
        }

        // Simulate an active retrain in progress
        let guard = engine
            .try_acquire_retrain_guard()
            .expect("should acquire guard when idle");
        assert!(engine.try_acquire_retrain_guard().is_none());

        // Concurrent call to retrain_and_promote must coalesce and return immediately
        let skipped = engine.retrain_and_promote().unwrap();
        assert!(!skipped.promoted);
        assert_eq!(skipped.training_samples, 0);
        assert_eq!(skipped.model_version, 0);

        // Once the guard is dropped, retrain_and_promote succeeds normally
        drop(guard);
        let promoted = engine.retrain_and_promote().unwrap();
        assert!(promoted.promoted);
        assert_eq!(promoted.training_samples, 30);
        assert_eq!(promoted.model_version, 1);
    }

    #[test]
    fn test_observe_executions_batch_updates_all_tiers_and_triggers_retrain() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            min_new_samples_for_retrain: 30,
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&cfg.db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg, store).unwrap();

        let mut samples = Vec::with_capacity(35);
        for i in 0..35 {
            let rows_log = 11 + (i % 5);
            let pipe = format!(
                "tables=[0,0,404]|env=[3,16,24]|var=[8]|operators=[39,1,{},100,16,14,0,12,2,1,1]",
                rows_log
            );
            let pf = parse_feature_string(&pipe).unwrap();
            samples.push(TelemetrySample {
                digest: format!("b{}", i),
                plan_features: pf,
                effective_mem_bytes: 60_000_000 + (rows_log as u64) * 8_000_000,
                scan_bytes: 18_000_000,
                scan_rows: 60_000,
                return_rows: 600,
                cpu_cost_ns: 120_000_000,
                spilled_bytes: 0,
                query_time_ms: 35,
                state: "EOF".to_string(),
                timestamp_s: 1700003000 + i as u64,
            });
        }

        let should_retrain = engine.observe_executions_batch(&samples).unwrap();
        assert!(should_retrain);

        let status = engine.status();
        assert_eq!(status.ingested_samples, 35);
        assert_eq!(status.sketch_entries, 1);
        assert_eq!(status.known_tables, 1);

        let report = engine.retrain_and_promote().unwrap();
        assert!(report.promoted);
        assert_eq!(report.model_version, 1);
        assert_eq!(engine.status().model_version, 1);
    }

    #[test]
    fn test_ensemble_retrain_promotion_and_batch_edge_cases() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            min_new_samples_for_retrain: 30,
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&cfg.db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg, store.clone()).unwrap();

        // 1. observe_executions_batch(&[]) fast path
        let empty_retrain = engine.observe_executions_batch(&[]).unwrap();
        assert!(!empty_retrain);

        // 2. persist_snapshot() when active_gbdt is None (covers metrics_json == "{}" branch)
        engine.persist_snapshot().unwrap();
        let snap = store
            .load_latest_snapshot_blob()
            .unwrap()
            .expect("snapshot should exist");
        assert_eq!(snap.1, "{}");

        // 3. retrain_and_promote() with fewer than 20 samples -> promoted == false early return
        let report_underflow = engine.retrain_and_promote().unwrap();
        assert!(!report_underflow.promoted);
        assert_eq!(report_underflow.training_samples, 0);

        // Ingest 30 samples so that retrain_and_promote() can train a champion
        for i in 0..30 {
            let rows_log = 10 + (i % 5);
            let pipe = format!(
                "tables=[0,0,505]|env=[3,16,24]|var=[8]|operators=[39,1,{},100,16,14,0,12,2,1,1]",
                rows_log
            );
            let pf = parse_feature_string(&pipe).unwrap();
            let sample = TelemetrySample {
                digest: format!("e{}", i),
                plan_features: pf,
                effective_mem_bytes: 50_000_000 + (rows_log as u64) * 5_000_000,
                scan_bytes: 10_000_000,
                scan_rows: 50_000,
                return_rows: 500,
                cpu_cost_ns: 100_000_000,
                spilled_bytes: 0,
                query_time_ms: 20,
                state: "EOF".to_string(),
                timestamp_s: 1700004000 + i as u64,
            };
            engine.observe_execution(&sample).unwrap();
        }

        // Promote first champion
        let report_first = engine.retrain_and_promote().unwrap();
        assert!(report_first.promoted);
        assert_eq!(report_first.model_version, 1);

        // 4. Overwrite champion's holdout_metrics to have near-zero pinball_p90,
        // so challenger will not beat it (covers promoted == false post-evaluation branch).
        let current_active = (**engine.active_gbdt.load())
            .clone()
            .expect("champion active");
        let impossible_champ = ActiveGbdtSnapshot {
            holdout_metrics: HoldoutMetrics {
                pinball_p90: 1e-12,
                q_error_p50: 1.0,
                q_error_p90: 1.0,
                validation_samples: 10,
            },
            ..current_active
        };
        engine.active_gbdt.store(Arc::new(Some(impossible_champ)));

        let report_rejected = engine.retrain_and_promote().unwrap();
        assert!(!report_rejected.promoted);
        assert_eq!(report_rejected.model_version, 1);

        // 5. Verify log_to_u64 edge cases and drift-triggered observe_executions_batch(&[])
        assert_eq!(log_to_u64(0.0), 0);
        assert_eq!(log_to_u64(-5.0), 0);
        assert_eq!(log_to_u64(f64::NAN), 0);
        engine
            .live_q_error_ewma_bits
            .store((10.0_f64).to_bits(), Ordering::Relaxed);
        assert!(engine.observe_executions_batch(&[]).unwrap());
    }

    #[test]
    fn test_snapshot_inference_engine_matches_ensemble_engine_after_swap() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let cfg = AppConfig {
            db_path: tmp.path().to_path_buf(),
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&cfg.db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg.clone(), store).unwrap();

        for i in 0..30 {
            let rows_log = 10 + (i % 5);
            let pipe = format!(
                "tables=[0,0,707]|env=[3,16,24]|var=[8]|operators=[39,1,{rows_log},100,16,14,0,12,2,1,1]"
            );
            let pf = parse_feature_string(&pipe).unwrap();
            let sample = TelemetrySample {
                digest: format!("snap{i}"),
                plan_features: pf,
                effective_mem_bytes: 90_000_000 + (rows_log as u64) * 7_000_000,
                scan_bytes: 20_000_000,
                scan_rows: 80_000,
                return_rows: 800,
                cpu_cost_ns: 150_000_000,
                spilled_bytes: 0,
                query_time_ms: 40,
                state: "EOF".to_string(),
                timestamp_s: 1700005000 + i as u64,
            };
            engine.observe_execution(&sample).unwrap();
        }
        let report = engine.retrain_and_promote().unwrap();
        assert!(report.promoted);

        let published = engine.build_published_snapshot(1).unwrap();
        assert_eq!(published.model_version, 1);
        assert_eq!(published.revision, 1);
        assert_eq!(published.ingested_samples, 30);
        assert!(published.etag.starts_with("\"v1-r1-"));
        assert!(published.etag.ends_with('"'));

        let decoded: ModelSnapshot = rmp_serde::from_slice(&published.bytes).unwrap();
        let sidecar = SnapshotInferenceEngine::new(cfg);
        assert!(sidecar.current_etag().is_none());
        assert_eq!(sidecar.status().model_version, 0);

        sidecar.swap_snapshot(decoded, Some(published.etag.clone()));
        assert_eq!(
            sidecar.current_etag().as_deref(),
            Some(published.etag.as_str())
        );
        let status = sidecar.status();
        assert_eq!(status.model_version, 1);
        assert!(status.gbdt_trained);
        assert_eq!(status.known_tables, 1);
        assert_eq!(status.sketch_entries, 1);

        let plan_seen = parse_feature_string(
            "tables=[0,0,707]|env=[3,16,24]|var=[8]|operators=[39,1,12,100,16,14,0,12,2,1,1]",
        )
        .unwrap();
        let plan_unseen = parse_feature_string(
            "tables=[0,0,707]|env=[3,16,24]|var=[8]|operators=[36,1,14,100,17,15,0,14,1,0,39,1,14,100,16,14,0,12,2,1,1]",
        )
        .unwrap();

        for (plan, fast) in [
            (&plan_seen, true),
            (&plan_seen, false),
            (&plan_unseen, false),
        ] {
            let p_central = engine.predict(plan, fast);
            let p_sidecar = sidecar.predict(plan, fast);
            assert_eq!(
                p_central.predicted_mem_bytes_p90,
                p_sidecar.predicted_mem_bytes_p90
            );
            assert_eq!(
                p_central.predicted_mem_bytes_p50,
                p_sidecar.predicted_mem_bytes_p50
            );
            assert_eq!(p_central.dominant_tier, p_sidecar.dominant_tier);
            assert_eq!(p_central.model_version, p_sidecar.model_version);
        }

        assert!(!sidecar.is_circuit_breaker_tripped());
        sidecar.set_circuit_breaker(true);
        assert!(sidecar.is_circuit_breaker_tripped());
        assert!(sidecar.status().circuit_breaker_tripped);
    }

    #[test]
    fn test_snapshot_inference_engine_hydrates_from_cache_and_survives_corrupt_cache() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("central.db");
        let cfg = AppConfig {
            db_path: db_path.clone(),
            ..Default::default()
        };
        let store = Arc::new(SqliteStore::open(&db_path, 1000).unwrap());
        let engine = EnsembleEngine::new(cfg.clone(), store).unwrap();

        for i in 0..30 {
            let pipe = format!(
                "tables=[0,0,808]|env=[3,16,24]|var=[8]|operators=[39,1,{},100,16,14,0,12,2,1,1]",
                10 + (i % 5)
            );
            let sample = TelemetrySample {
                digest: format!("c{i}"),
                plan_features: parse_feature_string(&pipe).unwrap(),
                effective_mem_bytes: 50_000_000 + (i as u64) * 1_000_000,
                scan_bytes: 10_000_000,
                scan_rows: 50_000,
                return_rows: 100,
                cpu_cost_ns: 100_000_000,
                spilled_bytes: 0,
                query_time_ms: 20,
                state: "EOF".to_string(),
                timestamp_s: 1700006000 + i as u64,
            };
            engine.observe_execution(&sample).unwrap();
        }
        assert!(engine.retrain_and_promote().unwrap().promoted);

        let published = engine.build_published_snapshot(2).unwrap();
        let valid_cache = dir.path().join("valid.msgpack");
        std::fs::write(&valid_cache, &published.bytes).unwrap();

        let hydrated = SnapshotInferenceEngine::new_with_cache(cfg.clone(), Some(&valid_cache));
        assert_eq!(hydrated.status().model_version, 1);
        assert!(hydrated.status().gbdt_trained);

        let corrupt_cache = dir.path().join("corrupt.msgpack");
        std::fs::write(&corrupt_cache, b"not-valid-msgpack-bytes").unwrap();
        let fallback = SnapshotInferenceEngine::new_with_cache(cfg, Some(&corrupt_cache));
        assert_eq!(fallback.status().model_version, 0);
        assert!(!fallback.status().gbdt_trained);
    }

    #[test]
    fn test_retired_snapshot_is_not_dropped_by_in_flight_reader() {
        let cfg = AppConfig::default();
        let engine = SnapshotInferenceEngine::new(cfg);

        // Simulate an in-flight prediction holding an ArcSwap guard on the old snapshot.
        let in_flight_guard = engine.active.load();
        assert_eq!(engine.retired_snapshot_count(), 0);

        let snap = ModelSnapshot {
            model_version: 2,
            gbdt: None,
            sketch_entries: Vec::new(),
            rls_state: OnlineRlsCalibrator::new().to_state(),
            table_profiles: Vec::new(),
            ingested_samples: 10,
            live_q_error_ewma: 0.1,
        };
        engine.swap_snapshot(snap, Some("\"v2\"".to_string()));

        // While the reader guard is alive, the retired snapshot must be retained by the engine
        // so dropping the reader guard never runs Drop on the HTTP worker thread.
        assert_eq!(engine.retired_snapshot_count(), 1);
        drop(in_flight_guard);
        assert_eq!(engine.retired_snapshot_count(), 1);

        // Background reclamation drops it once strong_count == 1.
        assert_eq!(engine.reclaim_retired_snapshots(), 0);
        assert_eq!(engine.retired_snapshot_count(), 0);
    }
}
