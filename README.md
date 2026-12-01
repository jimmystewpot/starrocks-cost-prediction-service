# StarRocks Cost Prediction Service

A high-performance, self-learning machine learning daemon written in Rust for StarRocks Cost-Based Optimizer (CBO) calibration, Query Queue V2 slot estimation, and Resource Group classification.

[![CI](https://github.com/jimmystewpot/starrocks-cost-prediction-service/actions/workflows/ci.yml/badge.svg)](https://github.com/jimmystewpot/starrocks-cost-prediction-service/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](https://www.rust-lang.org)

---

## Table of Contents

- [Overview & Why StarRocks Needs ML Cost Prediction](#overview--why-starrocks-needs-ml-cost-prediction)
  - [The CBO Cardinality Skew Problem](#the-cbo-cardinality-skew-problem)
  - [Query Queue V2 MBE Slot Allocation](#query-queue-v2-mbe-slot-allocation)
  - [Resource Group Workload Management](#resource-group-workload-management)
- [StarRocks `fe.conf` Configuration](#starrocks-feconf-configuration)
  - [Why Per-FE Localhost Sidecars Matter (FE `HttpClient` 2-Connection Cap)](#why-per-fe-localhost-sidecars-matter-fe-httpclient-2-connection-cap)
  - [Why `fe.features.log` Forwarding Is Preferred Over `/v1/ingest/audit`](#why-fefeatureslog-forwarding-is-preferred-over-v1ingestaudit)
  - [`memCostBytes` Cluster-Total Semantics (Query Queue V2 `MBE` & Resource Groups)](#memcostbytes-cluster-total-semantics-query-queue-v2-mbe--resource-groups)
- [Multi-FE Kubernetes Deployment Architecture](#multi-fe-kubernetes-deployment-architecture)
  - [Role-Based Single Binary (`standalone` | `sidecar` | `central`)](#role-based-single-binary-standalone--sidecar--central)
  - [Endpoint Isolation, Service Mesh mTLS & Optional Bearer Auth](#endpoint-isolation-service-mesh-mtls--optional-bearer-auth)
  - [Cold-Start Shadow-Mode Pre-Warming Runbook](#cold-start-shadow-mode-pre-warming-runbook)
  - [Kubernetes Manifests](#kubernetes-manifests)
- [Architecture & 3-Tier ML Ensemble](#architecture--3-tier-ml-ensemble)
  - [ASCII Architecture Overview](#ascii-architecture-overview)
  - [Tier 1: Structural Plan-Signature Sketch](#tier-1-structural-plan-signature-sketch)
  - [Tier 2: Pure-Rust Multi-Target GBDT Ensemble](#tier-2-pure-rust-multi-target-gbdt-ensemble)
  - [Tier 3: Online Recursive Least Squares (RLS) CBO Calibrator](#tier-3-online-recursive-least-squares-rls-cbo-calibrator)
  - [Confidence Blending & Safety Bounds](#confidence-blending--safety-bounds)
  - [10-Bit Audit Correlation Watermark](#10-bit-audit-correlation-watermark)
  - [Self-Synchronizing Segment Decoder](#self-synchronizing-segment-decoder)
  - [Embedded Analytical Storage (SQLite WAL)](#embedded-analytical-storage-sqlite-wal)
- [HTTP API Reference](#http-api-reference)
  - [`POST /predict_csv`](#post-predict_csv)
  - [`GET /health_check`](#get-health_check)
  - [`POST /v1/predict`](#post-v1predict)
  - [`POST /v1/ingest/features`](#post-v1ingestfeatures)
  - [`POST /v1/ingest/audit`](#post-v1ingestaudit)
  - [`POST /v1/ingest/profile`](#post-v1ingestprofile)
  - [`GET /v1/models/status`](#get-v1modelsstatus)
  - [`GET /v1/models/snapshot`](#get-v1modelssnapshot)
  - [`POST /v1/admin/retrain`](#post-v1adminretrain)
  - [`POST /v1/admin/circuit-breaker`](#post-v1admincircuit-breaker)
  - [`GET /metrics`](#get-metrics)
- [Configuration Reference](#configuration-reference)
- [Build, Test & Run](#build-test--run)
  - [Prerequisites](#prerequisites)
  - [Building from Source](#building-from-source)
  - [Running the Service](#running-the-service)
  - [Running Tests](#running-tests)
  - [Docker & Containerized Deployment](#docker--containerized-deployment)

---

## Overview & Why StarRocks Needs ML Cost Prediction

StarRocks features an advanced Cost-Based Optimizer (CBO) that computes analytical query execution plans using catalog metadata, table statistics (`row_count`, `data_size`), and column histograms. However, in modern high-concurrency production deployments, static CBO resource estimates face inherent statistical limitations.

### The CBO Cardinality Skew Problem

1. **Complex Joins & Skewed Distributions:** Multi-way joins, non-uniform key distributions, and correlated filters break statistical independence assumptions. Static estimates frequently diverge from actual execution memory and execution time by **1 to 3 orders of magnitude**.
2. **External Catalogs:** Queries querying external lakehouses (Apache Iceberg, Apache Hudi, Hive, Delta Lake) often lack up-to-date column histograms or partition statistics, forcing the CBO to rely on coarse heuristics.
3. **Complex Expressions & UDFs:** Scalar predicates, regular expressions, and nested subqueries cannot be reliably estimated prior to execution.

### Query Queue V2 MBE Slot Allocation

StarRocks Query Queue V2 prevents backend (BE) node memory exhaustion and thrashing. When configured with:
```ini
query_queue_slots_estimator_strategy = "MBE"
```
The query queue uses the Memory-Based Estimator (`MBE`) to determine how many concurrency slots a query must occupy:
$$\text{allocated\_slots} = \left\lceil \frac{\text{predictedMemBytes}}{\text{memBytesPerSlot}} \right\rceil$$

When the CBO underestimates memory consumption:
* Large queries are granted too few slots, leading to concurrent query over-admission, heavy memory spilling, and **Backend OOM process terminations**.
* When CBO overestimates memory consumption, queries consume excessive slots, leading to unnecessary queue starvation and artificial throughput bottlenecks.

The **StarRocks Cost Prediction Service** replaces the static CBO `planMemCost` with runtime P90 peak memory predictions (`coord.getPredictedCost()`), ensuring accurate slot reservation.

### Resource Group Workload Management

StarRocks Resource Groups classify and prioritize queries using resource limits. In `ResourceGroupMgr.java`, when cost prediction is enabled, StarRocks evaluates query `max_memory_cost` rules against `predictMemBytes`. Accurate predictions ensure:
* Heavy analytical queries are routed to dedicated high-memory queues or resource groups.
* Interactive dashboards and low-latency queries are protected from noisy neighbors.

---

## StarRocks `fe.conf` Configuration

To enable the cost prediction integration, add the following properties to each StarRocks Frontend (`conf/fe.conf`):

```ini
# ==============================================================================
# StarRocks Machine Learning Query Cost Prediction Configuration
# ==============================================================================

# Enable CBO cost prediction integration
enable_query_cost_prediction = true

# HTTP endpoint address of the StarRocks Cost Prediction Service
# In multi-FE Kubernetes deployments, point each FE at its localhost sidecar:
query_cost_prediction_service_address = "http://127.0.0.1:8080"

# Enable asynchronous plan feature telemetry logging (writes to fe.features.log)
enable_plan_feature_collection = true

# Optional: Health check polling interval in seconds (default: 30)
query_cost_predictor_healthchk_interval = 30
```

### How StarRocks Interacts with the Service

1. **Background Health Check (`GET /health_check`):**
   A dedicated daemon thread in `CostPredictor.java` polls `/health_check` every 30 seconds. If the endpoint responds with HTTP `200 OK`, `ServiceBasedCostPredictor.isAvailable()` evaluates to `true`.
2. **Compilation Hot-Path Prediction (`POST /predict_csv`):**
   In `StmtExecutor.java`, immediately before query deployment, the coordinator executes `predictor.tryPredictMemoryBytes(execPlan)`. It serializes the plan features to CSV and POSTs to `/predict_csv`. StarRocks FE does **not** send authentication headers on `/predict_csv` or `/health_check`.
3. **Offline Ingestion (`fe.features.log`):**
   Upon query completion, `AuditLogBuilder.java` appends the full plan feature vector and runtime execution metrics (`memCostBytes`, `cpuCostNs`, `scanBytes`, `returnRows`, `spilledBytes`) to `log/fe.features.log`.

### Why Per-FE Localhost Sidecars Matter (FE `HttpClient` 2-Connection Cap)

In StarRocks FE (`CostPredictor.java`), the HTTP client is initialized with `HttpClients.createDefault()`, which uses `PoolingHttpClientConnectionManager` with **`defaultMaxPerRoute = 2`** and **no socket read timeout** (`SO_TIMEOUT = 0`):

* All compile-time prediction requests from a StarRocks FE node share at most **2 concurrent HTTP connections**.
* At `5 ms` cross-AZ/service-mesh RTT, a single FE node is capped at `2 / 0.005 = 400 queries/sec` before compile threads queue up.
* Running a read-only inference sidecar on `127.0.0.1` (bypassing the service mesh on loopback) keeps latency at `~25 µs` (`p99 < 250 µs`), sustaining `> 10,000 queries/sec` per FE on those same 2 persistent connections.

### Why `fe.features.log` Forwarding Is Preferred Over `/v1/ingest/audit`

`POST /v1/ingest/audit` relies on correlating `predictMemBytes` back to an in-memory `InFlightCache` using the 10-bit plan-hash watermark. In multi-FE production clusters, forwarding `fe.features.log` from each FE sidecar to Central's `POST /v1/ingest/features` is strongly preferred because:

1. **Exact plan-to-actual pairing:** Every `fe.features.log` line contains both the exact plan feature vector and the actual runtime execution metrics (`memCostBytes`, `spilledBytes`, `scanBytes`, `cpuCostNs`, `state`) in one self-contained record.
2. **Zero watermark collisions:** High concurrency or identical memory predictions across queries cannot mis-correlate a 10-bit watermark.
3. **Works cleanly across multiple FEs & during shadow pre-warming:** No shared in-flight prediction cache is needed across pods, and `fe.features.log` is written even while `enable_query_cost_prediction = false`.

### `memCostBytes` Cluster-Total Semantics (Query Queue V2 `MBE` & Resource Groups)

StarRocks `AuditLogBuilder` reports `memCostBytes` as the **cluster-total sum of peak memory across all Backend (BE) nodes** participating in the query — **not** per-BE peak memory. Because this service trains directly on `memCostBytes + spilledBytes`, its P90 prediction (`predicted_mem_bytes_p90` / `/predict_csv`) is also in **cluster-total bytes**.

Keep this unit in mind when configuring StarRocks workload management:

* **Query Queue V2 `MBE` (`query_queue_slots_estimator_strategy = "MBE"`):** Size `memBytesPerSlot` against total cluster query memory capacity (or `num_be_nodes × per_be_slot_bytes`) rather than a single BE's memory budget, so `ceil(predictedMemBytes / memBytesPerSlot)` reserves the intended fraction of cluster slots.
* **Resource Group `plan_mem_cost_range` / `max_memory_cost`:** Express thresholds in cluster-total bytes (e.g., if a 10-BE cluster allows 20 GiB per BE for medium queries, the cluster-total threshold is `200 GiB`, not `20 GiB`).

---

## Multi-FE Kubernetes Deployment Architecture

Running independent standalone instances per FE causes each FE to observe only a fraction of cluster queries, diverge in model weights, and waste FE pod CPU/RAM on GBDT training. Instead, deploy the **same single Rust binary** in two coordinated roles:

```text
  FE-0 Pod                      FE-1 Pod                      FE-2 Pod
 ┌────────────────────┐        ┌────────────────────┐        ┌────────────────────┐
 │ FE-0 ──► Sidecar-0 │        │ FE-1 ──► Sidecar-1 │        │ FE-2 ──► Sidecar-2 │
 │ 127.0.0.1:8080     │        │ 127.0.0.1:8080     │        │ 127.0.0.1:8080     │
 │ (read-only ArcSwap)│        │ (read-only ArcSwap)│        │ (read-only ArcSwap)│
 └─┬────────────────▲─┘        └─┬────────────────▲─┘        └─┬────────────────▲─┘
   │ POST           │ GET        │ POST           │ GET        │ POST           │ GET
   │ /v1/ingest/    │ /v1/models/│ /v1/ingest/    │ /v1/models/│ /v1/ingest/    │ /v1/models/
   │ features       │ snapshot   │ features       │ snapshot   │ features       │ snapshot
   ▼                │ (ETag)     ▼                │ (ETag)     ▼                │ (ETag)
 ┌──────────────────┴─────────────────────────────┴─────────────────────────────┴──┐
 │               SINGLE CENTRAL RECEIVER / TRAINER (Deployment + PVC)              │
 │  • Merges fe.features.log from ALL FEs into ONE SQLite WAL + ONE Engine         │
 │  • Updates ONE canonical TableCatalog + Tier 1 Sketch + Tier 3 RLS              │
 │  • Trains ONE Tier 2 GBDT + holdout Q-Error gate (Rayon)                        │
 │  • Publishes versioned immutable ModelSnapshot (all 3 tiers + TableCatalog)     │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

### Role-Based Single Binary (`standalone` | `sidecar` | `central`)

Select the role via `SR_PREDICTOR_MODE`:

| Mode | SQLite / PVC | Serves `/predict_csv` | Ingests Telemetry | Trains GBDT | Snapshot Sync |
|---|---|---|---|---|---|
| `standalone` *(default)* | Local SQLite | Yes | Yes (HTTP + optional local tailer) | Yes | Serves `GET /v1/models/snapshot` |
| `sidecar` | **None** (emptyDir cache + checkpoint only) | Yes (`127.0.0.1`) | Tails local `fe.features.log` → forwards to Central | **No** (read-only `ArcSwap`) | Polls Central `GET /v1/models/snapshot` (ETag) |
| `central` | SQLite WAL on PVC | Disabled (`404`) | Yes (`POST /v1/ingest/*`) | Yes | Serves `GET /v1/models/snapshot` (ETag) |

* **Zero multi-FE drift:** Sidecars never mutate local models. Every sidecar atomically swaps the full immutable `ModelSnapshot` (Tier 1 Sketch + Tier 2 GBDT + Tier 3 RLS + `TableCatalog`) via a single `ArcSwap::store`, converging to byte-identical predictions within one poll interval (`SR_PREDICTOR_SNAPSHOT_POLL_INTERVAL_SECS`, default 15s).
* **Resilient forwarding:** Sidecars read bounded raw-line batches from `fe.features.log`, handle `429 Retry-After` and `5xx` with exponential backoff (1s–60s), and commit their atomic JSON checkpoint (`SR_PREDICTOR_CHECKPOINT_PATH`) **only after Central returns `200 OK`**. Central returns `503 Service Unavailable` if SQLite persistence fails so batches are never dropped on transient storage errors.
* **Graceful degradation:** If Central restarts or is unreachable, sidecars continue serving predictions from their last known snapshot (and hydrate from `SR_PREDICTOR_SNAPSHOT_CACHE_PATH` on container restart).

### Endpoint Isolation, Service Mesh mTLS & Optional Bearer Auth

* **Selectable ports (env-var-only config):** Listen addresses and ports are configured exclusively via environment variables (`SR_PREDICTOR_BIND_ADDR` and `SR_PREDICTOR_ADMIN_BIND_ADDR`; there are no CLI flags).
* **Dual-listener isolation:** When `SR_PREDICTOR_ADMIN_BIND_ADDR` is set (e.g. `0.0.0.0:9090`), `/metrics`, `/v1/models/status`, and `/v1/admin/*` move to the admin listener while `GET /health_check` is served on **both** listeners. This lets sidecars bind `/predict_csv` strictly to `127.0.0.1:8080` (unreachable from outside the pod and bypassing the service mesh proxy) while kubelet `httpGet` probes and Prometheus reach `:9090` on the Pod IP.
* **Service mesh + optional Bearer token:** In Kubernetes clusters with a service mesh (Istio, Linkerd, Cilium), mTLS + `AuthorizationPolicy` is the recommended way to authorize sidecar ↔ central traffic. For non-mesh clusters or defense-in-depth, set `SR_PREDICTOR_AUTH_TOKEN` (from a Kubernetes `Secret` via `secretKeyRef`) on both Central and sidecars: `/v1/ingest/*`, `/v1/models/snapshot`, and `/v1/admin/*` then require `Authorization: Bearer <token>`, while `/predict_csv`, `/v1/predict`, `/health_check`, `/metrics`, and `/v1/models/status` remain open for StarRocks FE, kubelet probes, and Prometheus.

### Cold-Start Shadow-Mode Pre-Warming Runbook

On a brand-new cluster with zero telemetry, Tier 3 RLS starts at `w_mem = 1.0 * cbo_mem`, which can pass through StarRocks CBO's inflated multi-hundred-GB / TB estimates on day 1. Always pre-warm in shadow mode before enabling live predictions:

1. **Deploy Central and FE sidecars** using the manifests in `deploy/kubernetes/`.
2. **Enable telemetry collection only** in `fe.conf` (keep live prediction off):
   ```ini
   enable_plan_feature_collection = true
   enable_query_cost_prediction = false
   query_cost_prediction_service_address = "http://127.0.0.1:8080"
   ```
3. **Collect or backfill representative workload telemetry:** Either let production traffic run until Central accumulates sufficient samples, or backfill historical `fe.features.log` files directly into Central:
   ```bash
   curl -X POST http://<central-host>:8080/v1/ingest/features \
     -H "Content-Type: text/plain" \
     --data-binary @fe.features.log
   ```
4. **Trigger (or wait for) retraining and verify holdout Q-Error** on Central's admin port:
   ```bash
   curl -X POST http://<central-host>:9090/v1/admin/retrain
   curl http://<central-host>:9090/v1/models/status
   ```
   Confirm `gbdt_trained: true`, `model_version >= 1`, and acceptable `holdout_metrics.q_error_p50` / `q_error_p90`.
5. **Confirm sidecars have synced** the trained snapshot (`model_version >= 1` on each FE pod's `:9090/v1/models/status`).
6. **Enable live cost prediction in StarRocks FE:**
   ```sql
   ADMIN SET FRONTEND CONFIG ("enable_query_cost_prediction" = "true");
   ```
   *(And persist `enable_query_cost_prediction = true` in `fe.conf`.)* If you ever need an emergency kill switch without restarting FEs, trip the circuit breaker (`POST :9090/v1/admin/circuit-breaker` with `{"tripped": true}`) so `/health_check` returns `503` and StarRocks FE cleanly bypasses ML prediction on its next health check.

### Kubernetes Manifests

Ready-to-adapt manifests are included under [`deploy/kubernetes/`](deploy/kubernetes/):

* [`deploy/kubernetes/central-deployment.yaml`](deploy/kubernetes/central-deployment.yaml) — `PersistentVolumeClaim` (10Gi RWO), single-replica `Deployment` (`Recreate` strategy, dual listeners, probes, Prometheus annotations), and `ClusterIP` `Service`.
* [`deploy/kubernetes/fe-sidecar-example.yaml`](deploy/kubernetes/fe-sidecar-example.yaml) — StarRocks FE `StatefulSet` example with the co-located `cost-predictor-sidecar` container, shared `emptyDir` FE log mount (`readOnly: true` in sidecar), `emptyDir` state volume for checkpoint & snapshot cache, loopback-only `:8080` inference, and `:9090` probes/metrics.

---

## Architecture & 3-Tier ML Ensemble

The service is packaged as a single standalone Rust binary with strictly separated execution planes:

### ASCII Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                         STARROCKS FRONTEND (FE) NODES                                           │
│  ┌─────────────────────────────────────────┐       ┌─────────────────────────────────────────┐  │
│  │ StmtExecutor (Query Compile Hot Path)   │       │ Telemetry Sources (Post-Execution)      │  │
│  │ • POST /predict_csv (Max 2 Conns/FE!)   │       │ • fe.features.log (PlanFeatures+Actuals)│  │
│  │ • GET  /health_check (Every 30s)        │       │ • starrocks_audit_tbl__ / fe.audit.log  │  │
│  │ └───────────────────┬───────────────────┘       │ • FE HTTP /api/profile (Query Profiles) │  │
└────────────────────────┼───────────────────────────┴────────────────────┬────────────────────┘  │
                         │ Sync HTTP (TCP_NODELAY, p99 < 250µs)           │ Async Push / Tail / Poll
                         ▼                                                ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                 starrocks-cost-predictor (Single Rust Binary)                                   │
│                                                                                                 │
│  ╔═════════════════════════════════════════╗       ╔═════════════════════════════════════════╗  │
│  ║ 1. HOT INFERENCE PLANE (Tokio / Axum)   ║       ║ 2. ASYNC INGESTION PLANE                ║  │
│  ║ • Zero-alloc CSV & Pipe Tokenizer       ║       ║ • File Tailer (notify + inode seek)     ║  │
│  ║ • Self-Synchronizing Segment Decoder    ║       ║ • HTTP Ingest API (/v1/ingest/*)        ║  │
│  ║ • Reads ModelSnapshot via ArcSwap       ║       ║ • In-Flight Prediction Correlator       ║  │
│  ║ • Pure-Sync CPU Execution (< 25µs)      ║       ║ • Spill & OOM Label Normalizer          ║  │
│  ╚═══════════════════╤═════════════════════╝       ╚════════════╤══════════════════╤═════════╝  │
│                      │ Lock-Free Pointer Load (~1ns)            │ Real-time        │ Batched    │
│                      ▼                                          ▼ (<1ms)           ▼ Append     │
│  ╔═══════════════════════════════════════════════════════════════════════╗  ┌────────────────┐  │
│  ║ 3. IN-MEMORY MODEL SNAPSHOT & LIVE SKETCHES                           ║  │ Embedded Store │  │
│  ║ ┌─────────────────────────┐ ┌───────────────────┐ ┌─────────────────┐ ║  │ (SQLite WAL    │  │
│  ║ │ Tier 1: Bounded Sketch  │ │ Tier 2: ArcSwap   │ │ Tier 3: Sharded │ ║  │  via rusqlite  │  │
│  ║ │ PlanHash ──► EWMA P50/90│ │ Multi-Target GBDT │ │ Online RLS CBO  │ ║  │  bundled +     │  │
│  ║ │ & Row-Scaling Factor    │ │ Ensemble (P50/P90)│ │ Calibrator      │ ║  │  Model Blobs)  │  │
│  ║ └─────────────────────────┘ └─────────▲─────────┘ └─────────────────┘ ║  └────────┬───────┘  │
│  ╚═══════════════════════════════════════╪═══════════════════════════════╝           │          │
│                                          │ Atomic Pointer Swap (ArcSwap::store)      │          │
│                                          │                                           ▼          │
│  ╔═══════════════════════════════════════╧═══════════════════════════════════════════════════╗  │
│  ║ 4. BACKGROUND TRAINING PLANE (Dedicated Rayon Thread Pool)                                ║  │
│  ║ • Triggered every N mins or M new queries (or Drift Detected in Q-Error)                  ║  │
│  ║ • Cost-stratified training window from embedded SQLite WAL store                          ║  │
│  ║ • Trains Pure-Rust GBDT trees (mem_p90, mem_p50, scan_bytes, return_rows, cpu_ns, spill)  ║  │
│  ║ • Validates holdout Q-Error before promoting snapshot to ArcSwap                          ║  │
│  ╚═══════════════════════════════════════════════════════════════════════════════════════════╝  │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### Tier 1: Structural Plan-Signature Sketch

* **Latency:** `~2µs` | **Storage:** Lock-free in-memory `DashMap` (bounded LRU, up to 100,000 templates).
* **Deterministic Template Hash:** Computes `xxh3_64` over the plan structure (tables, physical operator sequence, broadcast flags, distribution types, aggregate groupings), while excluding volatile runtime cardinalities and byte sizes. Identical SQL templates on growing tables hash to the exact same signature.
* **Cardinality Elasticity:** Adjusts historical memory consumption using input cardinality delta:
  $$\Delta r = \text{clamp}(\text{scan\_est\_log\_sum\_rows} - \text{ewma\_ref\_scan\_log\_rows}, -2.0, 2.0)$$
  $$\hat{y}_{\text{tier1, p50}} = \text{ewma\_log\_mem} + 0.5 \cdot \Delta r$$
  $$\hat{y}_{\text{tier1, p90}} = \hat{y}_{\text{tier1, p50}} + 1.2816 \sqrt{\max(0.04, \text{ewma\_var\_log\_mem})}$$

### Tier 2: Pure-Rust Multi-Target GBDT Ensemble

* **Latency:** `~15µs` | **Engine:** Native Rust Gradient Boosted Decision Tree learner (`src/model/gbdt.rs`).
* **Zero C++/FFI Dependencies:** Compiles in under 2 seconds, flat cache-aligned `Vec<TreeNode>` traversal, serialized with `rmp-serde` (MessagePack).
* **Multi-Target Loss Functions:**
  1. `mem_p90`: Pinball / Quantile Loss ($\alpha = 0.90$):
     $$\mathcal{L}_{0.90}(y, \hat{y}) = \max(0.90 \cdot (y - \hat{y}), 0.10 \cdot (\hat{y} - y))$$
     Penalizes memory under-prediction 9x more heavily than over-prediction to guarantee safe P90 bounds.
  2. `mem_p50`, `scan_bytes_p50`, `return_rows_p50`, `cpu_ns_p50`: Huber Loss ($\delta = 1.0$) for outlier-resistant median estimation.
  3. `spill_prob`: Binary logistic / squared-error classification for query memory spilling risk.

### Tier 3: Online Recursive Least Squares (RLS) CBO Calibrator

* **Latency:** `~1µs` | **Role:** Cold-start protection on fresh clusters or queries touching 100% unseen tables.
* **Mechanism:** 6-dimensional linear regressor with forgetting factor $\lambda = 0.995$:
  $$\mathbf{x}_{\text{rls}} = \begin{bmatrix} 1.0 & \text{cbo\_est\_total\_mem\_log} & \text{scan\_est\_log\_sum\_rows} & \ln(1 + \text{join\_count}) & \ln(1 + \text{agg\_count}) & \text{env\_dop\_log} \end{bmatrix}^T$$
* **Cold-Start Prior:** Initialized at $\mathbf{w}_0 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]^T$ and $\mathbf{P}_0 = 10 \cdot \mathbf{I}$. Directly predicts CBO estimates on uncalibrated tables, adding a $+0.693$ ($2\times$) safety margin until historical telemetry updates the weights.

### Confidence Blending & Safety Bounds

Predictions from all three tiers are continuously blended based on statistical confidence:
1. $c_1 \in [0, 0.95] = \min\left(0.95, \frac{n_{\text{hits}}}{n_{\text{hits}} + 5} \cdot e^{-0.20 \cdot \sigma^2} \cdot e^{-0.15 \cdot |\Delta r|}\right)$
2. $c_2 \in [0, 0.90] = \mathbb{I}(\text{gbdt\_trained}) \cdot (0.45 + 0.45 \cdot \text{known\_table\_ratio})$
3. Normalized weights: $w_1 = c_1$, $w_2 = (1 - w_1) c_2$, $w_3 = 1 - w_1 - w_2$.
4. **Safety Clamping:**
   * Upper bound derived from StarRocks hardware profile `env_2`:
     $$\text{max\_bytes} = \max\left(\text{default\_fallback}, \text{numBeNodes} \times \exp(\min(40, \text{env\_2} + 1)) \times 2.0\right)$$
   * Final memory is clamped to `[SR_PREDICTOR_MIN_PREDICTED_MEM_BYTES, max_bytes]`.

### 10-Bit Audit Correlation Watermark

StarRocks FE's `POST /predict_csv` protocol only returns a single integer (`long` bytes). To correlate subsequent audit logs (`fe.audit.log` / `starrocks_audit_tbl__`) with earlier in-flight query predictions, the service watermarks the lowest 10 bits:
$$\text{watermarked\_bytes} = (\text{bytes} \ \& \ \neg\text{0x3FF}) \mid (\text{plan\_hash} \ \& \ \text{0x3FF})$$
This jitters the response by less than $1\text{ KiB}$ (negligible on megabytes/gigabytes) while enabling collision-free in-flight correlation against the `InFlightCache` ring buffer.

### Self-Synchronizing Segment Decoder

StarRocks physical plan features iterate over `OperatorType` enums. Different operators emit vectors of varying lengths ($L \in \{7, 8, 10, 11\}$). Because operator ordinals increase monotonically, our decoder uses a 2-step lookahead dynamic programming path to establish operator boundaries. The decoder is **100% immune to StarRocks minor and major version upgrade skew**.

### Embedded Analytical Storage (SQLite WAL)

Instead of embedding heavy C++ analytical engines like DuckDB (which require 10+ minute compilation times and consume variable memory), the service embeds `rusqlite` with the `bundled` feature:
* Compiles in **5 seconds**.
* Uses $< 10\text{ MB}$ of RAM.
* Non-blocking readers with single-threaded WAL writer.
* Cost-stratified sample compaction maintains up to 50,000 samples across 5 memory strata (`<10MB`, `10-100MB`, `100MB-1GB`, `1-10GB`, `>10GB`), capping database size at 250,000 stratified samples.

---

## HTTP API Reference

### `POST /predict_csv`

StarRocks FE native prediction endpoint. Invoked synchronously on the query compile hot path.

* **Content-Type:** `text/csv`
* **Response:** `text/plain` containing predicted P90 peak memory bytes.
* **SRE Guarantee:** **Zero HTTP 500 policy**. Malformed CSV or parsing errors immediately return the safe default fallback (`67,108,864` bytes) with HTTP `200 OK`.

#### Example Request

```bash
curl -X POST http://127.0.0.1:8080/predict_csv \
  -H "Content-Type: text/csv" \
  --data-binary $'tables_0,tables_1,tables_2,env_0,env_1,env_2,var_0,operators_0,operators_1,operators_2,operators_3,operators_4,operators_5,operators_6,operators_7,operators_8,operators_9,operators_10\nlineitem,orders,0,3,16,24,8,1,1,18,128,15,14,0,100,5,2,1'
```

#### Example Response

```
536871234
```

---

### `GET /health_check`

StarRocks FE daemon health check endpoint.

* **Response:** `text/plain`
* **Status Codes:**
  * `200 OK`: Service healthy and circuit breaker closed.
  * `503 Service Unavailable`: Circuit breaker open. StarRocks FE will disable prediction until next poll.

#### Example Request

```bash
curl -i http://127.0.0.1:8080/health_check
```

#### Example Response

```http
HTTP/1.1 200 OK
content-type: text/plain; charset=utf-8
content-length: 3

ok
```

---

### `POST /v1/predict`

Extended multi-target prediction API for advanced integrations, query gateways, and diagnostic tooling.

* **Content-Type:** `application/json` or `text/csv`
* **Response:** `application/json`

#### Example Request

```bash
curl -X POST http://127.0.0.1:8080/v1/predict \
  -H "Content-Type: text/csv" \
  --data-binary $'tables_0,tables_1,tables_2,env_0,env_1,env_2,var_0,operators_0,operators_1,operators_2,operators_3,operators_4,operators_5,operators_6,operators_7,operators_8,operators_9,operators_10\nlineitem,orders,0,3,16,24,8,1,1,18,128,15,14,0,100,5,2,1'
```

#### Example Response

```json
{
  "predicted_mem_bytes_p90": 536871234,
  "predicted_mem_bytes_p50": 341829012,
  "predicted_scan_bytes": 1073741824,
  "predicted_return_rows": 150000,
  "predicted_cpu_cost_ns": 450000000,
  "spill_probability": 0.03,
  "confidence": 0.88,
  "tier_weights": [0.65, 0.30, 0.05],
  "dominant_tier": "sketch_tier1",
  "model_version": 4,
  "latency_us": 18
}
```

---

### `POST /v1/ingest/features`

Ingests line-delimited records (or JSON `{"lines": [...]}`) from StarRocks `fe.features.log`. Disabled (`404`) in `sidecar` mode. Protected by `SR_PREDICTOR_AUTH_TOKEN` when configured.

* **Content-Type:** `text/plain` or `application/json`
* **Status Codes:**
  * `200 OK`: Batch persisted (`{"ingested": N, "errors": M}`; individual malformed lines increment `errors` without failing the batch).
  * `429 Too Many Requests`: Ingestion concurrency semaphore saturated (`Retry-After: 1`).
  * `503 Service Unavailable`: SQLite persistence failed (sidecars retry without advancing their log checkpoint).

#### Example Request

```bash
curl -X POST http://127.0.0.1:8080/v1/ingest/features \
  -H "Content-Type: text/plain" \
  -d 'digest=abc12345|cpuCostNs=125000000|memCostBytes=45000000|scanBytes=10485760|scanRows=50000|returnRows=100|spilledBytes=0|time=125|state=EOF|catalog=default_catalog|database=tpch|tables=[lineitem,orders,0]|env=[3,16,24]|var=[8]|operators=[1,1,18,128,15,14,0,100,5,2,1]'
```

#### Example Response

```json
{
  "ingested": 1,
  "errors": 0
}
```

---

### `POST /v1/ingest/audit`

Ingests StarRocks query completion audit records from `starrocks_audit_tbl__` or `fe.audit.log`.

* **Content-Type:** `application/json`
* **Response:** `application/json`

#### Example Request

```bash
curl -X POST http://127.0.0.1:8080/v1/ingest/audit \
  -H "Content-Type: application/json" \
  -d '[{
    "queryId": "e0a29ef1-4b1a-11ef-8b29-00163e000001",
    "timestamp": 1730000000,
    "queryTime": 450,
    "memCostBytes": 104857600,
    "predictMemBytes": 104858450,
    "cpuCostNs": 950000000,
    "scanBytes": 52428800,
    "scanRows": 250000,
    "returnRows": 500,
    "spilledBytes": 0,
    "state": "EOF"
  }]'
```

#### Example Response

```json
{
  "correlated": 1,
  "unmatched": 0
}
```

---

### `POST /v1/ingest/profile`

Ingests detailed StarRocks Runtime Query Profiles (JSON or text tree) for operator-level telemetry calibration.

* **Content-Type:** `application/json` or `text/plain`
* **Response:** `application/json`

#### Example Request

```bash
curl -X POST http://127.0.0.1:8080/v1/ingest/profile \
  -H "Content-Type: application/json" \
  -d '{"query_id": "e0a29ef1-4b1a-11ef-8b29-00163e000001", "peak_memory": 104857600, "operators": []}'
```

#### Example Response

```json
{
  "status": "profile_ingested"
}
```

---

### `GET /v1/models/status`

Inspects active model snapshot metrics, cache sizes, and training telemetry.

* **Response:** `application/json`

#### Example Request

```bash
curl http://127.0.0.1:8080/v1/models/status
```

#### Example Response

```json
{
  "model_version": 4,
  "gbdt_trained": true,
  "sketch_entries": 1420,
  "known_tables": 38,
  "ingested_samples": 45120,
  "stratum_counts": [10000, 10000, 10000, 9500, 5620],
  "live_q_error_ewma": 0.14,
  "circuit_breaker_tripped": false,
  "holdout_metrics": {
    "pinball_p90": 0.082,
    "q_error_p50": 1.12,
    "q_error_p90": 1.65,
    "validation_samples": 9024
  }
}
```

---

### `GET /v1/models/snapshot`

Serves the latest serialized `ModelSnapshot` (Tier 1 Sketch + Tier 2 GBDT + Tier 3 RLS + `TableCatalog`) in MessagePack format for sidecar synchronization. Enabled in `central` and `standalone` modes (`404` in `sidecar` mode). Protected by `SR_PREDICTOR_AUTH_TOKEN` when configured.

* **Request Headers:** Optional `If-None-Match: "<etag>"` (supports comma-separated ETag lists per RFC 9110).
* **Status Codes:**
  * `200 OK`: `Content-Type: application/x-msgpack`, `ETag: "v<ver>-r<rev>-<xxh3>"`, `X-Model-Version: <ver>`, `Cache-Control: no-store`.
  * `304 Not Modified`: Empty body when `If-None-Match` matches the current snapshot ETag.

---

### `POST /v1/admin/retrain`

Manually triggers a synchronous GBDT retraining and holdout Q-Error promotion check over stored SQLite WAL samples, immediately refreshing the published snapshot if promoted. Disabled (`404`) in `sidecar` mode. Protected by `SR_PREDICTOR_AUTH_TOKEN` when configured.

* **Response:** `application/json`

#### Example Request

```bash
curl -X POST http://127.0.0.1:9090/v1/admin/retrain
```

#### Example Response

```json
{
  "promoted": true,
  "model_version": 5,
  "training_samples": 45120,
  "holdout_metrics": {
    "pinball_p90": 0.078,
    "q_error_p50": 1.10,
    "q_error_p90": 1.58,
    "validation_samples": 9024
  }
}
```

---

### `POST /v1/admin/circuit-breaker`

Manually trip or reset the service circuit breaker for operational maintenance or rolling upgrades.

* **Content-Type:** `application/json`
* **Response:** `application/json`

#### Example Request

```bash
curl -X POST http://127.0.0.1:8080/v1/admin/circuit-breaker \
  -H "Content-Type: application/json" \
  -d '{"tripped": true}'
```

#### Example Response

```json
{
  "circuit_breaker_tripped": true
}
```

---

### `GET /metrics`

Exposes service operational metrics in Prometheus text exposition format.

* **Content-Type:** `text/plain; version=0.0.4`

#### Example Request

```bash
curl http://127.0.0.1:8080/metrics
```

#### Example Output

```text
# HELP starrocks_cost_predictor_predict_csv_requests_total Total POST /predict_csv requests
# TYPE starrocks_cost_predictor_predict_csv_requests_total counter
starrocks_cost_predictor_predict_csv_requests_total 12450
# HELP starrocks_cost_predictor_model_version Active GBDT ensemble model version
# TYPE starrocks_cost_predictor_model_version gauge
starrocks_cost_predictor_model_version 4
# HELP starrocks_cost_predictor_predict_latency_ns Prediction latency histogram in nanoseconds
# TYPE starrocks_cost_predictor_predict_latency_ns histogram
starrocks_cost_predictor_predict_latency_ns_bucket{le="25000"} 11200
starrocks_cost_predictor_predict_latency_ns_bucket{le="100000"} 12440
starrocks_cost_predictor_predict_latency_ns_bucket{le="+Inf"} 12450
starrocks_cost_predictor_predict_latency_ns_sum 249000000
starrocks_cost_predictor_predict_latency_ns_count 12450
# HELP starrocks_cost_predictor_forward_batches_total Total feature log batches forwarded to central
# TYPE starrocks_cost_predictor_forward_batches_total counter
starrocks_cost_predictor_forward_batches_total 42
# HELP starrocks_cost_predictor_snapshot_sync_total Total model snapshots synced from central
# TYPE starrocks_cost_predictor_snapshot_sync_total counter
starrocks_cost_predictor_snapshot_sync_total 4
# HELP starrocks_cost_predictor_snapshot_served_total Total model snapshot payloads served to sidecars
# TYPE starrocks_cost_predictor_snapshot_served_total counter
starrocks_cost_predictor_snapshot_served_total 12
```

---

## Configuration Reference

The service is configured exclusively via environment variables (no CLI flags; all listen ports are selectable via `SR_PREDICTOR_BIND_ADDR` and `SR_PREDICTOR_ADMIN_BIND_ADDR`). Standard prefixes `SR_PREDICTOR_*` and `STARROCKS_COST_PREDICTOR_*` are supported interchangeably:

| Variable | Default Value | Type | Description & Production Sizing |
|---|---|---|---|
| `SR_PREDICTOR_MODE` | `standalone` | String | Operating role: `standalone`, `sidecar`, or `central`. |
| `SR_PREDICTOR_BIND_ADDR` | `0.0.0.0:8080` | String | Primary TCP listen address and port (`127.0.0.1:8080` recommended in `sidecar` mode). |
| `SR_PREDICTOR_ADMIN_BIND_ADDR` | *(None)* | String | Optional second TCP listen address and port (e.g. `0.0.0.0:9090`) for `/metrics`, `/v1/models/status`, `/v1/admin/*`, and `/health_check`. |
| `SR_PREDICTOR_AUTH_TOKEN` | *(None)* | String | Optional Bearer token protecting `/v1/ingest/*`, `/v1/models/snapshot`, and `/v1/admin/*`. Sidecars send it automatically when set. |
| `SR_PREDICTOR_CENTRAL_URL` | *(None)* | String | Required in `sidecar` mode. Base HTTP URL of Central (e.g. `http://starrocks-cost-predictor-central:8080`). |
| `SR_PREDICTOR_DB_PATH` | `data/cost_predictor.db` | Path | SQLite WAL embedded database file location (`standalone` and `central` modes only). |
| `SR_PREDICTOR_FEATURES_LOG_PATH` | *(None)* | Path | Optional path to `fe.features.log` (tailed into local SQLite in `standalone` or forwarded to Central in `sidecar` mode). |
| `SR_PREDICTOR_CHECKPOINT_PATH` | *(Temp dir)* | Path | Atomic JSON checkpoint file for `fe.features.log` tailing in `sidecar` mode. |
| `SR_PREDICTOR_SNAPSHOT_CACHE_PATH` | *(None)* | Path | Optional local file on `emptyDir` to cache the last synced `ModelSnapshot` across sidecar restarts. |
| `SR_PREDICTOR_SNAPSHOT_POLL_INTERVAL_SECS` | `15` | Integer | Sidecar poll interval in seconds for `GET /v1/models/snapshot` ETag checks. |
| `SR_PREDICTOR_SNAPSHOT_PUBLISH_INTERVAL_SECS` | `30` | Integer | Central interval in seconds to republish cached `ModelSnapshot` when online state updates between GBDT retrains. |
| `SR_PREDICTOR_FORWARD_INTERVAL_MS` | `2000` | Integer | Sidecar poll interval in milliseconds for forwarding `fe.features.log` batches. |
| `SR_PREDICTOR_FORWARD_BATCH_MAX_LINES` | `500` | Integer | Maximum raw log lines per forwarded `POST /v1/ingest/features` batch. |
| `SR_PREDICTOR_FORWARD_BATCH_MAX_BYTES` | `1048576` (1 MiB) | Integer | Maximum payload bytes per forwarded batch (bounds sidecar buffer memory). |
| `SR_PREDICTOR_HTTP_CLIENT_TIMEOUT_SECS` | `10` | Integer | Request timeout in seconds for sidecar → central HTTP calls. |
| `SR_PREDICTOR_MIN_PREDICTED_MEM_BYTES` | `1048576` (1 MiB) | Integer | Absolute lower bound clamp for predicted peak memory bytes. |
| `SR_PREDICTOR_FALLBACK_MEM_BYTES` | `67108864` (64 MiB) | Integer | Safe fallback value returned when malformed or unparseable inputs occur. |
| `SR_PREDICTOR_MAX_CLUSTER_MEM_MULTIPLIER` | `2.0` | Float | Multiplier applied to hardware BE profile (`numBeNodes * exp(env_2 + 1)`) to establish upper memory clamp. |
| `SR_PREDICTOR_MAX_SKETCH_ENTRIES` | `100000` | Integer | Maximum capacity of Tier 1 plan-hash sketch cache before LRU eviction. (~15 MB RAM for 100k entries). |
| `SR_PREDICTOR_MIN_NEW_SAMPLES_FOR_RETRAIN` | `200` | Integer | Minimum newly ingested queries required before triggering automated GBDT retrain. |
| `SR_PREDICTOR_RETRAIN_INTERVAL_SECS` | `300` (5 min) | Integer | Periodic timer interval in seconds for background model retraining evaluations. |
| `SR_PREDICTOR_DRIFT_Q_ERROR_THRESHOLD` | `1.2` | Float | EWMA log Q-Error threshold above which drift retraining is immediately triggered ($e^{1.2} \approx 3.32\times$ median error). |

---

## Build, Test & Run

### Prerequisites

* **Rust Toolchain:** Rust 1.85+ (Edition 2024). Install via [rustup](https://rustup.rs):
  ```bash
  rustup update stable
  ```
* **C Compiler:** Standard `cc` or `clang` for `rusqlite` bundled SQLite compilation.

### Building from Source

```bash
# Clone the repository
git clone https://github.com/jimmystewpot/starrocks-cost-prediction-service.git
cd starrocks-cost-prediction-service

# Build optimized release binary
cargo build --release

# The compiled binary is located at target/release/starrocks-cost-prediction-service
```

### Running the Service

```bash
# Set configuration options
export SR_PREDICTOR_BIND_ADDR="0.0.0.0:8080"
export SR_PREDICTOR_DB_PATH="data/cost_predictor.db"
export SR_PREDICTOR_FEATURES_LOG_PATH="/opt/starrocks/fe/log/fe.features.log"

# Run the daemon
./target/release/starrocks-cost-prediction-service
```

### Running Tests

```bash
# Run unit tests, integration tests, and benchmarks
cargo test --all-targets --all-features

# Verify formatting
cargo fmt --all -- --check

# Run Clippy linter
cargo clippy --all-targets --all-features -- -D warnings
```

### Docker & Containerized Deployment

A lightweight distroless or Alpine container can run the single static binary:

```dockerfile
FROM rust:1.85-bookworm AS builder
WORKDIR /app
COPY . .
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /app/target/release/starrocks-cost-prediction-service /app/starrocks-cost-prediction-service
EXPOSE 8080
VOLUME ["/app/data"]
ENTRYPOINT ["/app/starrocks-cost-prediction-service"]
```

Run container:
```bash
docker run -d \
  --name starrocks-cost-predictor \
  -p 8080:8080 \
  -v $(pwd)/data:/app/data \
  -e SR_PREDICTOR_BIND_ADDR="0.0.0.0:8080" \
  starrocks-cost-predictor:latest
```
