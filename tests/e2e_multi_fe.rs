use bytes::Bytes;
use http::{Method, Request, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use starrocks_cost_prediction_service::{
    api::AppState,
    config::{AppConfig, ServiceMode},
    model::ensemble::{ModelStatusReport, RetrainReport},
    runtime::serve_with_listeners,
};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

async fn http_call(
    method: Method,
    url: &str,
    auth: Option<&str>,
    body: Option<&str>,
) -> (StatusCode, String) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let mut builder = Request::builder().method(method).uri(url);
    if let Some(tok) = auth {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let payload = body.map(|s| Bytes::from(s.to_owned())).unwrap_or_default();
    let req = builder.body(Full::new(payload)).unwrap();
    let resp = client.request(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

#[tokio::test]
async fn test_multi_fe_central_and_two_sidecars_converge_without_drift() {
    let dir = tempfile::tempdir().unwrap();
    let token = "mesh-backup-token";

    // 1. Start Central (dual listener + Bearer auth)
    let central_primary = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let central_primary_addr = central_primary.local_addr().unwrap();
    let central_admin = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let central_admin_addr = central_admin.local_addr().unwrap();

    let central_cfg = AppConfig {
        mode: ServiceMode::Central,
        bind_addr: central_primary_addr.to_string(),
        admin_bind_addr: Some(central_admin_addr.to_string()),
        auth_token: Some(token.to_string()),
        db_path: dir.path().join("central.db"),
        retrain_interval_secs: 60,
        snapshot_publish_interval_secs: 1,
        ..Default::default()
    };
    let central_state = Arc::new(AppState::new(central_cfg).unwrap());
    let (central_tx, central_rx) = tokio::sync::oneshot::channel::<()>();
    let central_handle = tokio::spawn(async move {
        serve_with_listeners(central_primary, Some(central_admin), central_state, async {
            let _ = central_rx.await;
        })
        .await
        .unwrap();
    });

    // 2. Start Sidecar-0 and Sidecar-1 pointing at Central
    let fe0_log = dir.path().join("fe0.features.log");
    let fe1_log = dir.path().join("fe1.features.log");
    let s0_cache = dir.path().join("s0.snapshot.msgpack");
    let s1_cache = dir.path().join("s1.snapshot.msgpack");

    let s0_primary = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s0_primary_addr = s0_primary.local_addr().unwrap();
    let s0_admin = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s0_admin_addr = s0_admin.local_addr().unwrap();

    let s1_primary = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s1_primary_addr = s1_primary.local_addr().unwrap();
    let s1_admin = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s1_admin_addr = s1_admin.local_addr().unwrap();

    let s0_cfg = AppConfig {
        mode: ServiceMode::Sidecar,
        bind_addr: s0_primary_addr.to_string(),
        admin_bind_addr: Some(s0_admin_addr.to_string()),
        auth_token: Some(token.to_string()),
        central_url: Some(format!("http://{central_primary_addr}")),
        features_log_path: Some(fe0_log.clone()),
        checkpoint_path: Some(dir.path().join("s0.ckpt.json")),
        snapshot_cache_path: Some(s0_cache.clone()),
        snapshot_poll_interval_secs: 1,
        forward_interval_ms: 100,
        ..Default::default()
    };
    let s1_cfg = AppConfig {
        mode: ServiceMode::Sidecar,
        bind_addr: s1_primary_addr.to_string(),
        admin_bind_addr: Some(s1_admin_addr.to_string()),
        auth_token: Some(token.to_string()),
        central_url: Some(format!("http://{central_primary_addr}")),
        features_log_path: Some(fe1_log.clone()),
        checkpoint_path: Some(dir.path().join("s1.ckpt.json")),
        snapshot_cache_path: Some(s1_cache.clone()),
        snapshot_poll_interval_secs: 1,
        forward_interval_ms: 100,
        ..Default::default()
    };

    let s0_state = Arc::new(AppState::new(s0_cfg).unwrap());
    let s1_state = Arc::new(AppState::new(s1_cfg).unwrap());

    let (s0_tx, s0_rx) = tokio::sync::oneshot::channel::<()>();
    let s0_handle = tokio::spawn(async move {
        serve_with_listeners(s0_primary, Some(s0_admin), s0_state, async {
            let _ = s0_rx.await;
        })
        .await
        .unwrap();
    });
    let (s1_tx, s1_rx) = tokio::sync::oneshot::channel::<()>();
    let s1_handle = tokio::spawn(async move {
        serve_with_listeners(s1_primary, Some(s1_admin), s1_state, async {
            let _ = s1_rx.await;
        })
        .await
        .unwrap();
    });

    // 3. Write 20 lines to FE-0's log and 20 lines to FE-1's log
    let mut fe0_lines = String::new();
    let mut fe1_lines = String::new();
    for i in 0..20 {
        let rows_log = 10 + (i % 5);
        let mem0 = 60_000_000 + (rows_log as u64) * 5_000_000;
        let mem1 = 62_000_000 + (rows_log as u64) * 5_000_000;
        fe0_lines.push_str(&format!(
            "digest=fe0_{i}|cpuCostNs=50000000|memCostBytes={mem0}|scanBytes=4096000|scanRows=2000|returnRows=50|spilledBytes=0|time=15|state=EOF|catalog=default_catalog|database=db1|tables=[0,0,901]|env=[3,16,24]|var=[8]|operators=[39,1,{rows_log},100,16,14,0,12,2,1,1]\n"
        ));
        fe1_lines.push_str(&format!(
            "digest=fe1_{i}|cpuCostNs=50000000|memCostBytes={mem1}|scanBytes=4096000|scanRows=2000|returnRows=50|spilledBytes=0|time=15|state=EOF|catalog=default_catalog|database=db1|tables=[0,0,901]|env=[3,16,24]|var=[8]|operators=[39,1,{rows_log},100,16,14,0,12,2,1,1]\n"
        ));
    }
    std::fs::write(&fe0_log, &fe0_lines).unwrap();
    std::fs::write(&fe1_log, &fe1_lines).unwrap();

    // 4. Wait for Central to ingest all 40 samples from both FEs
    let mut ingested = 0;
    for _ in 0..50 {
        let (st, body) = http_call(
            Method::GET,
            &format!("http://{central_admin_addr}/v1/models/status"),
            None,
            None,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let status: ModelStatusReport = serde_json::from_str(&body).unwrap();
        ingested = status.ingested_samples;
        if ingested >= 40 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(
        ingested, 40,
        "Central should ingest all 40 samples from FE-0 and FE-1"
    );

    // 5. Trigger retrain on Central admin port (with Bearer token)
    let (st, body) = http_call(
        Method::POST,
        &format!("http://{central_admin_addr}/v1/admin/retrain"),
        Some(token),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let report: RetrainReport = serde_json::from_str(&body).unwrap();
    assert!(report.promoted);
    assert_eq!(report.model_version, 1);

    // 6. Wait for both Sidecars to sync model_version == 1
    for admin_addr in [s0_admin_addr, s1_admin_addr] {
        let mut synced_ver = 0;
        for _ in 0..40 {
            let (st, body) = http_call(
                Method::GET,
                &format!("http://{admin_addr}/v1/models/status"),
                None,
                None,
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            let status: ModelStatusReport = serde_json::from_str(&body).unwrap();
            synced_ver = status.model_version;
            if synced_ver >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(
            synced_ver, 1,
            "sidecar at {admin_addr} should sync model_version 1"
        );
    }

    // 7. Identical CSV predictions on both Sidecars (zero multi-FE drift)
    let csv = "tables_0,tables_1,tables_2,env_0,env_1,env_2,var_0,operators_0,operators_1,operators_2,operators_3,operators_4,operators_5,operators_6,operators_7,operators_8,operators_9,operators_10\n0,0,901,3,16,24,8,39,1,12,100,16,14,0,12,2,1,1";
    let (st0, pred0) = http_call(
        Method::POST,
        &format!("http://{s0_primary_addr}/predict_csv"),
        None,
        Some(csv),
    )
    .await;
    let (st1, pred1) = http_call(
        Method::POST,
        &format!("http://{s1_primary_addr}/predict_csv"),
        None,
        Some(csv),
    )
    .await;
    assert_eq!(st0, StatusCode::OK);
    assert_eq!(st1, StatusCode::OK);
    assert_eq!(
        pred0, pred1,
        "both FE sidecars must produce identical predictions"
    );

    // 8. Shut down Central -> Sidecars degrade gracefully and keep serving identical predictions
    let _ = central_tx.send(());
    central_handle.await.unwrap();

    for (p_addr, a_addr) in [
        (s0_primary_addr, s0_admin_addr),
        (s1_primary_addr, s1_admin_addr),
    ] {
        let (hc_p, _) = http_call(
            Method::GET,
            &format!("http://{p_addr}/health_check"),
            None,
            None,
        )
        .await;
        let (hc_a, _) = http_call(
            Method::GET,
            &format!("http://{a_addr}/health_check"),
            None,
            None,
        )
        .await;
        assert_eq!(hc_p, StatusCode::OK);
        assert_eq!(hc_a, StatusCode::OK);

        let (st, pred_after) = http_call(
            Method::POST,
            &format!("http://{p_addr}/predict_csv"),
            None,
            Some(csv),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(pred_after, pred0);
    }

    // 9. Fresh Sidecar-2 starts from Sidecar-0's cached snapshot while Central is STILL down
    let s2_primary = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s2_primary_addr = s2_primary.local_addr().unwrap();
    let s2_cfg = AppConfig {
        mode: ServiceMode::Sidecar,
        bind_addr: s2_primary_addr.to_string(),
        central_url: Some(format!("http://{central_primary_addr}")),
        snapshot_cache_path: Some(s0_cache),
        snapshot_poll_interval_secs: 60,
        ..Default::default()
    };
    let s2_state = Arc::new(AppState::new(s2_cfg).unwrap());
    let (s2_tx, s2_rx) = tokio::sync::oneshot::channel::<()>();
    let s2_handle = tokio::spawn(async move {
        serve_with_listeners(s2_primary, None, s2_state, async {
            let _ = s2_rx.await;
        })
        .await
        .unwrap();
    });

    let (st2, pred2) = http_call(
        Method::POST,
        &format!("http://{s2_primary_addr}/predict_csv"),
        None,
        Some(csv),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(
        pred2, pred0,
        "warm-cache sidecar should match trained prediction even with Central down"
    );

    let _ = s0_tx.send(());
    let _ = s1_tx.send(());
    let _ = s2_tx.send(());
    s0_handle.await.unwrap();
    s1_handle.await.unwrap();
    s2_handle.await.unwrap();
}
