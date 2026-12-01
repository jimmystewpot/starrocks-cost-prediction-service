use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServiceMode {
    #[default]
    Standalone,
    Sidecar,
    Central,
}

impl ServiceMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standalone => "standalone",
            Self::Sidecar => "sidecar",
            Self::Central => "central",
        }
    }
}

impl FromStr for ServiceMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standalone" => Ok(Self::Standalone),
            "sidecar" => Ok(Self::Sidecar),
            "central" => Ok(Self::Central),
            other => Err(format!(
                "invalid service mode '{other}' (expected standalone, sidecar, or central)"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AppConfig {
    pub mode: ServiceMode,
    pub bind_addr: String,
    pub admin_bind_addr: Option<String>,
    pub auth_token: Option<String>,
    pub central_url: Option<String>,
    pub db_path: PathBuf,
    pub features_log_path: Option<PathBuf>,
    pub checkpoint_path: Option<PathBuf>,
    pub snapshot_cache_path: Option<PathBuf>,
    pub snapshot_poll_interval_secs: u64,
    pub snapshot_publish_interval_secs: u64,
    pub forward_interval_ms: u64,
    pub forward_batch_max_lines: usize,
    pub forward_batch_max_bytes: usize,
    pub http_client_timeout_secs: u64,
    pub min_predicted_mem_bytes: u64,
    pub fallback_mem_bytes: u64,
    pub max_cluster_mem_multiplier: f64,
    pub max_sketch_entries: usize,
    pub min_new_samples_for_retrain: usize,
    pub retrain_interval_secs: u64,
    pub drift_q_error_threshold: f64,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            mode: ServiceMode::Standalone,
            bind_addr: "0.0.0.0:8080".to_string(),
            admin_bind_addr: None,
            auth_token: None,
            central_url: None,
            db_path: PathBuf::from("data/cost_predictor.db"),
            features_log_path: None,
            checkpoint_path: None,
            snapshot_cache_path: None,
            snapshot_poll_interval_secs: 15,
            snapshot_publish_interval_secs: 30,
            forward_interval_ms: 2_000,
            forward_batch_max_lines: 500,
            forward_batch_max_bytes: 1_048_576,
            http_client_timeout_secs: 10,
            min_predicted_mem_bytes: 1_048_576,
            fallback_mem_bytes: 67_108_864,
            max_cluster_mem_multiplier: 2.0,
            max_sketch_entries: 100_000,
            min_new_samples_for_retrain: 200,
            retrain_interval_secs: 300,
            drift_q_error_threshold: 1.2,
        }
    }
}

fn read_env_var<F>(keys: &[&str], lookup: &F) -> Option<(String, String)>
where
    F: Fn(&str) -> Option<String>,
{
    for &key in keys {
        if let Some(val) = lookup(key) {
            return Some((key.to_string(), val));
        }
    }
    None
}

fn parse_env_var<T: FromStr, F>(keys: &[&str], target: &mut T, lookup: &F)
where
    F: Fn(&str) -> Option<String>,
{
    if let Some((key, raw)) = read_env_var(keys, lookup) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        match trimmed.parse::<T>() {
            Ok(parsed) => *target = parsed,
            Err(_) => {
                tracing::warn!(
                    env_var = %key,
                    raw_value = %raw,
                    "ignoring malformed environment variable value; using default"
                );
            }
        }
    }
}

impl AppConfig {
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut cfg = Self::default();

        parse_env_var(
            &["STARROCKS_COST_PREDICTOR_MODE", "SR_PREDICTOR_MODE"],
            &mut cfg.mode,
            &lookup,
        );

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_BIND_ADDR",
                "SR_PREDICTOR_BIND_ADDR",
            ],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.bind_addr = v.trim().to_string();
        }

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_ADMIN_BIND_ADDR",
                "SR_PREDICTOR_ADMIN_BIND_ADDR",
            ],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.admin_bind_addr = Some(v.trim().to_string());
        }

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_AUTH_TOKEN",
                "SR_PREDICTOR_AUTH_TOKEN",
            ],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.auth_token = Some(v.trim().to_string());
        }

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_CENTRAL_URL",
                "SR_PREDICTOR_CENTRAL_URL",
            ],
            &lookup,
        ) {
            let trimmed = v.trim().trim_end_matches('/');
            if !trimmed.is_empty() {
                cfg.central_url = Some(trimmed.to_string());
            }
        }

        if let Some((_, v)) = read_env_var(
            &["STARROCKS_COST_PREDICTOR_DB_PATH", "SR_PREDICTOR_DB_PATH"],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.db_path = PathBuf::from(v.trim());
        }

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_FEATURES_LOG_PATH",
                "SR_PREDICTOR_FEATURES_LOG_PATH",
            ],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.features_log_path = Some(PathBuf::from(v.trim()));
        }

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_CHECKPOINT_PATH",
                "SR_PREDICTOR_CHECKPOINT_PATH",
            ],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.checkpoint_path = Some(PathBuf::from(v.trim()));
        }

        if let Some((_, v)) = read_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_SNAPSHOT_CACHE_PATH",
                "SR_PREDICTOR_SNAPSHOT_CACHE_PATH",
            ],
            &lookup,
        ) && !v.trim().is_empty()
        {
            cfg.snapshot_cache_path = Some(PathBuf::from(v.trim()));
        }

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_SNAPSHOT_POLL_INTERVAL_SECS",
                "SR_PREDICTOR_SNAPSHOT_POLL_INTERVAL_SECS",
            ],
            &mut cfg.snapshot_poll_interval_secs,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_SNAPSHOT_PUBLISH_INTERVAL_SECS",
                "SR_PREDICTOR_SNAPSHOT_PUBLISH_INTERVAL_SECS",
            ],
            &mut cfg.snapshot_publish_interval_secs,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_FORWARD_INTERVAL_MS",
                "SR_PREDICTOR_FORWARD_INTERVAL_MS",
            ],
            &mut cfg.forward_interval_ms,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_FORWARD_BATCH_MAX_LINES",
                "SR_PREDICTOR_FORWARD_BATCH_MAX_LINES",
            ],
            &mut cfg.forward_batch_max_lines,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_FORWARD_BATCH_MAX_BYTES",
                "SR_PREDICTOR_FORWARD_BATCH_MAX_BYTES",
            ],
            &mut cfg.forward_batch_max_bytes,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_HTTP_CLIENT_TIMEOUT_SECS",
                "SR_PREDICTOR_HTTP_CLIENT_TIMEOUT_SECS",
            ],
            &mut cfg.http_client_timeout_secs,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_MIN_MEM_BYTES",
                "STARROCKS_COST_PREDICTOR_MIN_PREDICTED_MEM_BYTES",
                "SR_PREDICTOR_MIN_PREDICTED_MEM_BYTES",
                "SR_PREDICTOR_MIN_MEM_BYTES",
            ],
            &mut cfg.min_predicted_mem_bytes,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_FALLBACK_MEM_BYTES",
                "SR_PREDICTOR_FALLBACK_MEM_BYTES",
            ],
            &mut cfg.fallback_mem_bytes,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_MAX_CLUSTER_MEM_MULTIPLIER",
                "STARROCKS_COST_PREDICTOR_MAX_MEM_MULTIPLIER",
                "SR_PREDICTOR_MAX_MEM_SAFETY_MULTIPLIER",
                "SR_PREDICTOR_MAX_CLUSTER_MEM_MULTIPLIER",
            ],
            &mut cfg.max_cluster_mem_multiplier,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_MAX_SKETCH_ENTRIES",
                "SR_PREDICTOR_MAX_SKETCH_ENTRIES",
            ],
            &mut cfg.max_sketch_entries,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_MIN_NEW_SAMPLES_FOR_RETRAIN",
                "STARROCKS_COST_PREDICTOR_MIN_SAMPLES_FOR_RETRAIN",
                "SR_PREDICTOR_MIN_NEW_SAMPLES_FOR_RETRAIN",
                "SR_PREDICTOR_MIN_SAMPLES_FOR_RETRAIN",
            ],
            &mut cfg.min_new_samples_for_retrain,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_RETRAIN_INTERVAL_SECS",
                "SR_PREDICTOR_RETRAIN_INTERVAL_SECS",
            ],
            &mut cfg.retrain_interval_secs,
            &lookup,
        );

        parse_env_var(
            &[
                "STARROCKS_COST_PREDICTOR_DRIFT_Q_ERROR_THRESHOLD",
                "SR_PREDICTOR_DRIFT_Q_ERROR_THRESHOLD",
            ],
            &mut cfg.drift_q_error_threshold,
            &lookup,
        );

        cfg
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.mode == ServiceMode::Sidecar {
            let url = self
                .central_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "sidecar mode requires SR_PREDICTOR_CENTRAL_URL to be configured".to_string()
                })?;
            if !url.starts_with("http://") {
                return Err(format!(
                    "invalid SR_PREDICTOR_CENTRAL_URL '{url}': must start with http:// (use service-mesh mTLS for transport encryption)"
                ));
            }
        }
        if let Some(ref admin_addr) = self.admin_bind_addr
            && admin_addr.trim() == self.bind_addr.trim()
        {
            return Err(format!(
                "SR_PREDICTOR_ADMIN_BIND_ADDR ('{admin_addr}') must differ from SR_PREDICTOR_BIND_ADDR"
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_app_config_from_env_and_empty_lookup_match_defaults() {
        let empty_cfg = AppConfig::from_lookup(|_| None);
        assert_eq!(empty_cfg, AppConfig::default());

        let env_cfg = AppConfig::from_env();
        assert!(!env_cfg.bind_addr.is_empty());
        assert!(env_cfg.min_predicted_mem_bytes > 0);
    }

    #[test]
    fn test_app_config_from_lookup_parses_primary_and_alias_keys() {
        let primary: HashMap<&str, &str> = HashMap::from([
            ("STARROCKS_COST_PREDICTOR_BIND_ADDR", " 127.0.0.1:9090 "),
            ("STARROCKS_COST_PREDICTOR_DB_PATH", "/tmp/primary.db"),
            (
                "STARROCKS_COST_PREDICTOR_FEATURES_LOG_PATH",
                "/var/log/fe.features.log",
            ),
            ("STARROCKS_COST_PREDICTOR_MIN_MEM_BYTES", "2097152"),
            ("STARROCKS_COST_PREDICTOR_FALLBACK_MEM_BYTES", "134217728"),
            ("STARROCKS_COST_PREDICTOR_MAX_CLUSTER_MEM_MULTIPLIER", "3.5"),
            ("STARROCKS_COST_PREDICTOR_MAX_SKETCH_ENTRIES", "50000"),
            (
                "STARROCKS_COST_PREDICTOR_MIN_NEW_SAMPLES_FOR_RETRAIN",
                "100",
            ),
            ("STARROCKS_COST_PREDICTOR_RETRAIN_INTERVAL_SECS", "60"),
            ("STARROCKS_COST_PREDICTOR_DRIFT_Q_ERROR_THRESHOLD", "1.5"),
        ]);

        let cfg_primary = AppConfig::from_lookup(|k| primary.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg_primary.bind_addr, "127.0.0.1:9090");
        assert_eq!(cfg_primary.db_path, PathBuf::from("/tmp/primary.db"));
        assert_eq!(
            cfg_primary.features_log_path,
            Some(PathBuf::from("/var/log/fe.features.log"))
        );
        assert_eq!(cfg_primary.min_predicted_mem_bytes, 2_097_152);
        assert_eq!(cfg_primary.fallback_mem_bytes, 134_217_728);
        assert!((cfg_primary.max_cluster_mem_multiplier - 3.5).abs() < 1e-9);
        assert_eq!(cfg_primary.max_sketch_entries, 50_000);
        assert_eq!(cfg_primary.min_new_samples_for_retrain, 100);
        assert_eq!(cfg_primary.retrain_interval_secs, 60);
        assert!((cfg_primary.drift_q_error_threshold - 1.5).abs() < 1e-9);

        let aliases: HashMap<&str, &str> = HashMap::from([
            ("SR_PREDICTOR_BIND_ADDR", "127.0.0.1:9091"),
            ("SR_PREDICTOR_DB_PATH", "/tmp/alias.db"),
            (
                "SR_PREDICTOR_FEATURES_LOG_PATH",
                "/var/log/alias.features.log",
            ),
            ("SR_PREDICTOR_MIN_MEM_BYTES", "4194304"),
            ("SR_PREDICTOR_FALLBACK_MEM_BYTES", "268435456"),
            ("SR_PREDICTOR_MAX_MEM_SAFETY_MULTIPLIER", "1.75"),
            ("SR_PREDICTOR_MAX_SKETCH_ENTRIES", "25000"),
            ("SR_PREDICTOR_MIN_SAMPLES_FOR_RETRAIN", "50"),
            ("SR_PREDICTOR_RETRAIN_INTERVAL_SECS", "120"),
            ("SR_PREDICTOR_DRIFT_Q_ERROR_THRESHOLD", "1.35"),
        ]);

        let cfg_alias = AppConfig::from_lookup(|k| aliases.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg_alias.bind_addr, "127.0.0.1:9091");
        assert_eq!(cfg_alias.db_path, PathBuf::from("/tmp/alias.db"));
        assert_eq!(
            cfg_alias.features_log_path,
            Some(PathBuf::from("/var/log/alias.features.log"))
        );
        assert_eq!(cfg_alias.min_predicted_mem_bytes, 4_194_304);
        assert_eq!(cfg_alias.fallback_mem_bytes, 268_435_456);
        assert!((cfg_alias.max_cluster_mem_multiplier - 1.75).abs() < 1e-9);
        assert_eq!(cfg_alias.max_sketch_entries, 25_000);
        assert_eq!(cfg_alias.min_new_samples_for_retrain, 50);
        assert_eq!(cfg_alias.retrain_interval_secs, 120);
        assert!((cfg_alias.drift_q_error_threshold - 1.35).abs() < 1e-9);
    }

    #[test]
    fn test_app_config_from_lookup_ignores_whitespace_and_malformed_numbers() {
        let malformed: HashMap<&str, &str> = HashMap::from([
            ("STARROCKS_COST_PREDICTOR_BIND_ADDR", "   "),
            ("STARROCKS_COST_PREDICTOR_DB_PATH", "   "),
            ("STARROCKS_COST_PREDICTOR_FEATURES_LOG_PATH", "   "),
            ("STARROCKS_COST_PREDICTOR_MIN_MEM_BYTES", "   "),
            (
                "STARROCKS_COST_PREDICTOR_FALLBACK_MEM_BYTES",
                "not_a_number",
            ),
            (
                "STARROCKS_COST_PREDICTOR_MAX_CLUSTER_MEM_MULTIPLIER",
                "not_a_number",
            ),
            (
                "STARROCKS_COST_PREDICTOR_MAX_SKETCH_ENTRIES",
                "not_a_number",
            ),
            (
                "STARROCKS_COST_PREDICTOR_MIN_NEW_SAMPLES_FOR_RETRAIN",
                "not_a_number",
            ),
            (
                "STARROCKS_COST_PREDICTOR_RETRAIN_INTERVAL_SECS",
                "not_a_number",
            ),
            (
                "STARROCKS_COST_PREDICTOR_DRIFT_Q_ERROR_THRESHOLD",
                "not_a_number",
            ),
        ]);

        let cfg = AppConfig::from_lookup(|k| malformed.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg, AppConfig::default());
    }

    #[test]
    fn test_service_mode_parsing_and_defaults() {
        assert_eq!(ServiceMode::default(), ServiceMode::Standalone);
        assert_eq!(ServiceMode::Standalone.as_str(), "standalone");
        assert_eq!(ServiceMode::Sidecar.as_str(), "sidecar");
        assert_eq!(ServiceMode::Central.as_str(), "central");
        assert_eq!(
            "sidecar".parse::<ServiceMode>().unwrap(),
            ServiceMode::Sidecar
        );
        assert_eq!(
            "SIDECAR".parse::<ServiceMode>().unwrap(),
            ServiceMode::Sidecar
        );
        assert_eq!(
            "Central".parse::<ServiceMode>().unwrap(),
            ServiceMode::Central
        );
        assert_eq!(
            "standalone".parse::<ServiceMode>().unwrap(),
            ServiceMode::Standalone
        );
        assert!("unknown".parse::<ServiceMode>().is_err());

        let invalid_mode: HashMap<&str, &str> = HashMap::from([("SR_PREDICTOR_MODE", "bogus")]);
        let cfg = AppConfig::from_lookup(|k| invalid_mode.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg.mode, ServiceMode::Standalone);
    }

    #[test]
    fn test_app_config_multi_fe_env_vars_and_aliases() {
        let primary: HashMap<&str, &str> = HashMap::from([
            ("STARROCKS_COST_PREDICTOR_MODE", "sidecar"),
            ("STARROCKS_COST_PREDICTOR_ADMIN_BIND_ADDR", "0.0.0.0:9090"),
            ("STARROCKS_COST_PREDICTOR_AUTH_TOKEN", "s3cr3t"),
            (
                "STARROCKS_COST_PREDICTOR_CENTRAL_URL",
                "http://central:8080/",
            ),
            (
                "STARROCKS_COST_PREDICTOR_CHECKPOINT_PATH",
                "/var/lib/cp/ckpt.json",
            ),
            (
                "STARROCKS_COST_PREDICTOR_SNAPSHOT_CACHE_PATH",
                "/var/lib/cp/snap.msgpack",
            ),
            ("STARROCKS_COST_PREDICTOR_SNAPSHOT_POLL_INTERVAL_SECS", "20"),
            (
                "STARROCKS_COST_PREDICTOR_SNAPSHOT_PUBLISH_INTERVAL_SECS",
                "45",
            ),
            ("STARROCKS_COST_PREDICTOR_FORWARD_INTERVAL_MS", "1500"),
            ("STARROCKS_COST_PREDICTOR_FORWARD_BATCH_MAX_LINES", "250"),
            ("STARROCKS_COST_PREDICTOR_FORWARD_BATCH_MAX_BYTES", "524288"),
            ("STARROCKS_COST_PREDICTOR_HTTP_CLIENT_TIMEOUT_SECS", "15"),
        ]);
        let cfg_p = AppConfig::from_lookup(|k| primary.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg_p.mode, ServiceMode::Sidecar);
        assert_eq!(cfg_p.admin_bind_addr.as_deref(), Some("0.0.0.0:9090"));
        assert_eq!(cfg_p.auth_token.as_deref(), Some("s3cr3t"));
        assert_eq!(cfg_p.central_url.as_deref(), Some("http://central:8080"));
        assert_eq!(
            cfg_p.checkpoint_path,
            Some(PathBuf::from("/var/lib/cp/ckpt.json"))
        );
        assert_eq!(
            cfg_p.snapshot_cache_path,
            Some(PathBuf::from("/var/lib/cp/snap.msgpack"))
        );
        assert_eq!(cfg_p.snapshot_poll_interval_secs, 20);
        assert_eq!(cfg_p.snapshot_publish_interval_secs, 45);
        assert_eq!(cfg_p.forward_interval_ms, 1500);
        assert_eq!(cfg_p.forward_batch_max_lines, 250);
        assert_eq!(cfg_p.forward_batch_max_bytes, 524_288);
        assert_eq!(cfg_p.http_client_timeout_secs, 15);

        let aliases: HashMap<&str, &str> = HashMap::from([
            ("SR_PREDICTOR_MODE", "central"),
            ("SR_PREDICTOR_ADMIN_BIND_ADDR", "127.0.0.1:9091"),
            ("SR_PREDICTOR_AUTH_TOKEN", "tok2"),
            ("SR_PREDICTOR_CENTRAL_URL", "http://central-2:8080"),
            ("SR_PREDICTOR_CHECKPOINT_PATH", "/tmp/c2.json"),
            ("SR_PREDICTOR_SNAPSHOT_CACHE_PATH", "/tmp/s2.msgpack"),
            ("SR_PREDICTOR_SNAPSHOT_POLL_INTERVAL_SECS", "5"),
            ("SR_PREDICTOR_SNAPSHOT_PUBLISH_INTERVAL_SECS", "10"),
            ("SR_PREDICTOR_FORWARD_INTERVAL_MS", "500"),
            ("SR_PREDICTOR_FORWARD_BATCH_MAX_LINES", "100"),
            ("SR_PREDICTOR_FORWARD_BATCH_MAX_BYTES", "262144"),
            ("SR_PREDICTOR_HTTP_CLIENT_TIMEOUT_SECS", "7"),
        ]);
        let cfg_a = AppConfig::from_lookup(|k| aliases.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg_a.mode, ServiceMode::Central);
        assert_eq!(cfg_a.admin_bind_addr.as_deref(), Some("127.0.0.1:9091"));
        assert_eq!(cfg_a.auth_token.as_deref(), Some("tok2"));
        assert_eq!(cfg_a.central_url.as_deref(), Some("http://central-2:8080"));
        assert_eq!(cfg_a.checkpoint_path, Some(PathBuf::from("/tmp/c2.json")));
        assert_eq!(
            cfg_a.snapshot_cache_path,
            Some(PathBuf::from("/tmp/s2.msgpack"))
        );
        assert_eq!(cfg_a.snapshot_poll_interval_secs, 5);
        assert_eq!(cfg_a.snapshot_publish_interval_secs, 10);
        assert_eq!(cfg_a.forward_interval_ms, 500);
        assert_eq!(cfg_a.forward_batch_max_lines, 100);
        assert_eq!(cfg_a.forward_batch_max_bytes, 262_144);
        assert_eq!(cfg_a.http_client_timeout_secs, 7);
    }

    #[test]
    fn test_app_config_validate_enforces_sidecar_central_url_and_distinct_admin_addr() {
        let mut cfg = AppConfig {
            mode: ServiceMode::Sidecar,
            central_url: None,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        cfg.central_url = Some("ftp://bad:8080".to_string());
        assert!(cfg.validate().is_err());

        cfg.central_url = Some("https://central:8443".to_string());
        assert!(cfg.validate().is_err());

        cfg.central_url = Some("http://central:8080".to_string());
        assert!(cfg.validate().is_ok());

        cfg.admin_bind_addr = Some(cfg.bind_addr.clone());
        assert!(cfg.validate().is_err());

        cfg.admin_bind_addr = Some("0.0.0.0:9090".to_string());
        assert!(cfg.validate().is_ok());

        let central_cfg = AppConfig {
            mode: ServiceMode::Central,
            central_url: None,
            ..Default::default()
        };
        assert!(central_cfg.validate().is_ok());
    }
}
