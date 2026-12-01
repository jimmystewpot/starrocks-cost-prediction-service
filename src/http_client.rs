use bytes::Bytes;
use http::{HeaderValue, Method, Request, StatusCode, Uri, header};
use http_body_util::{BodyExt, Full, Limited};
use hyper_util::client::legacy::{Client, connect::HttpConnector};
use hyper_util::rt::TokioExecutor;
use std::time::Duration;

pub const MAX_SNAPSHOT_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
const MAX_INGEST_RESPONSE_BYTES: usize = 64 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum HttpClientError {
    #[error("invalid URL: {0}")]
    InvalidUrl(String),
    #[error("request error: {0}")]
    Request(String),
    #[error("request timed out")]
    Timeout,
    #[error("response body too large (exceeded {0} bytes)")]
    ResponseTooLarge(usize),
    #[error("unexpected HTTP status {0}")]
    UnexpectedStatus(u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForwardResponse {
    Accepted,
    RateLimited { retry_after_secs: Option<u64> },
    ServerError(u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotFetchResponse {
    NotModified,
    Updated {
        bytes: Vec<u8>,
        etag: Option<String>,
    },
}

#[derive(Clone)]
pub struct CentralHttpClient {
    client: Client<HttpConnector, Full<Bytes>>,
    base_url: String,
    auth_header: Option<HeaderValue>,
    timeout: Duration,
}

impl CentralHttpClient {
    pub fn new(
        base_url: String,
        auth_token: Option<String>,
        timeout: Duration,
    ) -> Result<Self, HttpClientError> {
        let trimmed = base_url.trim().trim_end_matches('/').to_string();
        if !trimmed.starts_with("http://") {
            return Err(HttpClientError::InvalidUrl(format!(
                "{trimmed} (only http:// is supported; use service-mesh mTLS for encryption)"
            )));
        }
        // Validate base URL parses as a valid URI.
        let _uri: Uri = format!("{trimmed}/health_check")
            .parse()
            .map_err(|err| HttpClientError::InvalidUrl(format!("{trimmed}: {err}")))?;

        let auth_header =
            match auth_token
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(tok) => Some(HeaderValue::from_str(&format!("Bearer {tok}")).map_err(
                    |err| HttpClientError::InvalidUrl(format!("invalid auth token: {err}")),
                )?),
                None => None,
            };

        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        connector.set_connect_timeout(Some(timeout.max(Duration::from_secs(1))));

        let client = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(60))
            .build(connector);

        Ok(Self {
            client,
            base_url: trimmed,
            auth_header,
            timeout: timeout.max(Duration::from_secs(1)),
        })
    }

    pub async fn post_features(&self, payload: String) -> Result<ForwardResponse, HttpClientError> {
        let uri: Uri = format!("{}/v1/ingest/features", self.base_url)
            .parse()
            .map_err(|err| HttpClientError::InvalidUrl(format!("{err}")))?;

        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8");
        if let Some(ref auth) = self.auth_header {
            builder = builder.header(header::AUTHORIZATION, auth.clone());
        }
        let req = builder
            .body(Full::new(Bytes::from(payload)))
            .map_err(|err| HttpClientError::Request(err.to_string()))?;

        let resp = tokio::time::timeout(self.timeout, self.client.request(req))
            .await
            .map_err(|_| HttpClientError::Timeout)?
            .map_err(|err| HttpClientError::Request(err.to_string()))?;

        let status = resp.status();
        let retry_after_secs = resp
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok());

        // Drain small response body so the keep-alive connection can be reused cleanly.
        let _ = tokio::time::timeout(
            self.timeout,
            Limited::new(resp.into_body(), MAX_INGEST_RESPONSE_BYTES).collect(),
        )
        .await;

        if status.is_success() {
            Ok(ForwardResponse::Accepted)
        } else if status == StatusCode::TOO_MANY_REQUESTS {
            Ok(ForwardResponse::RateLimited { retry_after_secs })
        } else if status.is_server_error() {
            Ok(ForwardResponse::ServerError(status.as_u16()))
        } else {
            Err(HttpClientError::UnexpectedStatus(status.as_u16()))
        }
    }

    pub async fn get_snapshot(
        &self,
        if_none_match: Option<&str>,
    ) -> Result<SnapshotFetchResponse, HttpClientError> {
        let uri: Uri = format!("{}/v1/models/snapshot", self.base_url)
            .parse()
            .map_err(|err| HttpClientError::InvalidUrl(format!("{err}")))?;

        let mut builder = Request::builder().method(Method::GET).uri(uri);
        if let Some(ref auth) = self.auth_header {
            builder = builder.header(header::AUTHORIZATION, auth.clone());
        }
        if let Some(etag) = if_none_match.filter(|s| !s.is_empty()) {
            builder = builder.header(header::IF_NONE_MATCH, etag);
        }
        let req = builder
            .body(Full::new(Bytes::new()))
            .map_err(|err| HttpClientError::Request(err.to_string()))?;

        let resp = tokio::time::timeout(self.timeout, self.client.request(req))
            .await
            .map_err(|_| HttpClientError::Timeout)?
            .map_err(|err| HttpClientError::Request(err.to_string()))?;

        let status = resp.status();
        if status == StatusCode::NOT_MODIFIED {
            return Ok(SnapshotFetchResponse::NotModified);
        }
        if !status.is_success() {
            return Err(HttpClientError::UnexpectedStatus(status.as_u16()));
        }

        let etag = resp
            .headers()
            .get(header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        let collected = tokio::time::timeout(
            self.timeout,
            Limited::new(resp.into_body(), MAX_SNAPSHOT_RESPONSE_BYTES).collect(),
        )
        .await
        .map_err(|_| HttpClientError::Timeout)?
        .map_err(|_| HttpClientError::ResponseTooLarge(MAX_SNAPSHOT_RESPONSE_BYTES))?;

        Ok(SnapshotFetchResponse::Updated {
            bytes: collected.to_bytes().to_vec(),
            etag,
        })
    }
}
