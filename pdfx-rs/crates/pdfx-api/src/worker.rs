use std::time::Duration;

use async_trait::async_trait;
use pdfx_core::dto::{WorkerExtractRequest, WorkerExtractResponse, WorkerHealthResponse};

#[derive(Debug, Clone)]
pub enum WorkerError {
    /// Worker explicitly rejected the job BEFORE starting work (HTTP 409 busy or 503 warming up).
    /// Safe to re-queue with an attempt refund without deleting the durable S3 upload.
    BusyOrUnready(String),
    /// Worker crashed, OOM-killed, or disconnected mid-extraction (transport error or HTTP 502/504).
    /// Must charge against `MAX_JOB_ATTEMPTS` so poison PDFs cannot loop infinitely.
    Crashed(String),
    /// Worker cooperatively cancelled the job (HTTP 499).
    Cancelled,
    /// Worker returned a permanent extraction error (e.g., invalid/corrupt PDF or ABC gate failure).
    ExtractionFailed(String),
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkerError::BusyOrUnready(msg) => write!(f, "worker busy or unready: {msg}"),
            WorkerError::Crashed(msg) => write!(f, "worker crashed mid-extraction: {msg}"),
            WorkerError::Cancelled => write!(f, "worker cancelled job"),
            WorkerError::ExtractionFailed(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for WorkerError {}

#[async_trait]
pub trait WorkerClient: Send + Sync {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse>;
    async fn extract(&self, req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError>;
    async fn cancel(&self, process_id: &str) -> anyhow::Result<()>;
    async fn force_restart(&self) -> anyhow::Result<()>;
}

pub struct HttpWorkerClient {
    base_url: String,
    health_http: reqwest::Client,
    extract_http: reqwest::Client,
    restart_command: Option<String>,
}

impl HttpWorkerClient {
    pub fn new(base_url: String, job_timeout_seconds: u64, restart_command: Option<String>) -> Self {
        let health_http = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()
            .expect("worker health http client");
        let extract_http = reqwest::Client::builder()
            .timeout(Duration::from_secs(job_timeout_seconds.saturating_add(30)))
            .build()
            .expect("worker extract http client");

        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            health_http,
            extract_http,
            restart_command,
        }
    }
}

#[async_trait]
impl WorkerClient for HttpWorkerClient {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse> {
        let resp = self
            .health_http
            .get(format!("{}/internal/health", self.base_url))
            .send()
            .await?
            .error_for_status()?;
        Ok(resp.json::<WorkerHealthResponse>().await?)
    }

    async fn extract(&self, req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError> {
        let resp = self
            .extract_http
            .post(format!("{}/internal/extract", self.base_url))
            .json(req)
            .send()
            .await
            .map_err(|e| {
                // Connection refused before dispatch means the worker was not yet listening;
                // mid-request disconnects/resets indicate an in-flight crash or OOM kill.
                if e.is_connect() {
                    WorkerError::BusyOrUnready(format!("worker connect failed: {e}"))
                } else {
                    WorkerError::Crashed(format!("worker transport error mid-extraction: {e}"))
                }
            })?;

        let status = resp.status();
        if status.as_u16() == 499 {
            return Err(WorkerError::Cancelled);
        }
        if matches!(status.as_u16(), 409 | 503) {
            let body = resp.text().await.unwrap_or_default();
            return Err(WorkerError::BusyOrUnready(format!(
                "worker returned HTTP {status}: {body}"
            )));
        }
        if matches!(status.as_u16(), 502 | 504) {
            let body = resp.text().await.unwrap_or_default();
            return Err(WorkerError::Crashed(format!(
                "worker returned HTTP {status}: {body}"
            )));
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(WorkerError::ExtractionFailed(format!(
                "worker returned HTTP {status}: {body}"
            )));
        }
        resp.json::<WorkerExtractResponse>()
            .await
            .map_err(|e| WorkerError::ExtractionFailed(format!("invalid worker response JSON: {e}")))
    }

    async fn cancel(&self, process_id: &str) -> anyhow::Result<()> {
        let _ = self
            .health_http
            .post(format!("{}/internal/cancel/{process_id}", self.base_url))
            .send()
            .await?;
        Ok(())
    }

    async fn force_restart(&self) -> anyhow::Result<()> {
        let Some(cmd) = &self.restart_command else {
            tracing::warn!("No WORKER_RESTART_COMMAND configured; skipping forced worker restart");
            return Ok(());
        };
        tracing::warn!(command = %cmd, "Executing forced pdfx-worker restart");
        let status = tokio::process::Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .status()
            .await?;
        if !status.success() {
            anyhow::bail!("worker restart command exited with {status}");
        }
        Ok(())
    }
}
