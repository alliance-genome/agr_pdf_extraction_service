use std::time::Duration;

use async_trait::async_trait;
use pdfx_core::dto::{WorkerExtractRequest, WorkerExtractResponse, WorkerHealthResponse};

#[async_trait]
pub trait WorkerClient: Send + Sync {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse>;
    async fn extract(&self, req: &WorkerExtractRequest) -> anyhow::Result<WorkerExtractResponse>;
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

    async fn extract(&self, req: &WorkerExtractRequest) -> anyhow::Result<WorkerExtractResponse> {
        let resp = self
            .extract_http
            .post(format!("{}/internal/extract", self.base_url))
            .json(req)
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("worker returned HTTP {status}: {body}");
        }
        Ok(resp.json::<WorkerExtractResponse>().await?)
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
