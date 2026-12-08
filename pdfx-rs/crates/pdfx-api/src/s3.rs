use std::path::Path;
use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use aws_sdk_s3::Client;
use aws_sdk_s3::presigning::PresigningConfig;
use aws_sdk_s3::primitives::ByteStream;
use aws_sdk_s3::types::{CompletedMultipartUpload, CompletedPart, ServerSideEncryption};
use bytes::{Bytes, BytesMut};
use futures_util::Stream;
use pdfx_core::config::AppConfig;
use pdfx_core::dto::validate_s3_artifact_key;
use tokio::io::AsyncWriteExt;

use crate::error::ApiError;

/// S3 multipart part size: 8 MiB (above AWS 5 MiB minimum, allows 500 MiB in ~63 parts).
pub const MULTIPART_CHUNK_BYTES: usize = 8 * 1024 * 1024;

pub type BoxedByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>;

pub struct DownloadedObject {
    pub stream: BoxedByteStream,
    pub content_length: Option<i64>,
    pub content_type: String,
    pub content_disposition: Option<String>,
}

#[async_trait]
pub trait MultipartSink: Send {
    async fn write_chunk(&mut self, chunk: &[u8]) -> anyhow::Result<()>;
    async fn complete(self: Box<Self>) -> anyhow::Result<()>;
    async fn abort(self: Box<Self>);
}

#[async_trait]
pub trait ArtifactStore: Send + Sync {
    fn configured(&self) -> bool;
    fn artifact_prefix(&self) -> &str;
    fn queue_prefix(&self) -> &str;

    async fn begin_upload_stream(&self, key: &str) -> anyhow::Result<Box<dyn MultipartSink>>;
    async fn download_to_file(&self, key: &str, dest: &Path) -> anyhow::Result<()>;
    async fn put_artifact_file(
        &self,
        key: &str,
        src: &Path,
        content_type: &str,
        tagging: Option<&str>,
    ) -> anyhow::Result<()>;
    async fn get_object_stream(&self, key: &str) -> Result<DownloadedObject, ApiError>;
    async fn presign_get(&self, key: &str, ttl_seconds: u64) -> Result<String, ApiError>;
    async fn delete_queue_object(&self, key: &str) -> anyhow::Result<()>;
}

pub struct S3ArtifactStore {
    client: Client,
    bucket: String,
    artifact_prefix: String,
    queue_prefix: String,
}

impl S3ArtifactStore {
    pub async fn from_config(cfg: &AppConfig) -> Self {
        let aws_cfg = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .region(aws_config::Region::new(cfg.aws_region.clone()))
            .load()
            .await;
        let client = Client::new(&aws_cfg);
        Self {
            client,
            bucket: cfg.artifact_s3_bucket.clone(),
            artifact_prefix: cfg.artifact_s3_prefix.clone(),
            queue_prefix: cfg.queue_s3_prefix.clone(),
        }
    }

    fn ensure_configured(&self) -> Result<(), ApiError> {
        if self.bucket.is_empty() || self.artifact_prefix.is_empty() {
            return Err(ApiError::service_unavailable(
                "Durable artifact storage unconfigured",
            ));
        }
        Ok(())
    }
}

struct S3MultipartSink {
    client: Client,
    bucket: String,
    key: String,
    upload_id: String,
    buffer: BytesMut,
    parts: Vec<CompletedPart>,
    next_part_number: i32,
    finished: bool,
}

impl Drop for S3MultipartSink {
    fn drop(&mut self) {
        if !self.finished {
            let client = self.client.clone();
            let bucket = self.bucket.clone();
            let key = self.key.clone();
            let upload_id = self.upload_id.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let _ = client
                        .abort_multipart_upload()
                        .bucket(bucket)
                        .key(key)
                        .upload_id(upload_id)
                        .send()
                        .await;
                });
            }
        }
    }
}

impl S3MultipartSink {
    async fn flush_part(&mut self, part_bytes: Bytes) -> anyhow::Result<()> {
        let part_number = self.next_part_number;
        self.next_part_number += 1;

        let resp = self
            .client
            .upload_part()
            .bucket(&self.bucket)
            .key(&self.key)
            .upload_id(&self.upload_id)
            .part_number(part_number)
            .body(ByteStream::from(part_bytes))
            .send()
            .await?;

        let etag = resp.e_tag().map(ToOwned::to_owned);
        self.parts.push(
            CompletedPart::builder()
                .part_number(part_number)
                .set_e_tag(etag)
                .build(),
        );
        Ok(())
    }
}

#[async_trait]
impl MultipartSink for S3MultipartSink {
    async fn write_chunk(&mut self, chunk: &[u8]) -> anyhow::Result<()> {
        self.buffer.extend_from_slice(chunk);
        while self.buffer.len() >= MULTIPART_CHUNK_BYTES {
            let part = self.buffer.split_to(MULTIPART_CHUNK_BYTES).freeze();
            self.flush_part(part).await?;
        }
        Ok(())
    }

    async fn complete(mut self: Box<Self>) -> anyhow::Result<()> {
        if !self.buffer.is_empty() || self.parts.is_empty() {
            let tail = self.buffer.split().freeze();
            self.flush_part(tail).await?;
        }
        let completed = CompletedMultipartUpload::builder()
            .set_parts(Some(self.parts.clone()))
            .build();
        self.client
            .complete_multipart_upload()
            .bucket(&self.bucket)
            .key(&self.key)
            .upload_id(&self.upload_id)
            .multipart_upload(completed)
            .send()
            .await?;
        self.finished = true;
        Ok(())
    }

    async fn abort(mut self: Box<Self>) {
        self.finished = true;
        let _ = self
            .client
            .abort_multipart_upload()
            .bucket(&self.bucket)
            .key(&self.key)
            .upload_id(&self.upload_id)
            .send()
            .await;
    }
}

#[async_trait]
impl ArtifactStore for S3ArtifactStore {
    fn configured(&self) -> bool {
        !self.bucket.is_empty() && !self.artifact_prefix.is_empty()
    }

    fn artifact_prefix(&self) -> &str {
        &self.artifact_prefix
    }

    fn queue_prefix(&self) -> &str {
        &self.queue_prefix
    }

    async fn begin_upload_stream(&self, key: &str) -> anyhow::Result<Box<dyn MultipartSink>> {
        if self.bucket.is_empty() {
            anyhow::bail!("ARTIFACT_S3_BUCKET is not configured");
        }
        let created = self
            .client
            .create_multipart_upload()
            .bucket(&self.bucket)
            .key(key)
            .content_type("application/pdf")
            .server_side_encryption(ServerSideEncryption::Aes256)
            .send()
            .await?;

        let upload_id = created
            .upload_id()
            .ok_or_else(|| anyhow::anyhow!("S3 create_multipart_upload returned no upload_id"))?
            .to_string();

        Ok(Box::new(S3MultipartSink {
            client: self.client.clone(),
            bucket: self.bucket.clone(),
            key: key.to_string(),
            upload_id,
            buffer: BytesMut::with_capacity(MULTIPART_CHUNK_BYTES),
            parts: Vec::new(),
            next_part_number: 1,
            finished: false,
        }))
    }

    async fn download_to_file(&self, key: &str, dest: &Path) -> anyhow::Result<()> {
        let mut resp = self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await?;

        let mut file = tokio::fs::File::create(dest).await?;
        while let Some(chunk) = resp.body.try_next().await? {
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        Ok(())
    }

    async fn put_artifact_file(
        &self,
        key: &str,
        src: &Path,
        content_type: &str,
        tagging: Option<&str>,
    ) -> anyhow::Result<()> {
        let body = ByteStream::from_path(src).await?;
        let mut req = self
            .client
            .put_object()
            .bucket(&self.bucket)
            .key(key)
            .content_type(content_type)
            .server_side_encryption(ServerSideEncryption::Aes256)
            .body(body);
        if let Some(tags) = tagging {
            req = req.tagging(tags);
        }
        req.send().await?;
        Ok(())
    }

    async fn get_object_stream(&self, key: &str) -> Result<DownloadedObject, ApiError> {
        self.ensure_configured()?;
        validate_s3_artifact_key(key, &self.artifact_prefix)
            .map_err(ApiError::service_unavailable)?;

        let resp = self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await
            .map_err(|err| {
                let is_not_found = err
                    .as_service_error()
                    .map(|se| se.is_no_such_key())
                    .unwrap_or(false);
                if is_not_found {
                    ApiError::not_found("Stored artifact not found")
                } else {
                    ApiError::service_unavailable("Durable artifact storage unavailable")
                }
            })?;

        let content_length = resp.content_length();
        let content_type = resp
            .content_type()
            .unwrap_or("application/octet-stream")
            .to_string();
        let content_disposition = resp.content_disposition().map(ToOwned::to_owned);

        let body = resp.body;
        let stream = futures_util::stream::try_unfold(body, |mut b| async move {
            match b.try_next().await {
                Ok(Some(chunk)) => Ok(Some((chunk, b))),
                Ok(None) => Ok(None),
                Err(e) => Err(std::io::Error::other(e.to_string())),
            }
        });

        Ok(DownloadedObject {
            stream: Box::pin(stream),
            content_length,
            content_type,
            content_disposition,
        })
    }

    async fn presign_get(&self, key: &str, ttl_seconds: u64) -> Result<String, ApiError> {
        self.ensure_configured()?;
        validate_s3_artifact_key(key, &self.artifact_prefix)
            .map_err(ApiError::service_unavailable)?;

        let presign_cfg = PresigningConfig::expires_in(Duration::from_secs(ttl_seconds.max(1)))
            .map_err(|_| ApiError::service_unavailable("Unable to generate artifact URL"))?;

        let req = self
            .client
            .get_object()
            .bucket(&self.bucket)
            .key(key)
            .presigned(presign_cfg)
            .await
            .map_err(|_| ApiError::service_unavailable("Unable to generate artifact URL"))?;

        Ok(req.uri().to_string())
    }

    async fn delete_queue_object(&self, key: &str) -> anyhow::Result<()> {
        let prefix = format!("{}/", self.queue_prefix.trim_matches('/'));
        if !key.starts_with(&prefix) {
            anyhow::bail!("Refusing to delete key outside queue prefix: {key}");
        }
        self.client
            .delete_object()
            .bucket(&self.bucket)
            .key(key)
            .send()
            .await?;
        Ok(())
    }
}
