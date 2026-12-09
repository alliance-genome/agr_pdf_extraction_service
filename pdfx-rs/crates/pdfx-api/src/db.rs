use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use pdfx_core::PDFX_V2_CONFIG_VERSION;
use pdfx_core::config::AppConfig;
use pdfx_core::dto::{
    format_utc_rfc3339_z, is_terminal_db_status, map_public_status, truncate_error_message,
};
use rust_decimal::prelude::ToPrimitive;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sqlx::postgres::{PgConnectOptions, PgPoolOptions, PgSslMode};
use sqlx::{PgPool, Row};
use uuid::Uuid;

/// Advisory lock ID (`'pdfx2'` = 0x7064667832) ensuring only one host runs the reaper at a time
/// during 2-host Instance Refresh.
const REAPER_ADVISORY_LOCK_KEY: i64 = 0x0000_0070_6466_7832;

#[derive(Debug, Clone)]
pub struct NewJobParams {
    pub process_id: Uuid,
    pub reference_curie: Option<String>,
    pub mod_abbreviation: Option<String>,
    pub source_pdf_md5: String,
    pub extract_images: bool,
    pub review_images: bool,
    pub upload_s3_key: String,
    pub options_json: Value,
    pub job_timeout_seconds: u64,
}

#[derive(Debug, Clone)]
pub struct ClaimedJob {
    pub process_id: Uuid,
    pub generation: i32,
    pub attempts: i32,
    pub upload_s3_key: String,
    pub extract_images: bool,
    pub reference_curie: Option<String>,
    pub mod_abbreviation: Option<String>,
    pub source_pdf_md5: String,
    pub options_json: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueueSummary {
    pub queued_count: i64,
    pub running_count: i64,
    pub oldest_queued_age_seconds: f64,
}

#[derive(Debug, Clone)]
pub struct RunRecord {
    pub process_id: Uuid,
    pub reference_curie: Option<String>,
    pub mod_abbreviation: Option<String>,
    pub source_pdf_md5: Option<String>,
    pub extract_images: bool,
    pub review_images: bool,
    pub db_status: String,
    pub started_at: Option<DateTime<Utc>>,
    pub ended_at: Option<DateTime<Utc>>,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub artifacts_json: Option<Value>,
    pub log_s3_key: Option<String>,
    pub consensus_metrics_json: Option<Value>,
    pub llm_usage_json: Option<Value>,
    pub llm_cost_usd: Option<f64>,
    pub pipeline: Option<Value>,
    pub progress: Option<Value>,
}

impl RunRecord {
    /// Convert into the exact v1 `GET /api/v1/extract/{process_id}` wire payload.
    pub fn to_status_payload(&self, error_max_chars: usize) -> Value {
        let mut obj = Map::new();
        obj.insert("process_id".into(), Value::String(self.process_id.to_string()));
        obj.insert(
            "reference_curie".into(),
            self.reference_curie
                .as_ref()
                .map(|v| Value::String(v.clone()))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "mod_abbreviation".into(),
            self.mod_abbreviation
                .as_ref()
                .map(|v| Value::String(v.clone()))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "source_pdf_md5".into(),
            self.source_pdf_md5
                .as_ref()
                .map(|v| Value::String(v.clone()))
                .unwrap_or(Value::Null),
        );
        obj.insert("extract_images".into(), Value::Bool(self.extract_images));
        obj.insert("review_images".into(), Value::Bool(self.review_images));
        obj.insert("status".into(), Value::String(map_public_status(&self.db_status)));
        obj.insert(
            "started_at".into(),
            self.started_at
                .map(|dt| Value::String(format_utc_rfc3339_z(dt)))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "ended_at".into(),
            self.ended_at
                .map(|dt| Value::String(format_utc_rfc3339_z(dt)))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "artifacts_json".into(),
            self.artifacts_json.clone().unwrap_or(Value::Null),
        );
        obj.insert(
            "log_s3_key".into(),
            self.log_s3_key
                .as_ref()
                .map(|v| Value::String(v.clone()))
                .unwrap_or(Value::Null),
        );
        obj.insert(
            "consensus_metrics_json".into(),
            self.consensus_metrics_json.clone().unwrap_or(Value::Null),
        );
        obj.insert(
            "llm_usage_json".into(),
            self.llm_usage_json.clone().unwrap_or(Value::Null),
        );
        obj.insert(
            "llm_cost_usd".into(),
            self.llm_cost_usd
                .and_then(|v| serde_json::Number::from_f64(v).map(Value::Number))
                .unwrap_or(Value::Null),
        );
        obj.insert("pipeline".into(), self.pipeline.clone().unwrap_or(Value::Null));
        obj.insert("progress".into(), self.progress.clone().unwrap_or(Value::Null));

        if self.error_code.is_some() || self.error_message.is_some() {
            obj.insert(
                "error_code".into(),
                self.error_code
                    .as_ref()
                    .map(|v| Value::String(v.clone()))
                    .unwrap_or(Value::Null),
            );
        }
        if let Some(msg) = &self.error_message
            && !msg.is_empty()
        {
            obj.insert(
                "error".into(),
                Value::String(truncate_error_message(msg, error_max_chars)),
            );
        }

        let mut available_extractors: Vec<Value> = Vec::new();
        let mut image_count: usize = 0;
        if let Some(Value::Object(arts)) = &self.artifacts_json {
            for method in ["docling", "grobid", "marker"] {
                if arts.contains_key(method) {
                    available_extractors.push(Value::String(method.to_string()));
                }
            }
            if let Some(Value::Array(imgs)) = arts.get("images") {
                image_count = imgs.len();
            }
        }
        obj.insert(
            "available_extractors".into(),
            Value::Array(available_extractors),
        );
        obj.insert("image_count".into(), Value::from(image_count));

        Value::Object(obj)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelOutcome {
    NotFound,
    AlreadyTerminal { public_status: String },
    CancelledImmediately,
    CancelRequested { claimed_by: Option<String> },
}

#[derive(Debug, Clone, Default)]
pub struct ReapReport {
    pub requeued: u64,
    pub failed: u64,
    pub cancelled: u64,
}

#[async_trait]
pub trait Database: Send + Sync {
    async fn ping(&self) -> anyhow::Result<()>;
    async fn insert_new_job(&self, params: NewJobParams) -> anyhow::Result<()>;
    async fn lookup_run(&self, process_id: Uuid) -> anyhow::Result<Option<RunRecord>>;
    async fn queue_summary(&self) -> anyhow::Result<QueueSummary>;
    async fn claim_next_job(
        &self,
        instance_id: &str,
        job_timeout_seconds: u64,
        max_attempts: i32,
    ) -> anyhow::Result<Option<ClaimedJob>>;
    async fn heartbeat_job(
        &self,
        process_id: Uuid,
        generation: i32,
        stage: &str,
        progress_percent: u8,
    ) -> anyhow::Result<bool>;
    async fn complete_job_succeeded(
        &self,
        process_id: Uuid,
        generation: i32,
        artifacts_json: Value,
        log_s3_key: Option<String>,
        consensus_metrics_json: Value,
    ) -> anyhow::Result<bool>;
    async fn complete_job_failed(
        &self,
        process_id: Uuid,
        generation: i32,
        error_code: &str,
        error_message: &str,
        log_s3_key: Option<String>,
    ) -> anyhow::Result<bool>;
    async fn complete_job_cancelled(
        &self,
        process_id: Uuid,
        generation: i32,
        reason: &str,
    ) -> anyhow::Result<bool>;
    async fn release_job_to_queue(
        &self,
        process_id: Uuid,
        generation: i32,
        refund_attempt: bool,
    ) -> anyhow::Result<bool>;
    async fn request_cancel(&self, process_id: Uuid, reason: &str) -> anyhow::Result<CancelOutcome>;
    async fn reap_stale_jobs(
        &self,
        heartbeat_stale_seconds: u64,
        max_attempts: i32,
    ) -> anyhow::Result<ReapReport>;
}

pub struct PostgresDatabase {
    pool: PgPool,
}

pub fn build_pg_connect_options(cfg: &AppConfig) -> anyhow::Result<PgConnectOptions> {
    let mut opts = PgConnectOptions::from_str(&cfg.database_url)
        .map_err(|e| anyhow::anyhow!("Invalid DATABASE_URL: {e}"))?;

    if let Some(ca_path) = &cfg.rds_ca_bundle_path
        && Path::new(ca_path).exists()
    {
        opts = opts
            .ssl_mode(PgSslMode::VerifyFull)
            .ssl_root_cert(ca_path);
    }

    // `PgConnectOptions::options` formats each `(k, v)` pair as `-c {k}={v}` automatically.
    opts = opts.options([("statement_timeout", cfg.db_statement_timeout_ms.to_string())]);
    Ok(opts)
}

impl PostgresDatabase {
    pub async fn connect(cfg: &AppConfig) -> anyhow::Result<Self> {
        let opts = build_pg_connect_options(cfg)?;

        let pool = PgPoolOptions::new()
            .max_connections(cfg.db_pool_max_connections.max(2))
            .acquire_timeout(Duration::from_secs(5))
            .test_before_acquire(true)
            .connect_with(opts)
            .await?;

        Ok(Self { pool })
    }
}

#[async_trait]
impl Database for PostgresDatabase {
    async fn ping(&self) -> anyhow::Result<()> {
        sqlx::query("SELECT 1").execute(&self.pool).await?;
        Ok(())
    }

    async fn insert_new_job(&self, params: NewJobParams) -> anyhow::Result<()> {
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            r#"
            INSERT INTO extraction_run (
                process_id, reference_curie, mod_abbreviation, source_pdf_md5,
                config_version, extract_images, review_images, status
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, 'queued')
            "#,
        )
        .bind(params.process_id)
        .bind(&params.reference_curie)
        .bind(&params.mod_abbreviation)
        .bind(&params.source_pdf_md5)
        .bind(PDFX_V2_CONFIG_VERSION)
        .bind(params.extract_images)
        .bind(params.review_images)
        .execute(&mut *tx)
        .await?;

        let timeout_secs = params.job_timeout_seconds as i64;
        sqlx::query(
            r#"
            INSERT INTO pdfx_v2_job (
                process_id, state, generation, attempts, upload_s3_key, options_json,
                progress_json, created_at, deadline_at
            )
            VALUES (
                $1, 'queued', 1, 0, $2, $3,
                jsonb_build_object(
                    'stage', 'queued',
                    'display', 'Job queued',
                    'stage_display', 'Job queued',
                    'percent', 0
                ),
                NOW(),
                NOW() + ($4 * INTERVAL '1 second')
            )
            "#,
        )
        .bind(params.process_id)
        .bind(&params.upload_s3_key)
        .bind(&params.options_json)
        .bind(timeout_secs)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    async fn lookup_run(&self, process_id: Uuid) -> anyhow::Result<Option<RunRecord>> {
        let row = sqlx::query(
            r#"
            SELECT
                r.process_id,
                r.reference_curie,
                r.mod_abbreviation,
                r.source_pdf_md5,
                r.extract_images,
                r.review_images,
                r.status,
                r.started_at,
                r.ended_at,
                r.error_code,
                r.error_message,
                r.artifacts_json,
                r.log_s3_key,
                r.consensus_metrics_json,
                r.llm_usage_json,
                r.llm_cost_usd,
                CASE
                    WHEN v.process_id IS NOT NULL THEN jsonb_build_object(
                        'stage', COALESCE(v.progress_json->>'stage', v.state),
                        'state', v.state,
                        'generation', v.generation,
                        'attempts', v.attempts,
                        'created_at', v.created_at,
                        'deadline_at', v.deadline_at,
                        'claimed_by', v.claimed_by
                    )
                    WHEN p.process_id IS NOT NULL THEN jsonb_build_object(
                        'stage', p.stage,
                        'state', p.state,
                        'generation', p.generation,
                        'created_at', p.created_at,
                        'deadline_at', p.deadline_at,
                        'stage_started_at', p.stage_started_at,
                        'extraction_ended_at', p.extraction_ended_at
                    )
                END AS pipeline,
                COALESCE(v.progress_json, p.progress) AS progress
            FROM extraction_run r
            LEFT JOIN pdfx_v2_job v USING (process_id)
            LEFT JOIN pipeline_job p USING (process_id)
            WHERE r.process_id = $1
            "#,
        )
        .bind(process_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = row else {
            return Ok(None);
        };

        let cost_decimal: Option<rust_decimal::Decimal> = row.try_get("llm_cost_usd")?;
        Ok(Some(RunRecord {
            process_id: row.try_get("process_id")?,
            reference_curie: row.try_get("reference_curie")?,
            mod_abbreviation: row.try_get("mod_abbreviation")?,
            source_pdf_md5: row.try_get("source_pdf_md5")?,
            extract_images: row.try_get("extract_images")?,
            review_images: row.try_get("review_images")?,
            db_status: row.try_get("status")?,
            started_at: row.try_get("started_at")?,
            ended_at: row.try_get("ended_at")?,
            error_code: row.try_get("error_code")?,
            error_message: row.try_get("error_message")?,
            artifacts_json: row.try_get("artifacts_json")?,
            log_s3_key: row.try_get("log_s3_key")?,
            consensus_metrics_json: row.try_get("consensus_metrics_json")?,
            llm_usage_json: row.try_get("llm_usage_json")?,
            llm_cost_usd: cost_decimal.and_then(|d| d.to_f64()),
            pipeline: row.try_get("pipeline")?,
            progress: row.try_get("progress")?,
        }))
    }

    async fn queue_summary(&self) -> anyhow::Result<QueueSummary> {
        let row = sqlx::query(
            r#"
            SELECT
                COUNT(*) FILTER (WHERE state = 'queued') AS queued_count,
                COUNT(*) FILTER (WHERE state = 'running') AS running_count,
                COALESCE(
                    EXTRACT(EPOCH FROM (NOW() - MIN(created_at) FILTER (WHERE state = 'queued')))::DOUBLE PRECISION,
                    0.0
                ) AS oldest_age
            FROM pdfx_v2_job
            WHERE state IN ('queued', 'running')
            "#,
        )
        .fetch_one(&self.pool)
        .await?;

        Ok(QueueSummary {
            queued_count: row.try_get::<i64, _>("queued_count")?,
            running_count: row.try_get::<i64, _>("running_count")?,
            oldest_queued_age_seconds: row.try_get::<f64, _>("oldest_age")?.max(0.0),
        })
    }

    async fn claim_next_job(
        &self,
        instance_id: &str,
        job_timeout_seconds: u64,
        max_attempts: i32,
    ) -> anyhow::Result<Option<ClaimedJob>> {
        let mut tx = self.pool.begin().await?;
        let candidate = sqlx::query(
            r#"
            SELECT j.process_id, j.generation, j.attempts, j.upload_s3_key, j.options_json,
                   r.extract_images, r.reference_curie, r.mod_abbreviation, r.source_pdf_md5
            FROM pdfx_v2_job j
            JOIN extraction_run r USING (process_id)
            WHERE j.state = 'queued'
              AND j.cancel_requested_at IS NULL
              AND j.attempts < $1
              AND r.status NOT IN ('succeeded', 'failed', 'cancelled')
            ORDER BY j.created_at ASC
            FOR UPDATE OF j SKIP LOCKED
            LIMIT 1
            "#,
        )
        .bind(max_attempts)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = candidate else {
            tx.commit().await?;
            return Ok(None);
        };

        let process_id: Uuid = row.try_get("process_id")?;
        let prev_generation: i32 = row.try_get("generation")?;
        let prev_attempts: i32 = row.try_get("attempts")?;
        let next_generation = prev_generation + 1;
        let next_attempts = prev_attempts + 1;
        let timeout_secs = (job_timeout_seconds as i64).saturating_add(120);

        sqlx::query(
            r#"
            UPDATE pdfx_v2_job
            SET state = 'running',
                generation = $2,
                attempts = $3,
                claimed_by = $4,
                heartbeat_at = NOW(),
                deadline_at = NOW() + ($5 * INTERVAL '1 second'),
                progress_json = jsonb_build_object(
                    'stage', 'extracting',
                    'display', 'Running Docling extraction',
                    'stage_display', 'Running Docling extraction',
                    'percent', 10
                )
            WHERE process_id = $1
            "#,
        )
        .bind(process_id)
        .bind(next_generation)
        .bind(next_attempts)
        .bind(instance_id)
        .bind(timeout_secs)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            r#"
            UPDATE extraction_run
            SET status = 'running',
                started_at = COALESCE(started_at, NOW())
            WHERE process_id = $1
              AND status NOT IN ('succeeded', 'failed', 'cancelled')
            "#,
        )
        .bind(process_id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;

        Ok(Some(ClaimedJob {
            process_id,
            generation: next_generation,
            attempts: next_attempts,
            upload_s3_key: row.try_get("upload_s3_key")?,
            extract_images: row.try_get("extract_images")?,
            reference_curie: row.try_get("reference_curie")?,
            mod_abbreviation: row.try_get("mod_abbreviation")?,
            source_pdf_md5: row
                .try_get::<Option<String>, _>("source_pdf_md5")?
                .unwrap_or_default(),
            options_json: row.try_get("options_json")?,
        }))
    }

    async fn heartbeat_job(
        &self,
        process_id: Uuid,
        generation: i32,
        stage: &str,
        progress_percent: u8,
    ) -> anyhow::Result<bool> {
        let progress = json!({
            "stage": stage,
            "display": stage,
            "stage_display": stage,
            "percent": progress_percent,
        });
        let row = sqlx::query(
            r#"
            UPDATE pdfx_v2_job
            SET heartbeat_at = NOW(),
                progress_json = $3
            WHERE process_id = $1
              AND generation = $2
              AND state = 'running'
            RETURNING (cancel_requested_at IS NOT NULL) AS cancel_requested
            "#,
        )
        .bind(process_id)
        .bind(generation)
        .bind(&progress)
        .fetch_optional(&self.pool)
        .await?;

        match row {
            Some(r) => Ok(r.try_get::<bool, _>("cancel_requested")?),
            None => Ok(true), // Generation lost or no longer running -> stop work
        }
    }

    async fn complete_job_succeeded(
        &self,
        process_id: Uuid,
        generation: i32,
        artifacts_json: Value,
        log_s3_key: Option<String>,
        consensus_metrics_json: Value,
    ) -> anyhow::Result<bool> {
        let mut tx = self.pool.begin().await?;

        let job_updated = sqlx::query(
            r#"
            UPDATE pdfx_v2_job
            SET state = 'succeeded',
                heartbeat_at = NOW(),
                progress_json = jsonb_build_object(
                    'stage', 'complete',
                    'display', 'Extraction complete',
                    'stage_display', 'Extraction complete',
                    'percent', 100
                )
            WHERE process_id = $1
              AND generation = $2
              AND state = 'running'
              AND cancel_requested_at IS NULL
            "#,
        )
        .bind(process_id)
        .bind(generation)
        .execute(&mut *tx)
        .await?
        .rows_affected();

        if job_updated != 1 {
            tx.rollback().await?;
            return Ok(false);
        }

        let run_updated = sqlx::query(
            r#"
            UPDATE extraction_run
            SET status = 'succeeded',
                ended_at = NOW(),
                error_code = NULL,
                error_message = NULL,
                artifacts_json = $2,
                log_s3_key = $3,
                consensus_metrics_json = $4,
                llm_cost_usd = 0
            WHERE process_id = $1
              AND status NOT IN ('succeeded', 'failed', 'cancelled')
            "#,
        )
        .bind(process_id)
        .bind(&artifacts_json)
        .bind(&log_s3_key)
        .bind(&consensus_metrics_json)
        .execute(&mut *tx)
        .await?
        .rows_affected();

        if run_updated != 1 {
            tx.rollback().await?;
            return Ok(false);
        }

        tx.commit().await?;
        Ok(true)
    }

    async fn complete_job_failed(
        &self,
        process_id: Uuid,
        generation: i32,
        error_code: &str,
        error_message: &str,
        log_s3_key: Option<String>,
    ) -> anyhow::Result<bool> {
        let mut tx = self.pool.begin().await?;

        let job_updated = sqlx::query(
            r#"
            UPDATE pdfx_v2_job
            SET state = 'failed',
                heartbeat_at = NOW()
            WHERE process_id = $1
              AND generation = $2
              AND state = 'running'
              AND cancel_requested_at IS NULL
            "#,
        )
        .bind(process_id)
        .bind(generation)
        .execute(&mut *tx)
        .await?
        .rows_affected();

        if job_updated != 1 {
            tx.rollback().await?;
            return Ok(false);
        }

        sqlx::query(
            r#"
            UPDATE extraction_run
            SET status = 'failed',
                ended_at = NOW(),
                error_code = $2,
                error_message = $3,
                log_s3_key = COALESCE($4, log_s3_key)
            WHERE process_id = $1
              AND status NOT IN ('succeeded', 'failed', 'cancelled')
            "#,
        )
        .bind(process_id)
        .bind(error_code)
        .bind(error_message)
        .bind(&log_s3_key)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(true)
    }

    async fn complete_job_cancelled(
        &self,
        process_id: Uuid,
        generation: i32,
        reason: &str,
    ) -> anyhow::Result<bool> {
        let mut tx = self.pool.begin().await?;

        let row = sqlx::query(
            r#"
            UPDATE pdfx_v2_job
            SET state = 'cancelled',
                heartbeat_at = NOW(),
                cancel_requested_at = COALESCE(cancel_requested_at, NOW()),
                cancel_reason = COALESCE(cancel_reason, $3)
            WHERE process_id = $1
              AND generation = $2
              AND state = 'running'
              AND cancel_requested_at IS NOT NULL
            RETURNING COALESCE(cancel_reason, $3) AS final_reason
            "#,
        )
        .bind(process_id)
        .bind(generation)
        .bind(reason)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            tx.rollback().await?;
            return Ok(false);
        };
        let final_reason: String = row.try_get("final_reason")?;

        sqlx::query(
            r#"
            UPDATE extraction_run
            SET status = 'cancelled',
                ended_at = NOW(),
                error_code = 'cancelled',
                error_message = $2
            WHERE process_id = $1
              AND status NOT IN ('succeeded', 'failed', 'cancelled')
            "#,
        )
        .bind(process_id)
        .bind(&final_reason)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(true)
    }

    async fn release_job_to_queue(
        &self,
        process_id: Uuid,
        generation: i32,
        refund_attempt: bool,
    ) -> anyhow::Result<bool> {
        let mut tx = self.pool.begin().await?;

        let updated = sqlx::query(
            r#"
            UPDATE pdfx_v2_job
            SET state = 'queued',
                generation = generation + 1,
                attempts = CASE WHEN $3 THEN GREATEST(attempts - 1, 0) ELSE attempts END,
                claimed_by = NULL,
                heartbeat_at = NULL,
                progress_json = jsonb_build_object(
                    'stage', 'queued',
                    'display', 'Re-queued while worker recovers',
                    'stage_display', 'Re-queued while worker recovers',
                    'percent', 0
                )
            WHERE process_id = $1
              AND generation = $2
              AND state = 'running'
              AND cancel_requested_at IS NULL
            "#,
        )
        .bind(process_id)
        .bind(generation)
        .bind(refund_attempt)
        .execute(&mut *tx)
        .await?
        .rows_affected();

        if updated != 1 {
            tx.rollback().await?;
            return Ok(false);
        }

        sqlx::query(
            r#"
            UPDATE extraction_run
            SET status = 'queued'
            WHERE process_id = $1
              AND status NOT IN ('succeeded', 'failed', 'cancelled')
            "#,
        )
        .bind(process_id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(true)
    }

    async fn request_cancel(&self, process_id: Uuid, reason: &str) -> anyhow::Result<CancelOutcome> {
        let mut tx = self.pool.begin().await?;

        // Lock pdfx_v2_job BEFORE extraction_run to match claim/complete lock ordering and prevent deadlocks.
        let job_row = sqlx::query(
            r#"
            SELECT state, claimed_by FROM pdfx_v2_job
            WHERE process_id = $1
            FOR UPDATE
            "#,
        )
        .bind(process_id)
        .fetch_optional(&mut *tx)
        .await?;

        let run_row = sqlx::query(
            r#"
            SELECT status FROM extraction_run
            WHERE process_id = $1
            FOR UPDATE
            "#,
        )
        .bind(process_id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(run_row) = run_row else {
            tx.rollback().await?;
            return Ok(CancelOutcome::NotFound);
        };

        let db_status: String = run_row.try_get("status")?;
        if is_terminal_db_status(&db_status) {
            tx.rollback().await?;
            return Ok(CancelOutcome::AlreadyTerminal {
                public_status: map_public_status(&db_status),
            });
        }

        match job_row {
            Some(jrow) => {
                let state: String = jrow.try_get("state")?;
                let claimed_by: Option<String> = jrow.try_get("claimed_by")?;
                if state == "queued" {
                    sqlx::query(
                        r#"
                        UPDATE pdfx_v2_job
                        SET state = 'cancelled',
                            cancel_requested_at = NOW(),
                            cancel_reason = $2
                        WHERE process_id = $1
                        "#,
                    )
                    .bind(process_id)
                    .bind(reason)
                    .execute(&mut *tx)
                    .await?;

                    sqlx::query(
                        r#"
                        UPDATE extraction_run
                        SET status = 'cancelled',
                            ended_at = NOW(),
                            error_code = 'cancelled',
                            error_message = $2
                        WHERE process_id = $1
                          AND status NOT IN ('succeeded', 'failed', 'cancelled')
                        "#,
                    )
                    .bind(process_id)
                    .bind(reason)
                    .execute(&mut *tx)
                    .await?;

                    tx.commit().await?;
                    Ok(CancelOutcome::CancelledImmediately)
                } else if state == "running" {
                    sqlx::query(
                        r#"
                        UPDATE pdfx_v2_job
                        SET cancel_requested_at = COALESCE(cancel_requested_at, NOW()),
                            cancel_reason = COALESCE(cancel_reason, $2)
                        WHERE process_id = $1
                        "#,
                    )
                    .bind(process_id)
                    .bind(reason)
                    .execute(&mut *tx)
                    .await?;

                    tx.commit().await?;
                    Ok(CancelOutcome::CancelRequested { claimed_by })
                } else {
                    tx.rollback().await?;
                    Ok(CancelOutcome::AlreadyTerminal {
                        public_status: map_public_status(&state),
                    })
                }
            }
            None => {
                // Non-terminal v1 row without pdfx_v2_job; mark cancelled atomically.
                sqlx::query(
                    r#"
                    UPDATE extraction_run
                    SET status = 'cancelled',
                        ended_at = NOW(),
                        error_code = 'cancelled',
                        error_message = $2
                    WHERE process_id = $1
                      AND status NOT IN ('succeeded', 'failed', 'cancelled')
                    "#,
                )
                .bind(process_id)
                .bind(reason)
                .execute(&mut *tx)
                .await?;
                tx.commit().await?;
                Ok(CancelOutcome::CancelledImmediately)
            }
        }
    }

    async fn reap_stale_jobs(
        &self,
        heartbeat_stale_seconds: u64,
        max_attempts: i32,
    ) -> anyhow::Result<ReapReport> {
        let mut tx = self.pool.begin().await?;

        let acquired: bool = sqlx::query_scalar("SELECT pg_try_advisory_xact_lock($1)")
            .bind(REAPER_ADVISORY_LOCK_KEY)
            .fetch_one(&mut *tx)
            .await?;

        if !acquired {
            tx.rollback().await?;
            return Ok(ReapReport::default());
        }

        let stale_secs = heartbeat_stale_seconds as i64;
        let stale_rows = sqlx::query(
            r#"
            SELECT process_id, attempts, cancel_requested_at, cancel_reason
            FROM pdfx_v2_job
            WHERE state = 'running'
              AND (
                  heartbeat_at < NOW() - ($1 * INTERVAL '1 second')
                  OR deadline_at < NOW()
              )
            FOR UPDATE SKIP LOCKED
            "#,
        )
        .bind(stale_secs)
        .fetch_all(&mut *tx)
        .await?;

        let mut report = ReapReport::default();
        for row in stale_rows {
            let process_id: Uuid = row.try_get("process_id")?;
            let attempts: i32 = row.try_get("attempts")?;
            let cancel_requested: Option<DateTime<Utc>> = row.try_get("cancel_requested_at")?;
            let cancel_reason: Option<String> = row.try_get("cancel_reason")?;

            if cancel_requested.is_some() {
                let reason = cancel_reason
                    .unwrap_or_else(|| "Cancelled by user request".to_string());
                sqlx::query("UPDATE pdfx_v2_job SET state = 'cancelled' WHERE process_id = $1")
                    .bind(process_id)
                    .execute(&mut *tx)
                    .await?;
                sqlx::query(
                    r#"
                    UPDATE extraction_run
                    SET status = 'cancelled', ended_at = NOW(), error_code = 'cancelled', error_message = $2
                    WHERE process_id = $1 AND status NOT IN ('succeeded', 'failed', 'cancelled')
                    "#,
                )
                .bind(process_id)
                .bind(&reason)
                .execute(&mut *tx)
                .await?;
                report.cancelled += 1;
            } else if attempts < max_attempts {
                sqlx::query(
                    r#"
                    UPDATE pdfx_v2_job
                    SET state = 'queued',
                        generation = generation + 1,
                        claimed_by = NULL,
                        heartbeat_at = NULL,
                        progress_json = jsonb_build_object(
                            'stage', 'queued',
                            'display', 'Re-queued after worker restart',
                            'stage_display', 'Re-queued after worker restart',
                            'percent', 0
                        )
                    WHERE process_id = $1
                    "#,
                )
                .bind(process_id)
                .execute(&mut *tx)
                .await?;
                sqlx::query(
                    r#"
                    UPDATE extraction_run
                    SET status = 'queued'
                    WHERE process_id = $1 AND status NOT IN ('succeeded', 'failed', 'cancelled')
                    "#,
                )
                .bind(process_id)
                .execute(&mut *tx)
                .await?;
                report.requeued += 1;
            } else {
                sqlx::query("UPDATE pdfx_v2_job SET state = 'failed' WHERE process_id = $1")
                    .bind(process_id)
                    .execute(&mut *tx)
                    .await?;
                sqlx::query(
                    r#"
                    UPDATE extraction_run
                    SET status = 'failed',
                        ended_at = NOW(),
                        error_code = 'worker_timeout',
                        error_message = 'Extraction exceeded maximum attempts or heartbeat timeout'
                    WHERE process_id = $1 AND status NOT IN ('succeeded', 'failed', 'cancelled')
                    "#,
                )
                .bind(process_id)
                .execute(&mut *tx)
                .await?;
                report.failed += 1;
            }
        }

        // Also expire queued jobs older than 6 days (before S3 7-day queue payload lifecycle deletion).
        let expired_queued = sqlx::query(
            r#"
            SELECT process_id
            FROM pdfx_v2_job
            WHERE state = 'queued'
              AND created_at < NOW() - INTERVAL '6 days'
            FOR UPDATE SKIP LOCKED
            "#,
        )
        .fetch_all(&mut *tx)
        .await?;

        for row in expired_queued {
            let process_id: Uuid = row.try_get("process_id")?;
            sqlx::query("UPDATE pdfx_v2_job SET state = 'failed' WHERE process_id = $1")
                .bind(process_id)
                .execute(&mut *tx)
                .await?;
            sqlx::query(
                r#"
                UPDATE extraction_run
                SET status = 'failed',
                    ended_at = NOW(),
                    error_code = 'queue_expired',
                    error_message = 'Queued extraction expired before processing'
                WHERE process_id = $1 AND status NOT IN ('succeeded', 'failed', 'cancelled')
                "#,
            )
            .bind(process_id)
            .execute(&mut *tx)
            .await?;
            report.failed += 1;
        }

        tx.commit().await?;
        Ok(report)
    }
}
