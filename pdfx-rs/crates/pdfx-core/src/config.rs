use std::env;
use std::path::PathBuf;

pub const DISABLED_OPTIONAL_AUTH_VALUE: &str = "__PDFX_EMPTY__";

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub bind_addr: String,
    pub instance_id: String,

    // Database
    pub database_url: String,
    pub rds_ca_bundle_path: Option<PathBuf>,
    pub db_pool_max_connections: u32,
    pub db_statement_timeout_ms: u64,

    // S3
    pub aws_region: String,
    pub artifact_s3_bucket: String,
    pub artifact_s3_prefix: String,
    pub queue_s3_prefix: String,
    pub artifact_url_ttl_seconds: u64,
    pub image_url_ttl_seconds: u64,
    pub image_retention_ttl_seconds: u64,

    // Cognito Auth
    pub auth_disabled: bool,
    pub cognito_region: String,
    pub cognito_user_pool_id: String,
    pub cognito_required_scope: String,
    pub cognito_accepted_scopes: String,
    pub cognito_accepted_client_ids: String,
    pub healthcheck_bearer_token: Option<String>,

    // Queue, Scratch & Worker
    pub scratch_dir: PathBuf,
    pub max_queued_jobs: i64,
    pub min_free_scratch_bytes: u64,
    pub job_timeout_seconds: u64,
    pub heartbeat_stale_seconds: u64,
    pub max_job_attempts: i32,
    pub status_error_message_max_chars: usize,
    pub worker_base_url: String,
    pub worker_base_urls: Vec<String>,
    pub worker_cancel_grace_seconds: u64,
    pub worker_restart_command: Option<String>,
    pub worker_restart_commands: Vec<Option<String>>,
    pub allow_cpu_dev: bool,

    // Sentry
    pub sentry_enabled: bool,
    pub sentry_dsn: Option<String>,
    pub sentry_runtime_secret_id: Option<String>,
    pub sentry_project: Option<String>,
    pub sentry_environment: String,
    pub sentry_release: String,
    pub sentry_allow_insecure_dsn: bool,
    pub sentry_traces_sample_rate: f32,
}

impl AppConfig {
    pub fn from_env() -> Result<Self, String> {
        let raw_db_url = env_nonempty("DATABASE_URL")
            .or_else(|| env_nonempty("STATUS_DATABASE_URL"))
            .unwrap_or_default();
        let database_url = normalize_database_url(&raw_db_url);

        let rds_ca_bundle_path = env_nonempty("RDS_CA_BUNDLE_PATH")
            .map(PathBuf::from)
            .or_else(|| {
                let default_path = PathBuf::from("/opt/pdfx/rds-ca.pem");
                if default_path.exists() {
                    Some(default_path)
                } else {
                    None
                }
            });

        let aws_region = env_nonempty("AWS_REGION")
            .or_else(|| env_nonempty("AWS_DEFAULT_REGION"))
            .or_else(|| env_nonempty("EC2_REGION"))
            .unwrap_or_else(|| "us-east-1".to_string());

        let artifact_s3_bucket = env_nonempty("ARTIFACT_S3_BUCKET")
            .or_else(|| env_nonempty("AUDIT_S3_BUCKET"))
            .unwrap_or_default();

        let artifact_s3_prefix = env_nonempty("ARTIFACT_S3_PREFIX")
            .unwrap_or_else(|| "pdfx/audit".to_string())
            .trim_matches('/')
            .to_string();

        let queue_s3_prefix = env_nonempty("QUEUE_S3_PREFIX")
            .unwrap_or_else(|| "pdfx-proxy-queue/payloads/v2".to_string())
            .trim_matches('/')
            .to_string();

        let instance_id = env_nonempty("PDFX_INSTANCE_ID")
            .or_else(|| env_nonempty("HOSTNAME"))
            .unwrap_or_else(|| format!("pdfx-v2-{}", uuid::Uuid::new_v4()));

        let healthcheck_bearer_token = env_nonempty("HEALTHCHECK_BEARER_TOKEN")
            .or_else(|| env_nonempty("CANARY_BEARER_TOKEN"));

        let worker_base_url = env_nonempty("WORKER_BASE_URL")
            .unwrap_or_else(|| "http://127.0.0.1:8081".to_string())
            .trim_end_matches('/')
            .to_string();
        let worker_base_urls: Vec<String> = match env_nonempty("WORKER_BASE_URLS") {
            Some(csv) => {
                let parsed: Vec<String> = csv
                    .split(',')
                    .map(str::trim)
                    .map(|s| s.trim_end_matches('/'))
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                if parsed.is_empty() {
                    vec![worker_base_url.clone()]
                } else {
                    parsed
                }
            }
            None => vec![worker_base_url.clone()],
        };
        let worker_restart_command = env_nonempty("WORKER_RESTART_COMMAND");
        let mut worker_restart_commands: Vec<Option<String>> =
            match env_nonempty("WORKER_RESTART_COMMANDS") {
                Some(raw) => raw
                    .split(';')
                    .map(|s| {
                        let t = s.trim();
                        if t.is_empty() {
                            None
                        } else {
                            Some(t.to_string())
                        }
                    })
                    .collect(),
                None => vec![worker_restart_command.clone()],
            };
        while worker_restart_commands.len() < worker_base_urls.len() {
            worker_restart_commands.push(None);
        }

        Ok(Self {
            bind_addr: env_nonempty("PDFX_BIND_ADDR").unwrap_or_else(|| "0.0.0.0:8080".to_string()),
            instance_id,
            database_url,
            rds_ca_bundle_path,
            db_pool_max_connections: env_parse("DB_POOL_MAX_CONNECTIONS", 16)?,
            db_statement_timeout_ms: env_parse("DB_STATEMENT_TIMEOUT_MS", 5_000)?,
            aws_region: aws_region.clone(),
            artifact_s3_bucket,
            artifact_s3_prefix,
            queue_s3_prefix,
            artifact_url_ttl_seconds: env_parse("ARTIFACT_URL_TTL_SECONDS", 3_600)?,
            image_url_ttl_seconds: env_parse("IMAGE_URL_TTL_SECONDS", 3_600)?,
            image_retention_ttl_seconds: env_parse("IMAGE_RETENTION_TTL_SECONDS", 604_800)?,
            auth_disabled: env_bool("PDFX_AUTH_DISABLED", false),
            cognito_region: env_nonempty("COGNITO_REGION").unwrap_or(aws_region),
            cognito_user_pool_id: env_nonempty("COGNITO_USER_POOL_ID").unwrap_or_default(),
            cognito_required_scope: env_nonempty("COGNITO_REQUIRED_SCOPE").unwrap_or_default(),
            cognito_accepted_scopes: env_nonempty("COGNITO_ACCEPTED_SCOPES").unwrap_or_default(),
            cognito_accepted_client_ids: env_nonempty("COGNITO_ACCEPTED_CLIENT_IDS")
                .unwrap_or_default(),
            healthcheck_bearer_token,
            scratch_dir: PathBuf::from(
                env_nonempty("SCRATCH_DIR").unwrap_or_else(|| "/var/lib/pdfx/scratch".to_string()),
            ),
            max_queued_jobs: env_parse("MAX_QUEUED_JOBS", 50)?,
            min_free_scratch_bytes: env_parse(
                "MIN_FREE_SCRATCH_BYTES",
                2 * 1024 * 1024 * 1024_u64,
            )?,
            job_timeout_seconds: env_parse("JOB_TIMEOUT_SECONDS", 2_100)?,
            heartbeat_stale_seconds: env_parse("HEARTBEAT_STALE_SECONDS", 120)?,
            max_job_attempts: env_parse("MAX_JOB_ATTEMPTS", 2)?,
            status_error_message_max_chars: env_parse("STATUS_ERROR_MESSAGE_MAX_CHARS", 4_000)?,
            worker_base_url: worker_base_urls[0].clone(),
            worker_base_urls,
            worker_cancel_grace_seconds: env_parse("WORKER_CANCEL_GRACE_SECONDS", 15)?,
            worker_restart_command,
            worker_restart_commands,
            allow_cpu_dev: env_bool("PDFX_ALLOW_CPU_DEV", false),
            sentry_enabled: env_bool("SENTRY_ENABLED", true),
            sentry_dsn: env_nonempty("SENTRY_DSN"),
            sentry_runtime_secret_id: env_nonempty("SENTRY_RUNTIME_SECRET_ID"),
            sentry_project: env_nonempty("SENTRY_PROJECT"),
            sentry_environment: env_nonempty("SENTRY_ENVIRONMENT")
                .unwrap_or_else(|| "local".to_string()),
            sentry_release: env_nonempty("SENTRY_RELEASE")
                .unwrap_or_else(|| format!("pdfx@{}", env!("CARGO_PKG_VERSION"))),
            sentry_allow_insecure_dsn: env_bool("SENTRY_ALLOW_INSECURE_DSN", false),
            sentry_traces_sample_rate: env_parse("SENTRY_TRACES_SAMPLE_RATE", 0.1_f32)?,
        })
    }
}

/// Normalize SQLAlchemy-style PostgreSQL DSNs (`postgresql+psycopg2://...`) into
/// standard `postgresql://...` URLs accepted by `sqlx`.
pub fn normalize_database_url(url: &str) -> String {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("postgresql+psycopg2://") {
        format!("postgresql://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("postgres+psycopg2://") {
        format!("postgresql://{rest}")
    } else {
        trimmed.to_string()
    }
}

/// Split a comma-separated Cognito scope or client_id list, stripping whitespace and
/// ignoring the `__PDFX_EMPTY__` SSM/ECS sentinel value.
pub fn split_cognito_csv(value: &str) -> std::collections::HashSet<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != DISABLED_OPTIONAL_AUTH_VALUE)
        .map(ToOwned::to_owned)
        .collect()
}

fn env_nonempty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"),
        Err(_) => default,
    }
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    match env_nonempty(key) {
        Some(v) => v
            .parse::<T>()
            .map_err(|e| format!("Invalid env {key}='{v}': {e}")),
        None => Ok(default),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_sqlalchemy_postgres_dsn() {
        assert_eq!(
            normalize_database_url("postgresql+psycopg2://host:5432/db?sslmode=require"),
            "postgresql://host:5432/db?sslmode=require"
        );
        assert_eq!(
            normalize_database_url("postgresql://host/db"),
            "postgresql://host/db"
        );
    }

    #[test]
    fn splits_cognito_csv_and_ignores_sentinel() {
        let s = split_cognito_csv(" __PDFX_EMPTY__ , scope/a , , scope/b ");
        assert_eq!(s.len(), 2);
        assert!(s.contains("scope/a"));
        assert!(s.contains("scope/b"));
        assert!(!s.contains(DISABLED_OPTIONAL_AUTH_VALUE));
    }
}
