use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use pdfx_api::auth::CognitoAuth;
use pdfx_api::db::PostgresDatabase;
use pdfx_api::routes::build_router;
use pdfx_api::s3::S3ArtifactStore;
use pdfx_api::scheduler::spawn_background_loops;
use pdfx_api::scratch::ScratchManager;
use pdfx_api::state::AppState;
use pdfx_api::worker::{HttpWorkerClient, WorkerClient};
use pdfx_core::config::AppConfig;
use pdfx_core::sanitize::{sanitize_sentry_event, validate_dsn_scheme};
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .json()
        .init();

    let config = AppConfig::from_env().map_err(|e| anyhow::anyhow!(e))?;
    let _sentry_guard = init_sentry(&config).await;

    tracing::info!(
        bind_addr = %config.bind_addr,
        instance_id = %config.instance_id,
        worker_slots = config.worker_base_urls.len(),
        worker_base_urls = ?config.worker_base_urls,
        "Starting pdfx-api v2"
    );

    let db = Arc::new(PostgresDatabase::connect(&config).await?);
    let store = Arc::new(S3ArtifactStore::from_config(&config).await);
    let auth = Arc::new(CognitoAuth::from_config(&config));
    let scratch = Arc::new(ScratchManager::new(
        config.scratch_dir.clone(),
        config.min_free_scratch_bytes,
    )?);
    let workers: Vec<Arc<dyn WorkerClient>> = config
        .worker_base_urls
        .iter()
        .enumerate()
        .map(|(idx, url)| {
            let restart_cmd = config
                .worker_restart_commands
                .get(idx)
                .cloned()
                .flatten();
            Arc::new(HttpWorkerClient::new(
                url.clone(),
                config.job_timeout_seconds,
                restart_cmd,
            )) as Arc<dyn WorkerClient>
        })
        .collect();

    let state = AppState::with_workers(config.clone(), auth, db, store, workers, scratch);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    spawn_background_loops(Arc::clone(&state), shutdown_rx);

    let router = build_router(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind(&config.bind_addr).await?;
    tracing::info!(addr = %config.bind_addr, "pdfx-api listening");

    let drain_state = Arc::clone(&state);
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            tracing::info!("Shutdown signal received; marking instance draining");
            drain_state
                .accepting_submissions
                .store(false, Ordering::Release);
            let _ = shutdown_tx.send(true);

            // Wait briefly for ALB deregistration & active job completion (up to 45s).
            let deadline = tokio::time::Instant::now() + Duration::from_secs(45);
            while drain_state.local_active_jobs.load(Ordering::Acquire) > 0
                && tokio::time::Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        })
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

async fn init_sentry(cfg: &AppConfig) -> Option<sentry::ClientInitGuard> {
    if !cfg.sentry_enabled {
        return None;
    }

    let dsn = if let Some(explicit) = &cfg.sentry_dsn {
        Some(explicit.clone())
    } else if let Some(secret_id) = &cfg.sentry_runtime_secret_id {
        let project = cfg.sentry_project.as_deref().unwrap_or("");
        if project != "pdfx-dev" && project != "pdfx-prod" {
            tracing::warn!("SENTRY_PROJECT not set to pdfx-dev or pdfx-prod; Sentry disabled");
            return None;
        }
        fetch_sentry_dsn_from_secrets_manager(&cfg.aws_region, secret_id, project).await
    } else {
        None
    };

    let dsn = dsn?;
    if let Err(err) = validate_dsn_scheme(&dsn, cfg.sentry_allow_insecure_dsn) {
        tracing::warn!(error = %err, "Sentry DSN rejected; reporting disabled");
        return None;
    }

    let guard = sentry::init((
        dsn,
        sentry::ClientOptions {
            environment: Some(cfg.sentry_environment.clone().into()),
            release: Some(cfg.sentry_release.clone().into()),
            server_name: Some("pdfx".into()),
            send_default_pii: false,
            max_breadcrumbs: 0,
            // Transactions bypass before_send in sentry-rust 0.37; keep 0.0 so only allowlist-scrubbed events leave.
            traces_sample_rate: 0.0,
            before_send: Some(Arc::new(sanitize_sentry_event)),
            ..Default::default()
        },
    ));
    sentry::configure_scope(|scope| {
        scope.set_tag("pdfx.component", "api");
    });
    Some(guard)
}

async fn fetch_sentry_dsn_from_secrets_manager(
    region: &str,
    secret_id: &str,
    project: &str,
) -> Option<String> {
    let aws_cfg = aws_config::defaults(aws_config::BehaviorVersion::latest())
        .region(aws_config::Region::new(region.to_string()))
        .load()
        .await;
    let client = aws_sdk_secretsmanager::Client::new(&aws_cfg);
    let resp = match tokio::time::timeout(
        Duration::from_secs(3),
        client.get_secret_value().secret_id(secret_id).send(),
    )
    .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => {
            tracing::warn!(secret_id, error = %err, "Failed reading Sentry runtime secret from Secrets Manager");
            return None;
        }
        Err(_) => {
            tracing::warn!(secret_id, "Timed out reading Sentry runtime secret from Secrets Manager");
            return None;
        }
    };
    let Some(secret_str) = resp.secret_string() else {
        tracing::warn!(secret_id, "Sentry runtime secret had no string payload");
        return None;
    };
    let parsed: serde_json::Value = match serde_json::from_str(secret_str) {
        Ok(v) => v,
        Err(_) => {
            tracing::warn!(secret_id, "Sentry runtime secret was not valid JSON");
            return None;
        }
    };
    let dsn = parsed
        .get("projects")
        .and_then(|p| p.get(project))
        .and_then(|p| p.get("dsn_private_vpc"))
        .and_then(|v| v.as_str())
        .map(ToOwned::to_owned);
    if dsn.is_none() {
        tracing::warn!(secret_id, project, "Sentry runtime secret missing project dsn_private_vpc");
    }
    dsn
}
