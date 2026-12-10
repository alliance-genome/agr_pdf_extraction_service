use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path as AxumPath, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::{Duration as ChronoDuration, Utc};
use md5::{Digest, Md5};
use pdfx_core::dto::{
    copy_image_metadata, format_utc_rfc3339_z, is_completed_public_status, is_valid_download_method,
    map_public_status, normalize_image_manifest_entry, parse_bool_form, validate_clear_cache_scope,
    validate_extract_methods,
};
use pdfx_core::{MAX_MULTIPART_BODY_BYTES, MAX_UPLOAD_BYTES};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::db::{CancelOutcome, NewJobParams, RunRecord};
use crate::error::ApiError;
use crate::s3::DownloadedObject;
use crate::state::AppState;

const PDF_MAGIC: &[u8] = b"%PDF-";
const PDF_MAGIC_SCAN_BYTES: usize = 1024;

/// Build the exact 16-route public `/api/v1/*` Axum router.
/// Intentionally does NOT expose unauthenticated `/config` or multi-tenant `/extractions`.
pub fn build_router(state: Arc<AppState>) -> Router {
    let extract_route = Router::new()
        .route("/api/v1/extract", post(submit_extraction))
        .layer(DefaultBodyLimit::max(MAX_MULTIPART_BODY_BYTES as usize));

    Router::new()
        // Health & metrics (no auth — exact v1 contract)
        .route("/api/v1/health/live", get(health_live))
        .route("/api/v1/health", get(health))
        .route("/api/v1/health/deep", get(health_deep))
        .route("/api/v1/metrics", get(metrics))
        // Operational status & wake (auth required)
        .route("/api/v1/status", get(status))
        .route("/api/v1/wake", post(wake))
        // Extraction lifecycle & artifact downloads (auth required)
        .merge(extract_route)
        .route("/api/v1/extract/{process_id}", get(get_extraction_status))
        .route("/api/v1/extract/{process_id}/cancel", post(cancel_extraction))
        .route(
            "/api/v1/extract/{process_id}/download/{method}",
            get(download_extraction_output),
        )
        .route("/api/v1/extract/{process_id}/images", get(list_extraction_images))
        .route(
            "/api/v1/extract/{process_id}/images/urls",
            get(get_extraction_image_urls),
        )
        .route(
            "/api/v1/extract/{process_id}/images/{filename}",
            get(download_extraction_image),
        )
        .route(
            "/api/v1/extract/{process_id}/artifacts",
            get(get_extraction_artifacts),
        )
        .route(
            "/api/v1/extract/{process_id}/artifacts/urls",
            get(get_extraction_artifact_urls),
        )
        .route("/api/v1/extract/{process_id}/logs", get(get_extraction_logs))
        .layer(middleware::from_fn(capture_5xx_to_sentry))
        .with_state(state)
}

async fn capture_5xx_to_sentry(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let method = req.method().to_string();
    let resp = next.run(req).await;
    let status = resp.status();
    if status.is_server_error() && !path.starts_with("/api/v1/health") {
        let route_group = if path.starts_with("/api/v1/extract") {
            "/api/v1/extract/*"
        } else {
            path.as_str()
        };
        sentry::with_scope(
            |scope| {
                scope.set_tag("pdfx.component", "api");
                scope.set_tag("http.method", &method);
                scope.set_tag("http.route", route_group);
                scope.set_tag("http.status_code", status.as_u16().to_string());
            },
            || {
                sentry::capture_message("PDFX HTTP 5xx response", sentry::Level::Error);
            },
        );
    }
    resp
}

fn auth_header(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
}

fn parse_process_id(raw: &str) -> Result<Uuid, ApiError> {
    Uuid::parse_str(raw).map_err(|_| ApiError::bad_request("Invalid process_id"))
}

// --- 1. GET /api/v1/health/live ---

async fn health_live() -> Json<Value> {
    Json(json!({
        "proxy": "ok",
        "status": "live",
    }))
}

// --- 2. GET /api/v1/health ---
// Returns 503 during startup warmup or drain so ALB never routes traffic to an unready host.
// Once warm, returns 200 with `status: "healthy" | "degraded"`, `ec2: "ready" | "busy"`, `state: "ready" | "busy"`
// satisfying both ALB health checks and `agr_ai_curation/backend/src/api/documents.py`!

const WORKER_RECOVERY_GRACE_SECS: u64 = 120;

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let summary = state.db.queue_summary().await.ok();
    let db_ok = summary.is_some();
    let q = summary.unwrap_or_default();

    let worker_ready = state.is_worker_ready();
    let ever_ready = state.has_ever_been_ready();
    let accepting = state.is_accepting();
    let local_active = state.local_active_jobs.load(Ordering::Acquire);
    let busy = state.all_ready_workers_busy();

    if !accepting {
        let body = json!({
            "proxy": "draining",
            "status": "degraded",
            "state": "stopping",
            "ec2": "stopping",
            "reason": "draining",
            "gpu_healthy": false,
            "gpu_accepting_submissions": false,
            "queue_depth": q.queued_count,
            "queue_durable": true,
            "active_jobs": local_active,
            "active_backend_jobs": q.running_count,
        });
        return (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
    }

    if !worker_ready {
        let unready_secs = state.unready_elapsed_secs().unwrap_or(0);
        // Once this host has warmed up at least once, return 200 degraded during a bounded
        // recovery window so a routine worker restart (cancel/timeout/OOM) doesn't trigger
        // ASG termination of our sole GPU instance.
        if ever_ready && unready_secs <= WORKER_RECOVERY_GRACE_SECS {
            let body = json!({
                "proxy": "ok",
                "status": "degraded",
                "state": "busy",
                "ec2": "busy",
                "reason": "worker_recovering",
                "gpu_healthy": false,
                "gpu_busy": true,
                "gpu_accepting_submissions": db_ok,
                "queue_depth": q.queued_count,
                "queue_durable": true,
                "active_jobs": local_active,
                "active_backend_jobs": q.running_count,
                "version": "2.0",
            });
            return (StatusCode::OK, Json(body)).into_response();
        }
        let reason = if ever_ready {
            "worker_recovery_timeout"
        } else {
            "worker_warming_up"
        };
        let body = json!({
            "proxy": "ok",
            "status": "degraded",
            "state": "starting",
            "ec2": "starting",
            "reason": reason,
            "gpu_healthy": false,
            "gpu_accepting_submissions": false,
            "queue_depth": q.queued_count,
            "queue_durable": true,
            "active_jobs": local_active,
            "active_backend_jobs": q.running_count,
        });
        return (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
    }

    let ec2_state = if busy { "busy" } else { "ready" };
    let overall_status = if db_ok { "healthy" } else { "degraded" };

    let mut body = json!({
        "proxy": "ok",
        "status": overall_status,
        "state": ec2_state,
        "ec2": ec2_state,
        "gpu_healthy": true,
        "gpu_busy": busy,
        "gpu_accepting_submissions": db_ok,
        "worker_slots_total": state.worker_count(),
        "worker_slots_ready": state.ready_worker_count(),
        "worker_slots_busy": state.busy_worker_count(),
        "queue_depth": q.queued_count,
        "queue_durable": true,
        "active_jobs": local_active,
        "active_backend_jobs": q.running_count,
        "version": "2.0",
    });

    if !db_ok
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("reason".into(), Value::String("database_unavailable".into()));
    }

    (StatusCode::OK, Json(body)).into_response()
}

// --- 3. GET /api/v1/health/deep ---
// Unauthenticated aggregate check (never leaks job IDs or tenant payloads).

async fn health_deep(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (auth_mode, auth_valid, auth_error) = if let Some(tok) = &state.config.healthcheck_bearer_token {
        match state
            .auth
            .validate_authorization(Some(&format!("Bearer {tok}")))
            .await
        {
            Ok(_) => ("token_validation", true, None),
            Err(err) => (
                "token_validation",
                false,
                Some(
                    err.body
                        .get("detail")
                        .and_then(Value::as_str)
                        .unwrap_or("Auth failed")
                        .to_string(),
                ),
            ),
        }
    } else if state.auth.is_disabled() {
        ("auth_disabled", true, None)
    } else {
        match state.auth.validate_authorization(None).await {
            Err(err) if err.status == StatusCode::UNAUTHORIZED => {
                ("guard_rejects_missing_header", true, None)
            }
            Err(err) => (
                "guard_rejects_missing_header",
                false,
                Some(format!("Unexpected auth guard status: {}", err.status)),
            ),
            Ok(_) => (
                "guard_rejects_missing_header",
                false,
                Some("Auth guard accepted empty header unexpectedly".to_string()),
            ),
        }
    };

    let ping_ok = state.db.ping().await.is_ok();
    let summary = state.db.queue_summary().await.ok();
    let db_ok = ping_ok && summary.is_some();
    let q = summary.unwrap_or_default();

    let health_checks = futures_util::future::join_all(
        state.workers.iter().map(|slot| slot.client.health()),
    )
    .await;
    let mut ready_slots = 0usize;
    let mut any_reachable = false;
    for res in health_checks {
        match res {
            Ok(wh) if wh.ready && (wh.cuda_available || state.config.allow_cpu_dev) => {
                any_reachable = true;
                ready_slots += 1;
            }
            Ok(_) => {
                any_reachable = true;
            }
            Err(_) => {}
        }
    }
    let (downstream_ok, downstream_status, downstream_error) = if ready_slots > 0 {
        (true, Some(200), None)
    } else if any_reachable {
        (false, Some(503), Some("worker_not_ready".to_string()))
    } else {
        (false, None, Some("worker_unreachable".to_string()))
    };

    let deep_status = if auth_valid && db_ok && downstream_ok {
        "healthy"
    } else {
        "degraded"
    };

    let ec2_state = if !state.is_worker_ready() {
        "starting"
    } else if state.all_ready_workers_busy() {
        "busy"
    } else {
        "ready"
    };

    Json(json!({
        "status": deep_status,
        "ec2": ec2_state,
        "auth_check_mode": auth_mode,
        "proxy_auth_valid": auth_valid,
        "proxy_auth_error": auth_error,
        "database_ok": db_ok,
        "downstream_roundtrip_ok": downstream_ok && db_ok,
        "downstream_status_code": downstream_status,
        "downstream_error": downstream_error,
        "worker_slots_total": state.worker_count(),
        "worker_slots_ready": ready_slots,
        "queue_depth": q.queued_count,
        "queue_durable": true,
    }))
}

// --- 4. GET /api/v1/metrics ---

async fn metrics(State(state): State<Arc<AppState>>) -> Json<Value> {
    let q = state.db.queue_summary().await.unwrap_or_default();
    let scratch_free = state.scratch.available_bytes().unwrap_or(0);
    let worker_rss_mb = state.total_worker_rss_mb().await;

    Json(json!({
        "queue_depth": q.queued_count,
        "queue_durable": true,
        "backend_work_idle_seconds": (state.idle_seconds() * 100.0).round() / 100.0,
        "backend_work_observed": state.work_observed.load(Ordering::Acquire),
        "oldest_pending_age_seconds": (q.oldest_queued_age_seconds * 100.0).round() / 100.0,
        "replay_failure_count": 0,
        "replay_inflight_count": 0,
        "active_backend_jobs": q.running_count,
        "ec2_stop_events_total": 0,
        "ec2_stop_blocked_total": 0,
        "ec2_startup_timeout_total": 0,
        "ec2_replacement_requests_total": 0,
        "ec2_stale_monitor_exits_total": 0,
        "scratch_free_bytes": scratch_free,
        "scratch_reserved_bytes": state.scratch.reserved_bytes(),
        "worker_rss_mb": worker_rss_mb,
        "worker_ready": state.is_worker_ready(),
        "worker_slots_total": state.worker_count(),
        "worker_slots_ready": state.ready_worker_count(),
        "worker_slots_busy": state.busy_worker_count(),
        "uptime_seconds": state.started_at.elapsed().as_secs(),
    }))
}

// --- 5. GET /api/v1/status ---

#[derive(Debug, Deserialize)]
struct StatusQuery {
    #[serde(default)]
    #[allow(dead_code)]
    wake: bool,
}

async fn status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(_q): Query<StatusQuery>,
) -> Result<Json<Value>, ApiError> {
    state
        .auth
        .validate_authorization(auth_header(&headers))
        .await?;

    let qs = state.db.queue_summary().await.unwrap_or_default();
    let local_active = state.local_active_jobs.load(Ordering::Acquire);
    let ready = state.is_worker_ready();
    let state_str = if !ready {
        "starting"
    } else if state.all_ready_workers_busy() {
        "busy"
    } else {
        "ready"
    };

    Ok(Json(json!({
        "state": state_str,
        "warming_up": !ready,
        "idle_minutes": ((state.idle_seconds() / 60.0) * 10.0).round() / 10.0,
        "ready_minutes": ((state.started_at.elapsed().as_secs_f64() / 60.0) * 10.0).round() / 10.0,
        "active_jobs": local_active,
        "active_backend_jobs": qs.running_count,
        "queued_jobs": qs.queued_count,
        "queue_durable": true,
    })))
}

// --- 6. POST /api/v1/wake ---

async fn wake(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    state
        .auth
        .validate_authorization(auth_header(&headers))
        .await?;

    let state_str = if !state.is_worker_ready() {
        "starting"
    } else if state.all_ready_workers_busy() {
        "busy"
    } else {
        "ready"
    };

    Ok(Json(json!({ "state": state_str })))
}

// --- 7. POST /api/v1/extract ---

const MAX_FORM_FIELD_BYTES: usize = 4096;
const MAX_FORM_FIELDS: usize = 32;

async fn read_capped_form_field(
    field: &mut axum::extract::multipart::Field<'_>,
    name: &str,
) -> Result<String, ApiError> {
    let mut buf: Vec<u8> = Vec::with_capacity(256);
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|e| ApiError::bad_request(format!("Invalid form field '{name}': {e}")))?
    {
        if buf.len().saturating_add(chunk.len()) > MAX_FORM_FIELD_BYTES {
            return Err(ApiError::bad_request(format!(
                "Form field '{name}' exceeds maximum allowed length of {MAX_FORM_FIELD_BYTES} bytes."
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf)
        .map_err(|_| ApiError::bad_request(format!("Form field '{name}' is not valid UTF-8")))
}

async fn submit_extraction(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Result<Response, ApiError> {
    // Pre-body checks BEFORE parsing Multipart or streaming potentially 500 MiB payload:
    // 1. Auth (401/403 always beats 400/415)
    state
        .auth
        .validate_authorization(auth_header(req.headers()))
        .await
        .map_err(|e| e.with_close_connection())?;

    // 2. Drain state
    if !state.is_accepting() {
        return Err(ApiError::service_unavailable(
            "Service instance is draining; retry on the replacement instance.",
        )
        .with_retry_after(5)
        .with_close_connection());
    }

    // 3. Content-Length pre-check (fast-fail oversized bodies with Connection: close)
    let declared_len: Option<u64> = req
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    if let Some(len) = declared_len
        && len > MAX_MULTIPART_BODY_BYTES
    {
        return Err(ApiError::payload_too_large(format!(
            "Upload exceeds maximum allowed size of {} bytes (500 MiB).",
            MAX_UPLOAD_BYTES
        )));
    }

    // 4. Queue capacity pre-check
    let summary = state
        .db
        .queue_summary()
        .await
        .map_err(|_| ApiError::service_unavailable("Queue database unavailable"))?;
    if summary.queued_count >= state.config.max_queued_jobs {
        return Err(ApiError::too_many_requests(
            "Too many queued jobs. Try again later.",
            30,
        ));
    }

    // 5. Atomic NVMe scratch reservation (reserve declared_len or worst-case MAX_UPLOAD_BYTES for chunked bodies)
    let reserve_bytes = declared_len
        .unwrap_or(MAX_UPLOAD_BYTES)
        .min(MAX_UPLOAD_BYTES);
    let _scratch_reservation = state.scratch.try_reserve(reserve_bytes)?;

    // Only now extract Multipart from the request body.
    let mut multipart = Multipart::from_request(req, &state)
        .await
        .map_err(|e| ApiError::bad_request(format!("Invalid multipart request: {e}")))?;

    let process_id = Uuid::new_v4();
    let process_id_str = process_id.to_string();
    let upload_s3_key = format!(
        "{}/{}.pdf",
        state.store.queue_prefix().trim_matches('/'),
        process_id_str
    );
    let local_upload_path = state.scratch.upload_cache_path(&process_id_str);

    // Ensure temp local file is deleted on error path.
    struct TempFileCleanup {
        path: std::path::PathBuf,
        keep: bool,
    }
    impl Drop for TempFileCleanup {
        fn drop(&mut self) {
            if !self.keep {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
    let mut file_cleanup = TempFileCleanup {
        path: local_upload_path.clone(),
        keep: false,
    };

    let mut form_fields: HashMap<String, String> = HashMap::new();
    let mut got_file = false;
    let mut file_size: u64 = 0;
    let mut source_pdf_md5 = String::new();
    let mut upload_completed_in_s3 = false;

    let parse_result: Result<(), ApiError> = async {
        while let Some(mut field) = multipart
            .next_field()
            .await
            .map_err(|e| ApiError::bad_request(format!("Invalid multipart payload: {e}")))?
        {
            let name = field.name().unwrap_or("").to_string();
            if name == "file" {
                if got_file {
                    return Err(ApiError::bad_request("Multiple file fields are not allowed"));
                }
                got_file = true;

                let mut local_file = tokio::fs::File::create(&local_upload_path)
                    .await
                    .map_err(|_| ApiError::service_unavailable("Scratch storage write failed"))?;
                let mut s3_sink = state
                    .store
                    .begin_upload_stream(&upload_s3_key)
                    .await
                    .map_err(|_| ApiError::service_unavailable("Durable queue storage unavailable"))?;

                let mut md5 = Md5::new();
                let mut magic_buf: Vec<u8> = Vec::with_capacity(PDF_MAGIC_SCAN_BYTES);
                let mut magic_checked = false;

                while let Some(chunk) = field.chunk().await.map_err(|e| {
                    ApiError::bad_request(format!("Error reading uploaded PDF stream: {e}"))
                })? {
                    file_size = file_size.saturating_add(chunk.len() as u64);
                    if file_size > MAX_UPLOAD_BYTES {
                        s3_sink.abort().await;
                        return Err(ApiError::payload_too_large(format!(
                            "PDF exceeds maximum allowed size of {} bytes (500 MiB).",
                            MAX_UPLOAD_BYTES
                        )));
                    }

                    // Scan first 1024 bytes across arbitrary chunk boundaries for `%PDF-`.
                    if !magic_checked {
                        let need = PDF_MAGIC_SCAN_BYTES.saturating_sub(magic_buf.len());
                        let take = need.min(chunk.len());
                        magic_buf.extend_from_slice(&chunk[..take]);
                        if contains_pdf_magic(&magic_buf) {
                            magic_checked = true;
                        } else if magic_buf.len() >= PDF_MAGIC_SCAN_BYTES {
                            s3_sink.abort().await;
                            return Err(ApiError::bad_request(
                                "Uploaded file is not a valid PDF (missing %PDF- header).",
                            ));
                        }
                    }

                    md5.update(&chunk);

                    // Write to NVMe scratch + pipeline S3 multipart concurrently!
                    let (local_res, s3_res) =
                        tokio::join!(local_file.write_all(&chunk), s3_sink.write_chunk(&chunk));
                    if local_res.is_err() {
                        s3_sink.abort().await;
                        return Err(ApiError::service_unavailable(
                            "Failed writing upload to local scratch",
                        ));
                    }
                    if s3_res.is_err() {
                        s3_sink.abort().await;
                        return Err(ApiError::service_unavailable(
                            "Failed streaming upload to durable S3 queue",
                        ));
                    }
                }

                if file_size == 0 || (!magic_checked && !contains_pdf_magic(&magic_buf)) {
                    s3_sink.abort().await;
                    return Err(ApiError::bad_request(
                        "Uploaded file is empty or not a valid PDF (missing %PDF- header).",
                    ));
                }

                local_file
                    .flush()
                    .await
                    .map_err(|_| ApiError::service_unavailable("Failed flushing local scratch file"))?;

                s3_sink.complete().await.map_err(|_| {
                    ApiError::service_unavailable("Failed finalizing upload in durable S3 queue")
                })?;
                upload_completed_in_s3 = true;
                source_pdf_md5 = hex::encode(md5.finalize());
            } else {
                if form_fields.len() >= MAX_FORM_FIELDS {
                    return Err(ApiError::bad_request(
                        "Too many multipart form fields",
                    ));
                }
                let val = read_capped_form_field(&mut field, &name).await?;
                form_fields.insert(name, val);
            }
        }
        Ok(())
    }
    .await;

    if let Err(err) = parse_result {
        if upload_completed_in_s3 {
            let _ = state.store.delete_queue_object(&upload_s3_key).await;
        }
        return Err(err);
    }

    if !got_file {
        return Err(ApiError::bad_request("Missing required 'file' upload field"));
    }

    // Validate form parameters (exact v1 compatibility).
    let methods_raw = form_fields
        .get("methods")
        .map(String::as_str)
        .unwrap_or("grobid,docling,marker");
    let merge = parse_bool_form(form_fields.get("merge").map(String::as_str), true);
    let extract_images =
        parse_bool_form(form_fields.get("extract_images").map(String::as_str), false);
    let review_images =
        parse_bool_form(form_fields.get("review_images").map(String::as_str), false);
    let clear_cache = parse_bool_form(form_fields.get("clear_cache").map(String::as_str), false);

    let clear_cache_scope = match validate_clear_cache_scope(
        form_fields.get("clear_cache_scope").map(String::as_str),
    ) {
        Ok(v) => v,
        Err(msg) => {
            if upload_completed_in_s3 {
                let _ = state.store.delete_queue_object(&upload_s3_key).await;
            }
            return Err(ApiError::bad_request(msg));
        }
    };

    let requested_methods = match validate_extract_methods(methods_raw, merge) {
        Ok(v) => v,
        Err((code, msg)) => {
            if upload_completed_in_s3 {
                let _ = state.store.delete_queue_object(&upload_s3_key).await;
            }
            return Err(ApiError::json(
                StatusCode::BAD_REQUEST,
                json!({ "detail": msg, "error_code": code }),
            ));
        }
    };

    let reference_curie = form_fields
        .get("reference_curie")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mod_abbreviation = form_fields
        .get("mod_abbreviation")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let options_json = json!({
        "methods": requested_methods,
        "merge": merge,
        "extract_images": extract_images,
        "review_images": review_images,
        "clear_cache": clear_cache,
        "clear_cache_scope": clear_cache_scope,
        "file_size_bytes": file_size,
    });

    if let Err(err) = state
        .db
        .insert_new_job(NewJobParams {
            process_id,
            reference_curie,
            mod_abbreviation,
            source_pdf_md5,
            extract_images,
            review_images,
            upload_s3_key: upload_s3_key.clone(),
            options_json,
            job_timeout_seconds: state.config.job_timeout_seconds,
        })
        .await
    {
        tracing::error!(process_id = %process_id_str, error = %err, "Failed inserting new pdfx_v2_job");
        if upload_completed_in_s3 {
            let _ = state.store.delete_queue_object(&upload_s3_key).await;
        }
        return Err(ApiError::service_unavailable(
            "Unable to persist extraction job",
        ));
    }

    // Keep cached NVMe upload for immediate pickup by any idle local scheduler slot.
    file_cleanup.keep = true;
    state.work_notify.notify_waiters();

    let busy = state.all_ready_workers_busy();
    let state_str = if !state.is_worker_ready() {
        "starting"
    } else if busy {
        "busy"
    } else {
        "ready"
    };
    let status_val = if state.is_worker_ready() {
        "queued"
    } else {
        "warming_up"
    };

    let (display, message) = if busy {
        (
            "PDFX worker busy; job waiting in queue",
            "PDFX worker is already processing another job. This job is queued and will start automatically.",
        )
    } else {
        (
            "Job queued",
            "Job queued. Poll GET /api/v1/extract/{process_id} for status.",
        )
    };

    Ok((
        StatusCode::ACCEPTED,
        Json(json!({
            "process_id": process_id_str,
            "status": status_val,
            "state": state_str,
            "message": message,
            "retry_after": 5,
            "progress": {
                "stage": "queued",
                "display": display,
                "stage_display": display,
                "percent": 0,
            }
        })),
    )
        .into_response())
}

fn contains_pdf_magic(buf: &[u8]) -> bool {
    buf.windows(PDF_MAGIC.len()).any(|w| w == PDF_MAGIC)
}

// --- 8. GET /api/v1/extract/{process_id} ---

async fn get_extraction_status(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    state
        .auth
        .validate_authorization(auth_header(&headers))
        .await?;

    let process_id = parse_process_id(&raw_id)?;
    let run = state
        .db
        .lookup_run(process_id)
        .await
        .map_err(|_| ApiError::service_unavailable("Durable status metadata unavailable"))?
        .ok_or_else(|| ApiError::not_found("process_id not found"))?;

    Ok(Json(
        run.to_status_payload(state.config.status_error_message_max_chars),
    ))
}

// --- 9. POST /api/v1/extract/{process_id}/cancel ---

#[derive(Debug, Deserialize, Default)]
struct CancelRequestBody {
    #[serde(default)]
    reason: Option<String>,
}

async fn cancel_extraction(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    state
        .auth
        .validate_authorization(auth_header(&headers))
        .await?;

    let process_id = parse_process_id(&raw_id)?;
    let canonical_id = process_id.to_string();

    let parsed_body: CancelRequestBody = if body.iter().all(u8::is_ascii_whitespace) {
        CancelRequestBody::default()
    } else {
        serde_json::from_slice(&body)
            .map_err(|e| ApiError::bad_request(format!("Invalid cancel JSON body: {e}")))?
    };

    let reason = parsed_body
        .reason
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Cancelled by user request".to_string());

    let outcome = state
        .db
        .request_cancel(process_id, &reason)
        .await
        .map_err(|_| ApiError::service_unavailable("Durable status metadata unavailable"))?;

    match outcome {
        CancelOutcome::NotFound => Err(ApiError::not_found("process_id not found")),
        CancelOutcome::AlreadyTerminal { public_status } => Ok((
            StatusCode::CONFLICT,
            Json(json!({
                "process_id": canonical_id,
                "status": public_status,
                "message": "Extraction is already terminal.",
            })),
        )
            .into_response()),
        CancelOutcome::CancelledImmediately => {
            // Best-effort delete of queued PDF upload
            let upload_key = format!(
                "{}/{}.pdf",
                state.store.queue_prefix().trim_matches('/'),
                canonical_id
            );
            let _ = state.store.delete_queue_object(&upload_key).await;
            let _ = tokio::fs::remove_file(state.scratch.upload_cache_path(&canonical_id)).await;

            Ok((
                StatusCode::ACCEPTED,
                Json(json!({
                    "process_id": canonical_id,
                    "status": "cancelled",
                    "message": reason,
                })),
            )
                .into_response())
        }
        CancelOutcome::CancelRequested { claimed_by } => {
            // If running on THIS instance, immediately signal local worker (otherwise the
            // owning instance picks up `cancel_requested_at` on its next 5s heartbeat!).
            if claimed_by.as_deref() == Some(state.config.instance_id.as_str()) {
                state.cancel_active_worker(process_id).await;
            }
            Ok((
                StatusCode::ACCEPTED,
                Json(json!({
                    "process_id": canonical_id,
                    "status": "cancel_requested",
                    "message": reason,
                })),
            )
                .into_response())
        }
    }
}

// --- Artifact helpers ---

async fn lookup_artifact_run_authed(
    state: &AppState,
    raw_id: &str,
    require_completed: bool,
) -> Result<RunRecord, ApiError> {
    let process_id = parse_process_id(raw_id)?;
    let run = state
        .db
        .lookup_run(process_id)
        .await
        .map_err(|_| ApiError::service_unavailable("Durable artifact metadata unavailable"))?
        .ok_or_else(|| ApiError::not_found("process_id not found"))?;

    if require_completed && !is_completed_public_status(&map_public_status(&run.db_status)) {
        return Err(ApiError::conflict("Job not complete yet"));
    }
    Ok(run)
}

async fn lookup_artifact_run(
    state: &AppState,
    raw_id: &str,
    headers: &HeaderMap,
    require_completed: bool,
) -> Result<RunRecord, ApiError> {
    state
        .auth
        .validate_authorization(auth_header(headers))
        .await?;
    lookup_artifact_run_authed(state, raw_id, require_completed).await
}

fn stream_response(obj: DownloadedObject) -> Response {
    let body = Body::from_stream(obj.stream);
    let mut builder = Response::builder().status(StatusCode::OK);
    if let Ok(ct) = HeaderValue::from_str(&obj.content_type) {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    if let Some(len) = obj.content_length
        && let Ok(cl) = HeaderValue::from_str(&len.to_string())
    {
        builder = builder.header(header::CONTENT_LENGTH, cl);
    }
    if let Some(disp) = obj.content_disposition
        && let Ok(cd) = HeaderValue::from_str(&disp)
    {
        builder = builder.header(header::CONTENT_DISPOSITION, cd);
    }
    builder
        .body(body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn normalized_images(run: &RunRecord) -> Vec<Map<String, Value>> {
    run.artifacts_json
        .as_ref()
        .and_then(|v| v.get("images"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(normalize_image_manifest_entry)
                .collect()
        })
        .unwrap_or_default()
}

// --- 10. GET /api/v1/extract/{process_id}/download/{method} ---

async fn download_extraction_output(
    State(state): State<Arc<AppState>>,
    AxumPath((raw_id, method)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    state
        .auth
        .validate_authorization(auth_header(&headers))
        .await?;
    if !is_valid_download_method(&method) {
        return Err(ApiError::bad_request("Invalid method"));
    }

    let run = lookup_artifact_run_authed(&state, &raw_id, true).await?;
    let key = run
        .artifacts_json
        .as_ref()
        .and_then(|a| a.get(&method))
        .and_then(Value::as_str);

    if let Some(s3_key) = key {
        let obj = state.store.get_object_stream(s3_key).await?;
        return Ok(stream_response(obj));
    }

    if matches!(method.as_str(), "merged" | "audit" | "page_provenance")
        && run.consensus_metrics_json.is_some()
    {
        return Err(ApiError::internal(
            "Completed merge artifact is internally unavailable",
        ));
    }

    Err(ApiError::not_found("Output file not found for method"))
}

// --- 11. GET /api/v1/extract/{process_id}/images ---

async fn list_extraction_images(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let run = lookup_artifact_run(&state, &raw_id, &headers, true).await?;
    let images: Vec<Value> = normalized_images(&run)
        .into_iter()
        .map(Value::Object)
        .collect();
    Ok(Json(json!({
        "process_id": raw_id,
        "images": images,
        "source": "s3",
    })))
}

// --- 12. GET /api/v1/extract/{process_id}/images/urls ---

async fn get_extraction_image_urls(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let run = lookup_artifact_run(&state, &raw_id, &headers, true).await?;
    let ttl = state.config.image_url_ttl_seconds.max(1);
    let expires_at = format_utc_rfc3339_z(Utc::now() + ChronoDuration::seconds(ttl as i64));

    let mut out_images: Vec<Value> = Vec::new();
    for img in normalized_images(&run) {
        let Some(s3_key) = img.get("s3_key").and_then(Value::as_str) else {
            continue;
        };
        let url = state.store.presign_get(s3_key, ttl).await?;
        let mut entry = Map::new();
        entry.insert(
            "filename".into(),
            img.get("filename").cloned().unwrap_or(Value::Null),
        );
        entry.insert("s3_key".into(), Value::String(s3_key.to_string()));
        entry.insert(
            "size_bytes".into(),
            img.get("size_bytes").cloned().unwrap_or(Value::Null),
        );
        entry.insert("url".into(), Value::String(url));
        entry.insert("expires_at".into(), Value::String(expires_at.clone()));
        copy_image_metadata(&img, &mut entry);
        out_images.push(Value::Object(entry));
    }

    Ok(Json(json!({
        "process_id": raw_id,
        "images": out_images,
        "manifest_ttl_seconds": ttl,
        "image_retention_ttl_seconds": state.config.image_retention_ttl_seconds,
    })))
}

// --- 13. GET /api/v1/extract/{process_id}/images/{filename} ---

async fn download_extraction_image(
    State(state): State<Arc<AppState>>,
    AxumPath((raw_id, filename)): AxumPath<(String, String)>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let run = lookup_artifact_run(&state, &raw_id, &headers, true).await?;
    for img in normalized_images(&run) {
        if img.get("filename").and_then(Value::as_str) == Some(filename.as_str())
            && let Some(s3_key) = img.get("s3_key").and_then(Value::as_str)
        {
            let obj = state.store.get_object_stream(s3_key).await?;
            return Ok(stream_response(obj));
        }
    }
    Err(ApiError::not_found("Image not found"))
}

// --- 14. GET /api/v1/extract/{process_id}/artifacts ---

async fn get_extraction_artifacts(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let run = lookup_artifact_run(&state, &raw_id, &headers, false).await?;
    Ok(Json(json!({
        "process_id": raw_id,
        "artifacts_json": run.artifacts_json.unwrap_or_else(|| json!({})),
    })))
}

// --- 15. GET /api/v1/extract/{process_id}/artifacts/urls ---

async fn get_extraction_artifact_urls(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let run = lookup_artifact_run(&state, &raw_id, &headers, false).await?;

    // Collect ONLY receipt S3 keys (never captions or scientific text) — exact parity with `artifacts.py`.
    let mut entries: Vec<(String, String)> = Vec::new();
    if let Some(Value::Object(arts)) = &run.artifacts_json {
        for (name, val) in arts {
            if let Value::String(s) = val
                && s.contains('/')
            {
                entries.push((format!("$.{name}"), s.clone()));
            }
        }
        if let Some(Value::Object(native)) = arts.get("native") {
            for (method, receipt) in native {
                if let Value::Object(rmap) = receipt {
                    for field in ["artifact", "manifest", "page_provenance", "style"] {
                        if let Some(Value::String(s)) = rmap.get(field)
                            && s.contains('/')
                        {
                            entries.push((format!("$.native.{method}.{field}"), s.clone()));
                        }
                    }
                }
            }
        }
    }
    for (idx, img) in normalized_images(&run).iter().enumerate() {
        if let Some(s) = img.get("s3_key").and_then(Value::as_str)
            && s.contains('/')
        {
            entries.push((format!("$.images[{idx}].s3_key"), s.to_string()));
        }
    }

    if entries.is_empty() {
        return Err(ApiError::not_found(
            "No artifacts available for this process",
        ));
    }

    let ttl = state.config.artifact_url_ttl_seconds.max(1);
    let mut artifact_urls: Vec<Value> = Vec::with_capacity(entries.len());
    for (name, s3_key) in entries {
        let url = state.store.presign_get(&s3_key, ttl).await?;
        artifact_urls.push(json!({
            "name": name,
            "s3_key": s3_key,
            "url": url,
        }));
    }

    Ok(Json(json!({
        "process_id": raw_id,
        "expires_in": ttl,
        "artifact_urls": artifact_urls,
    })))
}

// --- 16. GET /api/v1/extract/{process_id}/logs ---

async fn get_extraction_logs(
    State(state): State<Arc<AppState>>,
    AxumPath(raw_id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    let run = lookup_artifact_run(&state, &raw_id, &headers, false).await?;
    let log_key = run
        .log_s3_key
        .as_deref()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::not_found("No audit log available for this process"))?;
    let ttl = state.config.artifact_url_ttl_seconds.max(1);
    let url = state.store.presign_get(log_key, ttl).await?;
    Ok(Json(json!({
        "log_url": url,
        "expires_in": ttl,
    })))
}
