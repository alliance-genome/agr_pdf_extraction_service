use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use pdfx_core::dto::{WorkerExtractRequest, WorkerExtractResponse};
use pdfx_core::sanitize::hash_process_id;
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::db::ClaimedJob;
use crate::state::AppState;
use crate::worker::WorkerError;

const EXTRACTED_IMAGE_S3_TAGS: &str = "pdfx-artifact-type=extracted-image&pdfx-retention=temporary";

fn capture_sentry_failure(process_id: &str, stage: &str, generation: i32) {
    sentry::with_scope(
        |scope| {
            scope.set_tag("pdfx.component", "api");
            scope.set_tag("pdfx.stage", stage);
            scope.set_tag("pdfx.process_hash", hash_process_id(process_id));
            scope.set_tag("pdfx.generation", generation.to_string());
        },
        || {
            sentry::capture_message("PDFX operational failure", sentry::Level::Error);
        },
    );
}

/// Spawn background loops:
/// 1. Worker readiness & health poller (gates `/api/v1/health` until GPU warmup succeeds).
/// 2. Advisory-locked stale job reaper (every 15s).
/// 3. Job claim + execute + generation-fenced publish loop.
pub fn spawn_background_loops(state: Arc<AppState>, mut shutdown_rx: watch::Receiver<bool>) {
    // Loop 1: Worker health poller
    {
        let st = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                match st.worker.health().await {
                    Ok(h) => {
                        let ready = h.ready && (h.cuda_available || st.config.allow_cpu_dev);
                        st.set_worker_ready(ready);
                        st.worker_busy.store(h.busy, Ordering::Release);
                        *st.last_worker_health.write().await = Some(h);
                    }
                    Err(err) => {
                        st.set_worker_ready(false);
                        st.worker_busy.store(false, Ordering::Release);
                        tracing::debug!(error = %err, "pdfx-worker health poll failed");
                    }
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(3)) => {}
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });
    }

    // Loop 2: Stale job reaper (advisory-locked in PG) + orphaned NVMe upload file reaper
    {
        let st = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        tokio::spawn(async move {
            let upload_ttl = Duration::from_secs(st.config.job_timeout_seconds.saturating_add(300));
            loop {
                let reaped_files = st.scratch.reap_stale_uploads(upload_ttl);
                if reaped_files > 0 {
                    tracing::info!(reaped_files, "Reaped orphaned local upload scratch files");
                }
                if let Ok(report) = st
                    .db
                    .reap_stale_jobs(
                        st.config.heartbeat_stale_seconds,
                        st.config.max_job_attempts,
                    )
                    .await
                    && (report.requeued > 0 || report.failed > 0 || report.cancelled > 0)
                {
                    tracing::warn!(
                        requeued = report.requeued,
                        failed = report.failed,
                        cancelled = report.cancelled,
                        "Reaped stale pdfx_v2_job rows"
                    );
                    if report.requeued > 0 {
                        st.work_notify.notify_one();
                    }
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(15)) => {}
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });
    }

    // Loop 3: Job scheduler / executor
    {
        let st = Arc::clone(&state);
        tokio::spawn(async move {
            loop {
                if *shutdown_rx.borrow() || !st.is_accepting() {
                    tracing::info!("Scheduler stopping job claims due to shutdown/drain");
                    break;
                }

                if !st.is_worker_ready() || st.is_worker_busy() {
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_secs(1)) => continue,
                        _ = shutdown_rx.changed() => break,
                    }
                }

                match st
                    .db
                    .claim_next_job(
                        &st.config.instance_id,
                        st.config.job_timeout_seconds,
                        st.config.max_job_attempts,
                    )
                    .await
                {
                    Ok(Some(job)) => {
                        execute_claimed_job(&st, job).await;
                    }
                    Ok(None) => {
                        tokio::select! {
                            _ = st.work_notify.notified() => {}
                            _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                            _ = shutdown_rx.changed() => {
                                if *shutdown_rx.borrow() {
                                    break;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::error!(error = %err, "Failed to claim next pdfx_v2_job");
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_secs(3)) => {}
                            _ = shutdown_rx.changed() => break,
                        }
                    }
                }
            }
        });
    }
}

pub async fn execute_claimed_job(state: &Arc<AppState>, job: ClaimedJob) {
    let process_id = job.process_id;
    let process_id_str = process_id.to_string();
    let generation = job.generation;

    state.local_active_jobs.fetch_add(1, Ordering::AcqRel);
    state.mark_work_activity();

    let _guard = ActiveJobGuard {
        state: Arc::clone(state),
    };

    tracing::info!(
        process_id = %process_id_str,
        generation,
        attempts = job.attempts,
        "Claimed pdfx_v2_job"
    );

    let job_dir = match state.scratch.create_job_dir("job", &process_id_str) {
        Ok(d) => d,
        Err(err) => {
            tracing::error!(process_id = %process_id_str, error = %err, "Failed to create job scratch dir");
            let _ = state
                .db
                .complete_job_failed(
                    process_id,
                    generation,
                    "scratch_unavailable",
                    &format!("Unable to allocate scratch directory: {err}"),
                    None,
                )
                .await;
            return;
        }
    };

    let input_pdf_path = job_dir.path().join("input.pdf");
    let cached_upload = state.scratch.upload_cache_path(&process_id_str);

    // Fast path: reuse local NVMe upload file if this host received the upload;
    // otherwise stream down from S3 durable queue prefix (Instance Refresh / failover).
    let have_local = if cached_upload.exists() {
        tokio::fs::rename(&cached_upload, &input_pdf_path)
            .await
            .is_ok()
            || tokio::fs::copy(&cached_upload, &input_pdf_path)
                .await
                .is_ok()
    } else {
        false
    };

    if !have_local {
        let _dl_hb = spawn_phase_heartbeat(
            Arc::clone(state),
            process_id,
            generation,
            "downloading",
            5,
        );
        if let Err(err) = state
            .store
            .download_to_file(&job.upload_s3_key, &input_pdf_path)
            .await
        {
            tracing::error!(process_id = %process_id_str, error = %err, "Failed to download queued PDF from S3");
            let _ = state
                .db
                .complete_job_failed(
                    process_id,
                    generation,
                    "upload_download_failed",
                    &format!("Failed to fetch queued PDF from S3: {err}"),
                    None,
                )
                .await;
            return;
        }
    }

    let output_dir = job_dir.path().join("out");
    if let Err(err) = tokio::fs::create_dir_all(&output_dir).await {
        let _ = state
            .db
            .complete_job_failed(
                process_id,
                generation,
                "scratch_unavailable",
                &format!("Unable to create output directory: {err}"),
                None,
            )
            .await;
        return;
    }

    let requested_methods: Vec<String> = job
        .options_json
        .get("methods")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_else(|| vec!["docling".to_string()]);
    let merge = job
        .options_json
        .get("merge")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let worker_req = WorkerExtractRequest {
        process_id: process_id_str.clone(),
        generation,
        input_pdf_path: input_pdf_path.to_string_lossy().to_string(),
        output_dir: output_dir.to_string_lossy().to_string(),
        extract_images: job.extract_images,
        reference_curie: job.reference_curie.clone(),
        mod_abbreviation: job.mod_abbreviation.clone(),
        source_pdf_md5: job.source_pdf_md5.clone(),
        requested_methods,
        merge,
    };

    // Run worker extraction concurrently with periodic DB heartbeat & cross-instance cancel watch.
    let worker_fut = state.worker.extract(&worker_req);
    tokio::pin!(worker_fut);

    let timeout = tokio::time::sleep(Duration::from_secs(state.config.job_timeout_seconds));
    tokio::pin!(timeout);

    let mut hb_interval = tokio::time::interval(Duration::from_secs(5));
    hb_interval.tick().await; // skip immediate tick

    let mut cancel_sent = false;
    let mut cancel_deadline: Option<tokio::time::Instant> = None;

    let worker_result: Result<WorkerExtractResponse, WorkerError> = loop {
        tokio::select! {
            res = &mut worker_fut => {
                break res;
            }
            _ = &mut timeout => {
                tracing::error!(process_id = %process_id_str, generation, "Job exceeded JOB_TIMEOUT_SECONDS; restarting worker");
                capture_sentry_failure(&process_id_str, "extraction", generation);
                state.set_worker_ready(false);
                let _ = state.worker.cancel(&process_id_str).await;
                let _ = state.worker.force_restart().await;
                let failed = state
                    .db
                    .complete_job_failed(
                        process_id,
                        generation,
                        "job_timeout",
                        "Extraction timed out",
                        None,
                    )
                    .await
                    .unwrap_or(false);
                let finalized = if failed {
                    true
                } else {
                    state
                        .db
                        .complete_job_cancelled(
                            process_id,
                            generation,
                            "Cancelled by user request",
                        )
                        .await
                        .unwrap_or(false)
                };
                if finalized {
                    let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
                }
                return;
            }
            _ = hb_interval.tick() => {
                let (stage, pct) = {
                    let h = state.last_worker_health.read().await;
                    match h.as_ref() {
                        Some(wh) if wh.active_process_id.as_deref() == Some(process_id_str.as_str()) => (
                            wh.active_stage.clone().unwrap_or_else(|| "extracting".into()),
                            wh.progress_percent.unwrap_or(25),
                        ),
                        _ => ("extracting".to_string(), 25),
                    }
                };

                match state.db.heartbeat_job(process_id, generation, &stage, pct).await {
                    Ok(true) => {
                        if !cancel_sent {
                            tracing::info!(process_id = %process_id_str, generation, "Cancel requested; signalling worker");
                            cancel_sent = true;
                            cancel_deadline = Some(
                                tokio::time::Instant::now()
                                    + Duration::from_secs(state.config.worker_cancel_grace_seconds),
                            );
                            let _ = state.worker.cancel(&process_id_str).await;
                        } else if let Some(deadline) = cancel_deadline
                            && tokio::time::Instant::now() >= deadline
                        {
                            tracing::warn!(process_id = %process_id_str, generation, "Worker ignored cancel past grace window; forcing restart");
                            state.set_worker_ready(false);
                            let _ = state.worker.force_restart().await;
                            let finalized = state
                                .db
                                .complete_job_cancelled(
                                    process_id,
                                    generation,
                                    "Cancelled by user request",
                                )
                                .await
                                .unwrap_or(false);
                            if finalized {
                                let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
                            }
                            return;
                        }
                    }
                    Ok(false) => {}
                    Err(err) => {
                        tracing::warn!(process_id = %process_id_str, error = %err, "Heartbeat DB error");
                    }
                }
            }
        }
    };

    if cancel_sent {
        let finalized = state
            .db
            .complete_job_cancelled(process_id, generation, "Cancelled by user request")
            .await
            .unwrap_or(false);
        if finalized {
            let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
        }
        return;
    }

    match worker_result {
        Ok(resp) => {
            let _pub_hb = spawn_phase_heartbeat(
                Arc::clone(state),
                process_id,
                generation,
                "publishing",
                95,
            );
            match publish_and_commit_success(state, &job, &output_dir, &resp).await {
                Ok(finalized) => {
                    if finalized {
                        let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
                    }
                }
                Err(err) => {
                    tracing::error!(process_id = %process_id_str, generation, error = %err, "Failed to publish artifacts to S3");
                    capture_sentry_failure(&process_id_str, "publication", generation);
                    let failed = state
                        .db
                        .complete_job_failed(
                            process_id,
                            generation,
                            "publication_failed",
                            &format!("Failed to publish extraction artifacts: {err}"),
                            None,
                        )
                        .await
                        .unwrap_or(false);
                    let finalized = if failed {
                        true
                    } else {
                        state
                            .db
                            .complete_job_cancelled(
                                process_id,
                                generation,
                                "Cancelled by user request",
                            )
                            .await
                            .unwrap_or(false)
                    };
                    if finalized {
                        let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
                    }
                }
            }
        }
        Err(WorkerError::Unavailable(err_msg)) => {
            // Transient worker crash, restart, or 409 busy: mark worker unready and release job
            // back to queue WITHOUT deleting the durable S3 upload or failing the job!
            tracing::warn!(
                process_id = %process_id_str,
                generation,
                error = %err_msg,
                "Worker unavailable during extraction; re-queueing job without failing"
            );
            state.set_worker_ready(false);
            let released = state
                .db
                .release_job_to_queue(process_id, generation)
                .await
                .unwrap_or(false);
            if !released {
                let cancelled = state
                    .db
                    .complete_job_cancelled(process_id, generation, "Cancelled by user request")
                    .await
                    .unwrap_or(false);
                if cancelled {
                    let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        Err(WorkerError::Cancelled) => {
            let finalized = state
                .db
                .complete_job_cancelled(process_id, generation, "Cancelled by user request")
                .await
                .unwrap_or(false);
            if finalized {
                let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
            }
        }
        Err(WorkerError::ExtractionFailed(err_msg)) => {
            // Try to upload run.ndjson if the worker wrote a safe regular file inside output_dir.
            let log_s3_key = if let Ok(ndjson_path) =
                resolve_safe_output_file(&output_dir, None, "run.ndjson")
            {
                let key = format!(
                    "{}/{}/v2-g{}/run.ndjson",
                    state.store.artifact_prefix(),
                    process_id_str,
                    generation
                );
                if state
                    .store
                    .put_artifact_file(&key, &ndjson_path, "application/x-ndjson", None)
                    .await
                    .is_ok()
                {
                    Some(key)
                } else {
                    None
                }
            } else {
                None
            };

            let failed = state
                .db
                .complete_job_failed(
                    process_id,
                    generation,
                    "extraction_failed",
                    &err_msg,
                    log_s3_key,
                )
                .await
                .unwrap_or(false);
            let finalized = if failed {
                capture_sentry_failure(&process_id_str, "extraction", generation);
                true
            } else {
                // Fast local cancel before 5s heartbeat: finalize cleanly as cancelled!
                state
                    .db
                    .complete_job_cancelled(
                        process_id,
                        generation,
                        "Cancelled by user request",
                    )
                    .await
                    .unwrap_or(false)
            };
            if finalized {
                let _ = state.store.delete_queue_object(&job.upload_s3_key).await;
            }
        }
    }
}

/// Validates that `filename` is a strict basename and that the resolved path inside `output_dir`
/// (optionally under `subdir`) is a regular non-symlink file whose canonical path stays within
/// `output_dir`. Never trusts worker-supplied absolute paths!
fn resolve_safe_output_file(
    output_dir: &Path,
    subdir: Option<&str>,
    filename: &str,
) -> anyhow::Result<PathBuf> {
    if filename.is_empty()
        || filename == "."
        || filename == ".."
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains('\0')
    {
        anyhow::bail!("Invalid artifact filename: {filename:?}");
    }

    let canon_root = std::fs::canonicalize(output_dir)
        .map_err(|e| anyhow::anyhow!("Failed to canonicalize output_dir: {e}"))?;

    let parent = match subdir {
        Some(sub) => {
            let sub_path = output_dir.join(sub);
            let sub_meta = std::fs::symlink_metadata(&sub_path)
                .map_err(|e| anyhow::anyhow!("Missing output subdir {sub}: {e}"))?;
            if sub_meta.file_type().is_symlink() || !sub_meta.file_type().is_dir() {
                anyhow::bail!("Output subdir {sub} is a symlink or not a directory");
            }
            sub_path
        }
        None => output_dir.to_path_buf(),
    };

    let candidate = parent.join(filename);
    let meta = std::fs::symlink_metadata(&candidate)
        .map_err(|e| anyhow::anyhow!("Missing artifact file {filename}: {e}"))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        anyhow::bail!("Artifact {filename} is a symlink or not a regular file");
    }

    let canon_file = std::fs::canonicalize(&candidate)
        .map_err(|e| anyhow::anyhow!("Failed to canonicalize artifact {filename}: {e}"))?;
    if !canon_file.starts_with(&canon_root) {
        anyhow::bail!("Artifact path escaped output directory");
    }

    Ok(canon_file)
}

struct PhaseHeartbeatGuard {
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for PhaseHeartbeatGuard {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn spawn_phase_heartbeat(
    state: Arc<AppState>,
    process_id: uuid::Uuid,
    generation: i32,
    stage: &'static str,
    percent: u8,
) -> PhaseHeartbeatGuard {
    let handle = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(5));
        interval.tick().await;
        loop {
            interval.tick().await;
            if let Err(err) = state
                .db
                .heartbeat_job(process_id, generation, stage, percent)
                .await
            {
                tracing::warn!(
                    process_id = %process_id,
                    stage,
                    error = %err,
                    "Phase heartbeat DB error"
                );
            }
        }
    });
    PhaseHeartbeatGuard { handle }
}

async fn publish_and_commit_success(
    state: &Arc<AppState>,
    job: &ClaimedJob,
    output_dir: &Path,
    resp: &WorkerExtractResponse,
) -> anyhow::Result<bool> {
    let base = format!(
        "{}/{}/v2-g{}",
        state.store.artifact_prefix(),
        job.process_id,
        job.generation
    );

    let docling_key = format!("{base}/docling.md");
    let merged_key = format!("{base}/merged.md");
    let page_prov_key = format!("{base}/page_provenance.json");
    let audit_key = format!("{base}/audit.json");
    let log_key = format!("{base}/run.ndjson");

    // Derive all artifact paths strictly inside our coordinator-owned `output_dir` (never trust worker paths).
    let docling_path = resolve_safe_output_file(output_dir, None, "docling.md")?;
    let merged_path = resolve_safe_output_file(output_dir, None, "merged.md")?;
    let page_prov_path = resolve_safe_output_file(output_dir, None, "page_provenance.json")?;
    let audit_path = resolve_safe_output_file(output_dir, None, "audit.json")?;
    let log_path = resolve_safe_output_file(output_dir, None, "run.ndjson")?;

    state
        .store
        .put_artifact_file(
            &docling_key,
            &docling_path,
            "text/markdown; charset=utf-8",
            None,
        )
        .await?;
    state
        .store
        .put_artifact_file(
            &merged_key,
            &merged_path,
            "text/markdown; charset=utf-8",
            None,
        )
        .await?;
    state
        .store
        .put_artifact_file(
            &page_prov_key,
            &page_prov_path,
            "application/json",
            None,
        )
        .await?;
    state
        .store
        .put_artifact_file(
            &audit_key,
            &audit_path,
            "application/json",
            None,
        )
        .await?;
    state
        .store
        .put_artifact_file(
            &log_key,
            &log_path,
            "application/x-ndjson",
            None,
        )
        .await?;

    // Upload extracted images (if any) under generation-scoped prefix with 7-day lifecycle tags.
    let mut image_entries: Vec<Value> = Vec::with_capacity(resp.images.len());
    for img in &resp.images {
        let safe_img_path = resolve_safe_output_file(output_dir, Some("images"), &img.filename)?;
        let img_key = format!("{base}/images/{}", img.filename);
        let content_type = if img.filename.to_ascii_lowercase().ends_with(".jpg")
            || img.filename.to_ascii_lowercase().ends_with(".jpeg")
        {
            "image/jpeg"
        } else {
            "image/png"
        };
        state
            .store
            .put_artifact_file(
                &img_key,
                &safe_img_path,
                content_type,
                Some(EXTRACTED_IMAGE_S3_TAGS),
            )
            .await?;

        let mut entry = Map::new();
        entry.insert("filename".into(), Value::String(img.filename.clone()));
        entry.insert("s3_key".into(), Value::String(img_key));
        entry.insert("size_bytes".into(), Value::from(img.size_bytes));
        entry.insert("page_index".into(), Value::from(img.page_index));
        entry.insert(
            "applied_rotation_deg".into(),
            Value::from(img.applied_rotation_deg),
        );
        entry.insert(
            "marker_image_type".into(),
            Value::String(img.marker_image_type.clone()),
        );
        entry.insert(
            "marker_image_index".into(),
            Value::from(img.marker_image_index),
        );
        if let Some(w) = img.image_width {
            entry.insert("image_width".into(), Value::from(w));
        }
        if let Some(h) = img.image_height {
            entry.insert("image_height".into(), Value::from(h));
        }
        if let Some(bbox) = &img.bbox {
            entry.insert("bbox".into(), json!(bbox));
        }
        if let Some(cap) = &img.caption_text {
            entry.insert("caption_text".into(), Value::String(cap.clone()));
        }
        if let Some(lbl) = &img.figure_label {
            entry.insert("figure_label".into(), Value::String(lbl.clone()));
        }
        if let Some(num) = &img.figure_number {
            entry.insert("figure_number".into(), Value::String(num.clone()));
        }
        image_entries.push(Value::Object(entry));
    }

    let artifacts_json = json!({
        "docling": docling_key,
        "merged": merged_key,
        "page_provenance": page_prov_key,
        "audit": audit_key,
        "images": image_entries,
    });

    let committed = state
        .db
        .complete_job_succeeded(
            job.process_id,
            job.generation,
            artifacts_json,
            Some(log_key),
            resp.consensus_metrics_json.clone(),
        )
        .await?;

    if !committed {
        // If cancel was requested during late completion before the next heartbeat, finalize as cancelled immediately.
        let cancelled = state
            .db
            .complete_job_cancelled(
                job.process_id,
                job.generation,
                "Cancelled by user request",
            )
            .await
            .unwrap_or(false);
        tracing::warn!(
            process_id = %job.process_id,
            generation = job.generation,
            finalized_cancelled = cancelled,
            "Fenced DB commit skipped (job was cancelled or superseded by newer generation)"
        );
        return Ok(cancelled);
    }

    tracing::info!(
        process_id = %job.process_id,
        generation = job.generation,
        elapsed_ms = resp.elapsed_ms,
        pages = resp.page_count,
        images = resp.images.len(),
        "Completed pdfx_v2_job"
    );

    Ok(true)
}

struct ActiveJobGuard {
    state: Arc<AppState>,
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        self.state.local_active_jobs.fetch_sub(1, Ordering::AcqRel);
        self.state.mark_work_activity();
    }
}
