use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::Ordering;

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use bytes::Bytes;
use chrono::Utc;
use http_body_util::BodyExt;
use pdfx_core::MAX_MULTIPART_BODY_BYTES;
use pdfx_core::config::AppConfig;
use pdfx_core::dto::{
    WorkerExtractRequest, WorkerExtractResponse, WorkerHealthResponse, WorkerImageOutput,
    validate_s3_artifact_key,
};
use serde_json::{Value, json};
use tower::ServiceExt;
use uuid::Uuid;

use crate::auth::CognitoAuth;
use crate::db::{CancelOutcome, ClaimedJob, Database, NewJobParams, QueueSummary, ReapReport, RunRecord};
use crate::error::ApiError;
use crate::routes::build_router;
use crate::s3::{ArtifactStore, DownloadedObject, MultipartSink};
use crate::scheduler::execute_claimed_job;
use crate::scratch::ScratchManager;
use crate::state::AppState;
use crate::worker::{WorkerClient, WorkerError};

// --- In-memory test doubles ---

#[derive(Default)]
struct MockDbState {
    runs: HashMap<Uuid, RunRecord>,
    jobs: HashMap<Uuid, MockJobRow>,
}

#[derive(Clone)]
struct MockJobRow {
    state: String,
    generation: i32,
    attempts: i32,
    claimed_by: Option<String>,
    cancel_requested: bool,
    upload_s3_key: String,
    options_json: Value,
}

struct MockDb {
    inner: Mutex<MockDbState>,
}

impl MockDb {
    fn new() -> Self {
        Self {
            inner: Mutex::new(MockDbState::default()),
        }
    }

    fn insert_raw_run(&self, run: RunRecord) {
        self.inner.lock().unwrap().runs.insert(run.process_id, run);
    }
}

#[async_trait]
impl Database for MockDb {
    async fn ping(&self) -> anyhow::Result<()> {
        Ok(())
    }

    async fn insert_new_job(&self, params: NewJobParams) -> anyhow::Result<()> {
        let mut g = self.inner.lock().unwrap();
        g.runs.insert(
            params.process_id,
            RunRecord {
                process_id: params.process_id,
                reference_curie: params.reference_curie,
                mod_abbreviation: params.mod_abbreviation,
                source_pdf_md5: Some(params.source_pdf_md5),
                extract_images: params.extract_images,
                review_images: params.review_images,
                db_status: "queued".into(),
                started_at: None,
                ended_at: None,
                error_code: None,
                error_message: None,
                artifacts_json: None,
                log_s3_key: None,
                consensus_metrics_json: None,
                llm_usage_json: None,
                llm_cost_usd: None,
                pipeline: Some(json!({ "stage": "queued", "state": "queued", "generation": 1 })),
                progress: Some(json!({ "stage": "queued", "display": "Job queued", "percent": 0 })),
            },
        );
        g.jobs.insert(
            params.process_id,
            MockJobRow {
                state: "queued".into(),
                generation: 1,
                attempts: 0,
                claimed_by: None,
                cancel_requested: false,
                upload_s3_key: params.upload_s3_key,
                options_json: params.options_json,
            },
        );
        Ok(())
    }

    async fn lookup_run(&self, process_id: Uuid) -> anyhow::Result<Option<RunRecord>> {
        Ok(self.inner.lock().unwrap().runs.get(&process_id).cloned())
    }

    async fn queue_summary(&self) -> anyhow::Result<QueueSummary> {
        let g = self.inner.lock().unwrap();
        let queued = g.jobs.values().filter(|j| j.state == "queued").count() as i64;
        let running = g.jobs.values().filter(|j| j.state == "running").count() as i64;
        Ok(QueueSummary {
            queued_count: queued,
            running_count: running,
            oldest_queued_age_seconds: 0.0,
        })
    }

    async fn claim_next_job(
        &self,
        instance_id: &str,
        _job_timeout_seconds: u64,
        max_attempts: i32,
    ) -> anyhow::Result<Option<ClaimedJob>> {
        let mut g = self.inner.lock().unwrap();
        let candidate = g
            .jobs
            .iter()
            .find(|(_, j)| j.state == "queued" && !j.cancel_requested && j.attempts < max_attempts)
            .map(|(id, _)| *id);
        let Some(pid) = candidate else {
            return Ok(None);
        };
        let job = g.jobs.get_mut(&pid).unwrap();
        job.state = "running".into();
        job.generation += 1;
        job.attempts += 1;
        job.claimed_by = Some(instance_id.to_string());
        let generation = job.generation;
        let attempts = job.attempts;
        let upload_s3_key = job.upload_s3_key.clone();
        let options_json = job.options_json.clone();

        let run = g.runs.get_mut(&pid).unwrap();
        run.db_status = "running".into();
        run.started_at = Some(Utc::now());

        Ok(Some(ClaimedJob {
            process_id: pid,
            generation,
            attempts,
            upload_s3_key,
            extract_images: run.extract_images,
            reference_curie: run.reference_curie.clone(),
            mod_abbreviation: run.mod_abbreviation.clone(),
            source_pdf_md5: run.source_pdf_md5.clone().unwrap_or_default(),
            options_json,
        }))
    }

    async fn heartbeat_job(
        &self,
        process_id: Uuid,
        generation: i32,
        _stage: &str,
        _progress_percent: u8,
    ) -> anyhow::Result<bool> {
        let g = self.inner.lock().unwrap();
        Ok(g.jobs
            .get(&process_id)
            .map(|j| j.generation != generation || j.state != "running" || j.cancel_requested)
            .unwrap_or(true))
    }

    async fn complete_job_succeeded(
        &self,
        process_id: Uuid,
        generation: i32,
        artifacts_json: Value,
        log_s3_key: Option<String>,
        consensus_metrics_json: Value,
    ) -> anyhow::Result<bool> {
        let mut g = self.inner.lock().unwrap();
        let Some(job) = g.jobs.get_mut(&process_id) else {
            return Ok(false);
        };
        if job.generation != generation || job.state != "running" || job.cancel_requested {
            return Ok(false);
        }
        job.state = "succeeded".into();
        if let Some(run) = g.runs.get_mut(&process_id) {
            run.db_status = "succeeded".into();
            run.ended_at = Some(Utc::now());
            run.artifacts_json = Some(artifacts_json);
            run.log_s3_key = log_s3_key;
            run.consensus_metrics_json = Some(consensus_metrics_json);
            run.llm_cost_usd = Some(0.0);
        }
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
        let mut g = self.inner.lock().unwrap();
        let Some(job) = g.jobs.get_mut(&process_id) else {
            return Ok(false);
        };
        if job.generation != generation || job.state != "running" || job.cancel_requested {
            return Ok(false);
        }
        job.state = "failed".into();
        if let Some(run) = g.runs.get_mut(&process_id) {
            run.db_status = "failed".into();
            run.ended_at = Some(Utc::now());
            run.error_code = Some(error_code.into());
            run.error_message = Some(error_message.into());
            if log_s3_key.is_some() {
                run.log_s3_key = log_s3_key;
            }
        }
        Ok(true)
    }

    async fn complete_job_cancelled(
        &self,
        process_id: Uuid,
        generation: i32,
        reason: &str,
    ) -> anyhow::Result<bool> {
        let mut g = self.inner.lock().unwrap();
        let Some(job) = g.jobs.get_mut(&process_id) else {
            return Ok(false);
        };
        if job.generation != generation || job.state != "running" || !job.cancel_requested {
            return Ok(false);
        }
        job.state = "cancelled".into();
        if let Some(run) = g.runs.get_mut(&process_id) {
            run.db_status = "cancelled".into();
            run.ended_at = Some(Utc::now());
            run.error_code = Some("cancelled".into());
            run.error_message = Some(reason.into());
        }
        Ok(true)
    }

    async fn release_job_to_queue(
        &self,
        process_id: Uuid,
        generation: i32,
        refund_attempt: bool,
    ) -> anyhow::Result<bool> {
        let mut g = self.inner.lock().unwrap();
        let Some(job) = g.jobs.get_mut(&process_id) else {
            return Ok(false);
        };
        if job.generation != generation || job.state != "running" || job.cancel_requested {
            return Ok(false);
        }
        job.state = "queued".into();
        job.generation += 1;
        if refund_attempt {
            job.attempts = (job.attempts - 1).max(0);
        }
        job.claimed_by = None;
        if let Some(run) = g.runs.get_mut(&process_id) {
            run.db_status = "queued".into();
        }
        Ok(true)
    }

    async fn request_cancel(&self, process_id: Uuid, reason: &str) -> anyhow::Result<CancelOutcome> {
        let mut g = self.inner.lock().unwrap();
        let Some(run_status) = g.runs.get(&process_id).map(|r| r.db_status.clone()) else {
            return Ok(CancelOutcome::NotFound);
        };
        if pdfx_core::dto::is_terminal_db_status(&run_status) {
            return Ok(CancelOutcome::AlreadyTerminal {
                public_status: pdfx_core::dto::map_public_status(&run_status),
            });
        }
        if let Some(job) = g.jobs.get_mut(&process_id) {
            if job.state == "queued" {
                job.state = "cancelled".into();
                job.cancel_requested = true;
                if let Some(r) = g.runs.get_mut(&process_id) {
                    r.db_status = "cancelled".into();
                    r.error_code = Some("cancelled".into());
                    r.error_message = Some(reason.into());
                }
                return Ok(CancelOutcome::CancelledImmediately);
            } else if job.state == "running" {
                job.cancel_requested = true;
                return Ok(CancelOutcome::CancelRequested {
                    claimed_by: job.claimed_by.clone(),
                });
            }
        }
        Ok(CancelOutcome::CancelledImmediately)
    }

    async fn reap_stale_jobs(&self, _stale: u64, _max: i32) -> anyhow::Result<ReapReport> {
        Ok(ReapReport::default())
    }
}

type MockObjectMap = Arc<Mutex<HashMap<String, (Vec<u8>, String)>>>;

struct MockStore {
    objects: MockObjectMap,
    object_tags: Arc<Mutex<HashMap<String, String>>>,
    aborted_uploads: Arc<Mutex<Vec<String>>>,
}

impl MockStore {
    fn new() -> Self {
        Self {
            objects: Arc::new(Mutex::new(HashMap::new())),
            object_tags: Arc::new(Mutex::new(HashMap::new())),
            aborted_uploads: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

struct MockSink {
    key: String,
    buf: Vec<u8>,
    objects: MockObjectMap,
    aborted: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl MultipartSink for MockSink {
    async fn write_chunk(&mut self, chunk: &[u8]) -> anyhow::Result<()> {
        self.buf.extend_from_slice(chunk);
        Ok(())
    }

    async fn complete(self: Box<Self>) -> anyhow::Result<()> {
        self.objects
            .lock()
            .unwrap()
            .insert(self.key, (self.buf, "application/pdf".into()));
        Ok(())
    }

    async fn abort(self: Box<Self>) {
        self.aborted.lock().unwrap().push(self.key);
    }
}

#[async_trait]
impl ArtifactStore for MockStore {
    fn configured(&self) -> bool {
        true
    }
    fn artifact_prefix(&self) -> &str {
        "pdfx/audit"
    }
    fn queue_prefix(&self) -> &str {
        "pdfx-proxy-queue/payloads/v2"
    }

    async fn begin_upload_stream(&self, key: &str) -> anyhow::Result<Box<dyn MultipartSink>> {
        Ok(Box::new(MockSink {
            key: key.to_string(),
            buf: Vec::new(),
            objects: Arc::clone(&self.objects),
            aborted: Arc::clone(&self.aborted_uploads),
        }))
    }

    async fn download_to_file(&self, key: &str, dest: &Path) -> anyhow::Result<()> {
        let data = self
            .objects
            .lock()
            .unwrap()
            .get(key)
            .map(|(b, _)| b.clone())
            .ok_or_else(|| anyhow::anyhow!("missing s3 object {key}"))?;
        tokio::fs::write(dest, data).await?;
        Ok(())
    }

    async fn put_artifact_file(
        &self,
        key: &str,
        src: &Path,
        content_type: &str,
        tagging: Option<&str>,
    ) -> anyhow::Result<()> {
        let data = tokio::fs::read(src).await?;
        self.objects
            .lock()
            .unwrap()
            .insert(key.to_string(), (data, content_type.to_string()));
        if let Some(tags) = tagging {
            self.object_tags
                .lock()
                .unwrap()
                .insert(key.to_string(), tags.to_string());
        }
        Ok(())
    }

    async fn get_object_stream(&self, key: &str) -> Result<DownloadedObject, ApiError> {
        validate_s3_artifact_key(key, self.artifact_prefix())
            .map_err(ApiError::service_unavailable)?;
        let (bytes, ct) = self
            .objects
            .lock()
            .unwrap()
            .get(key)
            .cloned()
            .ok_or_else(|| ApiError::not_found("Stored artifact not found"))?;
        let len = bytes.len() as i64;
        let stream = futures_util::stream::once(async move { Ok(Bytes::from(bytes)) });
        Ok(DownloadedObject {
            stream: Box::pin(stream),
            content_length: Some(len),
            content_type: ct,
            content_disposition: None,
        })
    }

    async fn presign_get(&self, key: &str, ttl_seconds: u64) -> Result<String, ApiError> {
        validate_s3_artifact_key(key, self.artifact_prefix())
            .map_err(ApiError::service_unavailable)?;
        Ok(format!("https://s3.mock.local/{key}?expires={ttl_seconds}"))
    }

    async fn delete_queue_object(&self, key: &str) -> anyhow::Result<()> {
        self.objects.lock().unwrap().remove(key);
        Ok(())
    }
}

struct MockWorker;

#[async_trait]
impl WorkerClient for MockWorker {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse> {
        Ok(WorkerHealthResponse {
            status: "ok".into(),
            ready: true,
            busy: false,
            cuda_available: true,
            device_name: Some("Tesla T4".into()),
            active_process_id: None,
            active_stage: None,
            progress_percent: None,
            rss_mb: Some(1200.0),
        })
    }

    async fn extract(&self, req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError> {
        let out = Path::new(&req.output_dir);
        let docling = out.join("docling.md");
        let merged = out.join("merged.md");
        let prov = out.join("page_provenance.json");
        let audit = out.join("audit.json");
        let ndjson = out.join("run.ndjson");

        std::fs::write(&docling, "# Sample Title\n\n*Drosophila melanogaster* gene *dpp*.\n")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(&merged, "# Sample Title\n\n*Drosophila melanogaster* gene *dpp*.\n")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(&prov, r#"{"schema_version":"merged-page-provenance-v1","page_ranges":[]}"#)
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(&audit, r#"{"engine":"docling-2.156","llm_cost_usd":0}"#)
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(&ndjson, "{\"event\":\"done\"}\n")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;

        let mut images = Vec::new();
        if req.extract_images {
            let images_dir = out.join("images");
            std::fs::create_dir_all(&images_dir)
                .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
            let img_path = images_dir.join("_page_0_Figure_0.png");
            std::fs::write(&img_path, b"\x89PNG\r\n\x1a\nFAKEPNG")
                .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
            images.push(WorkerImageOutput {
                filename: "_page_0_Figure_0.png".into(),
                local_path: img_path.to_string_lossy().to_string(),
                size_bytes: 15,
                page_index: 0,
                applied_rotation_deg: 0,
                image_width: Some(640),
                image_height: Some(480),
                bbox: Some(vec![10.0, 20.0, 300.0, 400.0]),
                caption_text: Some("Figure 1. Expression".into()),
                figure_label: Some("Figure 1".into()),
                figure_number: Some("1".into()),
                marker_image_type: "Figure".into(),
                marker_image_index: 0,
            });
        }

        Ok(WorkerExtractResponse {
            status: "succeeded".into(),
            docling_md_path: docling.to_string_lossy().to_string(),
            merged_md_path: merged.to_string_lossy().to_string(),
            page_provenance_path: prov.to_string_lossy().to_string(),
            audit_json_path: audit.to_string_lossy().to_string(),
            run_ndjson_path: ndjson.to_string_lossy().to_string(),
            images,
            consensus_metrics_json: json!({
                "mode": "docling_v2_single_extractor",
                "page_count": 1,
                "is_scanned": false,
            }),
            page_count: 1,
            is_scanned: false,
            rotated_pages: vec![],
            elapsed_ms: 42.0,
        })
    }

    async fn cancel(&self, _process_id: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn force_restart(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

fn test_harness(auth_disabled: bool, max_queued: i64) -> (Arc<AppState>, Arc<MockDb>, Arc<MockStore>, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = AppConfig::from_env().unwrap();
    cfg.auth_disabled = auth_disabled;
    cfg.max_queued_jobs = max_queued;
    cfg.min_free_scratch_bytes = 1024;
    cfg.scratch_dir = tmp.path().to_path_buf();
    cfg.instance_id = "i-test-host-a".into();
    cfg.cognito_region = "us-east-1".into();
    cfg.cognito_user_pool_id = "us-east-1_testpool".into();
    cfg.cognito_required_scope = "pdfx/extract".into();

    let db = Arc::new(MockDb::new());
    let store = Arc::new(MockStore::new());
    let auth = Arc::new(CognitoAuth::from_config(&cfg));
    let scratch = Arc::new(ScratchManager::new(cfg.scratch_dir.clone(), cfg.min_free_scratch_bytes).unwrap());
    let worker = Arc::new(MockWorker);

    let state = AppState::new(cfg, auth, db.clone(), store.clone(), worker, scratch);
    (state, db, store, tmp)
}

fn multipart_pdf_body(boundary: &str, file_bytes: &[u8], fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{k}\"\r\n\r\n").as_bytes());
        body.extend_from_slice(v.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(b"Content-Disposition: form-data; name=\"file\"; filename=\"paper.pdf\"\r\n");
    body.extend_from_slice(b"Content-Type: application/pdf\r\n\r\n");
    body.extend_from_slice(file_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

async fn json_body(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn health_gates_on_worker_warmup_and_matches_ai_curation_contract() {
    let (state, _, _, _tmp) = test_harness(true, 50);
    let app = build_router(Arc::clone(&state));

    // 1. Live probe is 200 even before warmup
    let live = app
        .clone()
        .oneshot(Request::builder().uri("/api/v1/health/live").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(live.status(), StatusCode::OK);

    // 2. /health returns 503 until worker completes GPU warmup
    let cold = app
        .clone()
        .oneshot(Request::builder().uri("/api/v1/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(cold.status(), StatusCode::SERVICE_UNAVAILABLE);

    // 3. Once warm, /health returns 200 with agr_ai_curation required fields
    state.set_worker_ready(true);
    let warm = app
        .clone()
        .oneshot(Request::builder().uri("/api/v1/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(warm.status(), StatusCode::OK);
    let body = json_body(warm).await;
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["ec2"], "ready");
    assert_eq!(body["state"], "ready");

    // 4. Unexposed legacy endpoints must 404
    for path in ["/api/v1/config", "/api/v1/extractions"] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "path {path} must not be exposed");
    }
}

#[tokio::test]
async fn auth_guard_rejects_missing_header_and_deep_health_verifies_it() {
    let (state, _, _, _tmp) = test_harness(false, 50);
    state.set_worker_ready(true);
    let app = build_router(state);

    let unauth = app
        .clone()
        .oneshot(Request::builder().uri("/api/v1/status").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let fake_id = Uuid::new_v4();
    for protected_uri in [
        format!("/api/v1/extract/{fake_id}"),
        format!("/api/v1/extract/{fake_id}/download/merged"),
        format!("/api/v1/extract/{fake_id}/images"),
        format!("/api/v1/extract/{fake_id}/images/urls"),
        format!("/api/v1/extract/{fake_id}/images/fig.png"),
        format!("/api/v1/extract/{fake_id}/artifacts"),
        format!("/api/v1/extract/{fake_id}/artifacts/urls"),
        format!("/api/v1/extract/{fake_id}/logs"),
    ] {
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(&protected_uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::UNAUTHORIZED,
            "endpoint {protected_uri} must require authentication"
        );
    }

    let deep = app
        .oneshot(Request::builder().uri("/api/v1/health/deep").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(deep.status(), StatusCode::OK);
    let body = json_body(deep).await;
    assert_eq!(body["status"], "healthy");
    assert_eq!(body["proxy_auth_valid"], true);
    assert_eq!(body["auth_check_mode"], "guard_rejects_missing_header");
}

#[tokio::test]
async fn pre_body_413_and_429_and_bad_pdf_magic_abort_s3_upload() {
    let (state, _db, store, _tmp) = test_harness(true, 0); // max_queued_jobs = 0 -> immediate 429
    state.set_worker_ready(true);
    let app = build_router(Arc::clone(&state));

    // Oversized Content-Length -> pre-body 413 with Connection: close
    let too_big = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BOUND")
                .header(header::CONTENT_LENGTH, (MAX_MULTIPART_BODY_BYTES + 1).to_string())
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(too_big.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(too_big.headers().get("connection").unwrap(), "close");

    // Queue full -> 429 with Retry-After and Connection: close
    let full = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BOUND")
                .header(header::CONTENT_LENGTH, "100")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(full.headers().get(header::RETRY_AFTER).unwrap(), "30");
    assert_eq!(full.headers().get("connection").unwrap(), "close");

    // Non-PDF file -> 400 and S3 multipart upload aborted
    let (state2, _, store2, _tmp2) = test_harness(true, 50);
    state2.set_worker_ready(true);
    let app2 = build_router(state2);
    let body = multipart_pdf_body("BOUND", b"NOT A PDF AT ALL", &[("methods", "grobid,marker")]);
    let bad = app2
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BOUND")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    assert_eq!(store2.aborted_uploads.lock().unwrap().len(), 1);
    assert!(store.objects.lock().unwrap().is_empty());
}

#[tokio::test]
async fn end_to_end_ai_curation_submission_execution_downloads_and_images() {
    let (state, db, store, _tmp) = test_harness(true, 50);
    state.set_worker_ready(true);
    let app = build_router(Arc::clone(&state));

    // Submit with exact agr_ai_curation default: methods="grobid,marker", merge="true", extract_images="true"
    let body = multipart_pdf_body(
        "BOUND123",
        b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF\n",
        &[
            ("methods", "grobid,marker"),
            ("merge", "true"),
            ("extract_images", "true"),
            ("reference_curie", "AGR:AGR-Reference-0001"),
            ("mod_abbreviation", "FB"),
        ],
    );
    let submit = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BOUND123")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(submit.status(), StatusCode::ACCEPTED);
    let sub_json = json_body(submit).await;
    let pid = sub_json["process_id"].as_str().unwrap().to_string();
    assert_eq!(sub_json["status"], "queued");

    // Claim & run job via scheduler
    let claimed = db.claim_next_job("i-test-host-a", 600, 2).await.unwrap().unwrap();
    assert_eq!(claimed.generation, 2);
    execute_claimed_job(&state, claimed).await;

    // Upload queue object should be cleaned up after completion!
    assert!(
        !store
            .objects
            .lock()
            .unwrap()
            .contains_key(&format!("pdfx-proxy-queue/payloads/v2/{pid}.pdf"))
    );

    // Poll GET /api/v1/extract/{id}
    let st = app
        .clone()
        .oneshot(Request::builder().uri(format!("/api/v1/extract/{pid}")).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(st.status(), StatusCode::OK);
    let st_json = json_body(st).await;
    assert_eq!(st_json["status"], "complete");
    assert_eq!(st_json["reference_curie"], "AGR:AGR-Reference-0001");
    assert_eq!(st_json["mod_abbreviation"], "FB");
    assert_eq!(st_json["available_extractors"], json!(["docling"]));
    assert_eq!(st_json["image_count"], 1);
    assert_eq!(st_json["llm_cost_usd"], 0.0);

    // Download merged markdown & page provenance
    let md_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{pid}/download/merged"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(md_resp.status(), StatusCode::OK);
    let md_bytes = md_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(std::str::from_utf8(&md_bytes).unwrap().contains("*Drosophila melanogaster*"));

    let prov_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{pid}/download/page_provenance"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(prov_resp.status(), StatusCode::OK);

    // Images list + presigned URLs + binary download
    let imgs_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{pid}/images"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(imgs_resp.status(), StatusCode::OK);
    let imgs_json = json_body(imgs_resp).await;
    assert_eq!(imgs_json["source"], "s3");
    assert_eq!(imgs_json["images"][0]["page_index"], 0);
    assert_eq!(imgs_json["images"][0]["is_likely_figure"], true);

    let img_urls = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{pid}/images/urls"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(img_urls.status(), StatusCode::OK);
    let urls_json = json_body(img_urls).await;
    assert!(urls_json["manifest_ttl_seconds"].as_u64().unwrap() > 0);
    assert!(urls_json["image_retention_ttl_seconds"].as_u64().unwrap() > 0);
    assert!(urls_json["images"][0]["url"].as_str().unwrap().contains("v2-g2/images/_page_0_Figure_0.png"));
    assert_eq!(urls_json["images"][0]["applied_rotation_deg"], 0);

    // Extracted image MUST carry 7-day lifecycle expiration S3 tags!
    let img_key = format!("pdfx/audit/{pid}/v2-g2/images/_page_0_Figure_0.png");
    assert_eq!(
        store.object_tags.lock().unwrap().get(&img_key).map(String::as_str),
        Some("pdfx-artifact-type=extracted-image&pdfx-retention=temporary")
    );

    let img_bin = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{pid}/images/_page_0_Figure_0.png"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(img_bin.status(), StatusCode::OK);

    // Logs returns JSON {log_url, expires_in}
    let logs = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{pid}/logs"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(logs.status(), StatusCode::OK);
    let logs_json = json_body(logs).await;
    assert!(logs_json["log_url"].as_str().unwrap().contains("run.ndjson"));
    assert!(logs_json["expires_in"].as_u64().unwrap() > 0);

    // Cancelling a completed job returns 409 Conflict
    let cancel = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/extract/{pid}/cancel"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel.status(), StatusCode::CONFLICT);
}

#[tokio::test]
async fn cancel_queued_job_returns_202_and_historical_v1_rows_preserve_fields() {
    let (state, db, _store, _tmp) = test_harness(true, 50);
    state.set_worker_ready(true);
    let app = build_router(state);

    // Submit queued job and cancel immediately -> 202
    let body = multipart_pdf_body("B1", b"%PDF-1.4\n%%EOF\n", &[("methods", "docling")]);
    let sub = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=B1")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let pid = json_body(sub).await["process_id"].as_str().unwrap().to_string();

    let cancel = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/extract/{pid}/cancel"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"reason":"User cancelled"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel.status(), StatusCode::ACCEPTED);
    assert_eq!(json_body(cancel).await["status"], "cancelled");

    // Historical v1 row: preserves real llm_cost_usd & missing merge receipt -> 500
    let hist_id = Uuid::new_v4();
    db.insert_raw_run(RunRecord {
        process_id: hist_id,
        reference_curie: Some("AGR:v1".into()),
        mod_abbreviation: Some("WB".into()),
        source_pdf_md5: Some("deadbeef".into()),
        extract_images: false,
        review_images: false,
        db_status: "succeeded".into(),
        started_at: Some(Utc::now()),
        ended_at: Some(Utc::now()),
        error_code: None,
        error_message: None,
        artifacts_json: Some(json!({ "grobid": "pdfx/audit/../escape.md" })),
        log_s3_key: None,
        consensus_metrics_json: Some(json!({ "agreement": 0.9 })),
        llm_usage_json: Some(json!({ "tokens": 1234 })),
        llm_cost_usd: Some(0.0425),
        pipeline: None,
        progress: None,
    });

    let hist_st = app
        .clone()
        .oneshot(Request::builder().uri(format!("/api/v1/extract/{hist_id}")).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let hj = json_body(hist_st).await;
    assert_eq!(hj["llm_cost_usd"], 0.0425);
    assert_eq!(hj["status"], "complete");

    // Traversal S3 key must fail closed with 503
    let bad_key = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{hist_id}/download/grobid"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_key.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Completed merge with consensus_metrics_json but missing merged receipt -> 500
    let missing_merged = app
        .oneshot(
            Request::builder()
                .uri(format!("/api/v1/extract/{hist_id}/download/merged"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_merged.status(), StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn pg_options_and_cancel_empty_json_and_unauth_extract_order() {
    // 1. PgConnectOptions must NOT double-wrap `-c options=-c ...`
    let mut cfg = AppConfig::from_env().unwrap();
    cfg.database_url = "postgresql://localhost:5432/pdfx".into();
    cfg.db_statement_timeout_ms = 5000;
    cfg.rds_ca_bundle_path = None;
    let pg_opts = crate::db::build_pg_connect_options(&cfg).unwrap();
    assert_eq!(pg_opts.get_options(), Some("-c statement_timeout=5000"));

    // 2. Unauthenticated non-multipart POST /extract returns 401 (never 400)
    let (auth_state, _, _, _tmp0) = test_harness(false, 50);
    auth_state.set_worker_ready(true);
    let auth_app = build_router(auth_state);
    let unauth_extract = auth_app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth_extract.status(), StatusCode::UNAUTHORIZED);

    // 3. POST /cancel with uppercase UUID + Content-Type: application/json + empty body succeeds (202)
    let (state, _, store, _tmp) = test_harness(true, 50);
    state.set_worker_ready(true);
    let app = build_router(state);
    let body = multipart_pdf_body("B2", b"%PDF-1.4\n%%EOF\n", &[("methods", "docling")]);
    let sub = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=B2")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let pid = json_body(sub).await["process_id"].as_str().unwrap().to_string();
    let upper_pid = pid.to_ascii_uppercase();

    let cancel = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/extract/{upper_pid}/cancel"))
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel.status(), StatusCode::ACCEPTED);
    assert!(
        !store
            .objects
            .lock()
            .unwrap()
            .contains_key(&format!("pdfx-proxy-queue/payloads/v2/{pid}.pdf"))
    );

    // 4. Oversized form field AFTER file upload must fail 400 AND delete orphaned S3 upload
    let big_field = "x".repeat(5000);
    let mut bad_body = Vec::new();
    bad_body.extend_from_slice(b"--B3\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.pdf\"\r\nContent-Type: application/pdf\r\n\r\n%PDF-1.7\n%%EOF\n\r\n");
    bad_body.extend_from_slice(b"--B3\r\nContent-Disposition: form-data; name=\"reference_curie\"\r\n\r\n");
    bad_body.extend_from_slice(big_field.as_bytes());
    bad_body.extend_from_slice(b"\r\n--B3--\r\n");

    let bad_resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=B3")
                .body(Body::from(bad_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);
    assert!(store.objects.lock().unwrap().is_empty());
}

struct UnavailableWorker;

#[async_trait]
impl WorkerClient for UnavailableWorker {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse> {
        anyhow::bail!("worker down")
    }
    async fn extract(&self, _req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError> {
        Err(WorkerError::BusyOrUnready("worker warming up (503)".into()))
    }
    async fn cancel(&self, _process_id: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn force_restart(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

struct CrashingWorker;

#[async_trait]
impl WorkerClient for CrashingWorker {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse> {
        anyhow::bail!("worker crashed")
    }
    async fn extract(&self, _req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError> {
        Err(WorkerError::Crashed("OOM killed mid-extraction".into()))
    }
    async fn cancel(&self, _process_id: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn force_restart(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

struct SymlinkAttackWorker {
    secret_path: std::path::PathBuf,
}

#[async_trait]
impl WorkerClient for SymlinkAttackWorker {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse> {
        MockWorker.health().await
    }
    async fn extract(&self, req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError> {
        let out = Path::new(&req.output_dir);
        #[cfg(unix)]
        std::os::unix::fs::symlink(&self.secret_path, out.join("docling.md"))
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(out.join("merged.md"), "# Title\n")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(out.join("page_provenance.json"), "{}")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(out.join("audit.json"), "{}")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        std::fs::write(out.join("run.ndjson"), "{}\n")
            .map_err(|e| WorkerError::ExtractionFailed(e.to_string()))?;
        Ok(WorkerExtractResponse {
            status: "succeeded".into(),
            docling_md_path: self.secret_path.to_string_lossy().to_string(),
            merged_md_path: out.join("merged.md").to_string_lossy().to_string(),
            page_provenance_path: out.join("page_provenance.json").to_string_lossy().to_string(),
            audit_json_path: out.join("audit.json").to_string_lossy().to_string(),
            run_ndjson_path: out.join("run.ndjson").to_string_lossy().to_string(),
            images: vec![],
            consensus_metrics_json: json!({}),
            page_count: 1,
            is_scanned: false,
            rotated_pages: vec![],
            elapsed_ms: 5.0,
        })
    }
    async fn cancel(&self, _process_id: &str) -> anyhow::Result<()> {
        Ok(())
    }
    async fn force_restart(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn worker_unavailable_requeues_without_deleting_s3_and_fenced_commit_keeps_upload() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = AppConfig::from_env().unwrap();
    cfg.auth_disabled = true;
    cfg.min_free_scratch_bytes = 1024;
    cfg.scratch_dir = tmp.path().to_path_buf();
    cfg.instance_id = "i-test-host-a".into();

    let db = Arc::new(MockDb::new());
    let store = Arc::new(MockStore::new());
    let auth = Arc::new(CognitoAuth::from_config(&cfg));
    let scratch = Arc::new(ScratchManager::new(cfg.scratch_dir.clone(), cfg.min_free_scratch_bytes).unwrap());
    let worker = Arc::new(UnavailableWorker);

    let state = AppState::new(cfg.clone(), auth.clone(), db.clone(), store.clone(), worker, scratch.clone());
    state.set_worker_ready(true);
    let app = build_router(Arc::clone(&state));

    let body = multipart_pdf_body("BU1", b"%PDF-1.7\n%%EOF\n", &[("methods", "docling")]);
    let sub = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BU1")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let sub_json = json_body(sub).await;
    assert_eq!(sub_json["progress"]["stage_display"], "Job queued");
    let pid_str = sub_json["process_id"].as_str().unwrap().to_string();
    let pid = Uuid::parse_str(&pid_str).unwrap();
    let upload_key = format!("pdfx-proxy-queue/payloads/v2/{pid_str}.pdf");

    // Claim and hit WorkerError::Unavailable -> must re-queue, keep S3 upload, and mark worker unready!
    let claimed = db.claim_next_job("i-test-host-a", 600, 2).await.unwrap().unwrap();
    execute_claimed_job(&state, claimed).await;

    assert!(!state.is_worker_ready());
    assert!(store.objects.lock().unwrap().contains_key(&upload_key));
    let run = db.lookup_run(pid).await.unwrap().unwrap();
    assert_eq!(run.db_status, "queued");

    // Established host brief recovery -> /api/v1/health returns 200 degraded (not 503)!
    let recovering = app
        .clone()
        .oneshot(Request::builder().uri("/api/v1/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(recovering.status(), StatusCode::OK);
    let rec_json = json_body(recovering).await;
    assert_eq!(rec_json["status"], "degraded");
    assert_eq!(rec_json["reason"], "worker_recovering");

    // Fenced generation: claim again, bump generation in DB to simulate reaper takeover, then run stale generation -> S3 upload MUST remain!
    let mut stale_claim = db.claim_next_job("i-test-host-a", 600, 2).await.unwrap().unwrap();
    stale_claim.generation -= 1; // stale generation!
    let ok_state = AppState::new(cfg, auth, db.clone(), store.clone(), Arc::new(MockWorker), scratch);
    execute_claimed_job(&ok_state, stale_claim).await;
    assert!(store.objects.lock().unwrap().contains_key(&upload_key));
}

#[tokio::test]
async fn symlink_escape_from_worker_is_rejected_before_s3_upload() {
    let tmp = tempfile::tempdir().unwrap();
    let secret_file = tmp.path().join("fake-secret-env");
    std::fs::write(&secret_file, "DATABASE_URL=secret_do_not_leak\n").unwrap();

    let mut cfg = AppConfig::from_env().unwrap();
    cfg.auth_disabled = true;
    cfg.min_free_scratch_bytes = 1024;
    cfg.scratch_dir = tmp.path().join("scratch");
    cfg.instance_id = "i-test-host-a".into();

    let db = Arc::new(MockDb::new());
    let store = Arc::new(MockStore::new());
    let auth = Arc::new(CognitoAuth::from_config(&cfg));
    let scratch = Arc::new(ScratchManager::new(cfg.scratch_dir.clone(), cfg.min_free_scratch_bytes).unwrap());
    let worker = Arc::new(SymlinkAttackWorker { secret_path: secret_file });

    let state = AppState::new(cfg, auth, db.clone(), store.clone(), worker, scratch);
    state.set_worker_ready(true);
    let app = build_router(Arc::clone(&state));

    let body = multipart_pdf_body("BS1", b"%PDF-1.7\n%%EOF\n", &[("methods", "docling")]);
    let sub = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=BS1")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let pid_str = json_body(sub).await["process_id"].as_str().unwrap().to_string();
    let pid = Uuid::parse_str(&pid_str).unwrap();

    let claimed = db.claim_next_job("i-test-host-a", 600, 2).await.unwrap().unwrap();
    execute_claimed_job(&state, claimed).await;

    // Must fail publication and NEVER upload the symlinked secret file to S3!
    let run = db.lookup_run(pid).await.unwrap().unwrap();
    assert_eq!(run.db_status, "failed");
    assert_eq!(run.error_code.as_deref(), Some("publication_failed"));
    assert!(
        store
            .objects
            .lock()
            .unwrap()
            .keys()
            .all(|k| !k.ends_with("/docling.md"))
    );
}

struct BarrierWorker {
    barrier: Arc<tokio::sync::Barrier>,
    cancelled_ids: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl WorkerClient for BarrierWorker {
    async fn health(&self) -> anyhow::Result<WorkerHealthResponse> {
        MockWorker.health().await
    }

    async fn extract(&self, req: &WorkerExtractRequest) -> Result<WorkerExtractResponse, WorkerError> {
        // Both worker slots MUST enter `extract` concurrently to pass this barrier!
        tokio::time::timeout(std::time::Duration::from_secs(5), self.barrier.wait())
            .await
            .map_err(|_| WorkerError::ExtractionFailed("jobs did not execute in parallel".into()))?;
        MockWorker.extract(req).await
    }

    async fn cancel(&self, process_id: &str) -> anyhow::Result<()> {
        self.cancelled_ids.lock().unwrap().push(process_id.to_string());
        Ok(())
    }

    async fn force_restart(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn dual_worker_slots_execute_two_jobs_truly_in_parallel_and_survive_single_slot_failure() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = AppConfig::from_env().unwrap();
    cfg.auth_disabled = true;
    cfg.min_free_scratch_bytes = 1024;
    cfg.scratch_dir = tmp.path().to_path_buf();
    cfg.instance_id = "i-test-dual".into();

    let db = Arc::new(MockDb::new());
    let store = Arc::new(MockStore::new());
    let auth = Arc::new(CognitoAuth::from_config(&cfg));
    let scratch = Arc::new(ScratchManager::new(cfg.scratch_dir.clone(), cfg.min_free_scratch_bytes).unwrap());

    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let cancel_a = Arc::new(Mutex::new(Vec::new()));
    let cancel_b = Arc::new(Mutex::new(Vec::new()));
    let workers: Vec<Arc<dyn WorkerClient>> = vec![
        Arc::new(BarrierWorker { barrier: Arc::clone(&barrier), cancelled_ids: Arc::clone(&cancel_a) }),
        Arc::new(BarrierWorker { barrier: Arc::clone(&barrier), cancelled_ids: Arc::clone(&cancel_b) }),
    ];

    let state = AppState::with_workers(cfg, auth, db.clone(), store.clone(), workers, scratch);
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    crate::scheduler::spawn_background_loops(Arc::clone(&state), shutdown_rx);
    let app = build_router(Arc::clone(&state));

    // Wait briefly for Loop 1 health poller to mark both worker slots ready.
    for _ in 0..20 {
        if state.ready_worker_count() == 2 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!(state.worker_count(), 2);
    assert_eq!(state.ready_worker_count(), 2);

    // Submit 2 PDFs simultaneously -> both slots must meet at the 2-way barrier and succeed!
    let mut pids = Vec::new();
    for tag in ["P1", "P2"] {
        let body = multipart_pdf_body(tag, b"%PDF-1.7\n%%EOF\n", &[("methods", "docling")]);
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/v1/extract")
                    .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={tag}"))
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        pids.push(Uuid::parse_str(json_body(resp).await["process_id"].as_str().unwrap()).unwrap());
    }

    for _ in 0..80 {
        let done = pids
            .iter()
            .all(|pid| db.inner.lock().unwrap().runs.get(pid).map(|r| r.db_status.as_str()) == Some("succeeded"));
        if done {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    for pid in &pids {
        assert_eq!(db.lookup_run(*pid).await.unwrap().unwrap().db_status, "succeeded");
    }

    // Metrics must report 2 worker slots and summed RSS (2 * 1200.0 = 2400.0 MiB)
    let m_resp = app
        .clone()
        .oneshot(Request::builder().uri("/api/v1/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let mj = json_body(m_resp).await;
    assert_eq!(mj["worker_slots_total"], 2);
    assert_eq!(mj["worker_slots_ready"], 2);
    assert_eq!(mj["worker_rss_mb"], 2400.0);

    // If slot 0 drops out while local_busy, host remains healthy AND ec2="ready" (not busy!) via idle slot 1!
    state.workers[0].ready.store(false, Ordering::Release);
    state.workers[0].local_busy.store(true, Ordering::Release);
    state.refresh_aggregate_worker_ready();
    assert!(state.is_worker_ready());
    let h_resp = app
        .oneshot(Request::builder().uri("/api/v1/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(h_resp.status(), StatusCode::OK);
    let hj = json_body(h_resp).await;
    assert_eq!(hj["status"], "healthy");
    assert_eq!(hj["ec2"], "ready");
    assert_eq!(hj["gpu_busy"], false);
    assert_eq!(hj["worker_slots_ready"], 1);
    state.workers[0].local_busy.store(false, Ordering::Release);

    let _ = shutdown_tx.send(true);
}

#[tokio::test]
async fn worker_crash_mid_extraction_is_bounded_by_max_job_attempts() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = AppConfig::from_env().unwrap();
    cfg.auth_disabled = true;
    cfg.max_job_attempts = 2;
    cfg.min_free_scratch_bytes = 1024;
    cfg.scratch_dir = tmp.path().to_path_buf();
    cfg.instance_id = "i-test-crash".into();

    let db = Arc::new(MockDb::new());
    let store = Arc::new(MockStore::new());
    let auth = Arc::new(CognitoAuth::from_config(&cfg));
    let scratch = Arc::new(ScratchManager::new(cfg.scratch_dir.clone(), cfg.min_free_scratch_bytes).unwrap());
    let state = AppState::new(cfg, auth, db.clone(), store.clone(), Arc::new(CrashingWorker), scratch);
    state.set_worker_ready(true);
    let app = build_router(Arc::clone(&state));

    let body = multipart_pdf_body("CR1", b"%PDF-1.7\n%%EOF\n", &[("methods", "docling")]);
    let sub = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/v1/extract")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=CR1")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let pid_str = json_body(sub).await["process_id"].as_str().unwrap().to_string();
    let pid = Uuid::parse_str(&pid_str).unwrap();
    let upload_key = format!("pdfx-proxy-queue/payloads/v2/{pid_str}.pdf");

    // Attempt 1 crashes -> re-queued WITHOUT refunding attempt (attempts stays 1) and keeps S3 upload!
    let claim1 = db.claim_next_job("i-test-crash", 600, 2).await.unwrap().unwrap();
    assert_eq!(claim1.attempts, 1);
    execute_claimed_job(&state, claim1).await;
    assert_eq!(db.lookup_run(pid).await.unwrap().unwrap().db_status, "queued");
    assert_eq!(db.inner.lock().unwrap().jobs.get(&pid).unwrap().attempts, 1);
    assert!(store.objects.lock().unwrap().contains_key(&upload_key));

    // Attempt 2 crashes -> reaches max_job_attempts (2) -> terminal failed ("worker_crashed") and cleans S3 upload!
    let claim2 = db.claim_next_job("i-test-crash", 600, 2).await.unwrap().unwrap();
    assert_eq!(claim2.attempts, 2);
    execute_claimed_job(&state, claim2).await;
    let run = db.lookup_run(pid).await.unwrap().unwrap();
    assert_eq!(run.db_status, "failed");
    assert_eq!(run.error_code.as_deref(), Some("worker_crashed"));
    assert!(!store.objects.lock().unwrap().contains_key(&upload_key));
}

