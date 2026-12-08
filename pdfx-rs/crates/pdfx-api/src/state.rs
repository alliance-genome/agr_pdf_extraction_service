use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use pdfx_core::config::AppConfig;
use pdfx_core::dto::WorkerHealthResponse;
use tokio::sync::{Notify, RwLock};

use crate::auth::CognitoAuth;
use crate::db::Database;
use crate::s3::ArtifactStore;
use crate::scratch::ScratchManager;
use crate::worker::WorkerClient;

pub struct AppState {
    pub config: AppConfig,
    pub auth: Arc<CognitoAuth>,
    pub db: Arc<dyn Database>,
    pub store: Arc<dyn ArtifactStore>,
    pub worker: Arc<dyn WorkerClient>,
    pub scratch: Arc<ScratchManager>,

    /// Set to `true` once `pdfx-worker` completes GPU warmup (or immediately in test harnesses).
    pub worker_ready: AtomicBool,
    /// Set to `false` on SIGTERM to drain cleanly before shutdown.
    pub accepting_submissions: AtomicBool,
    /// Wakeup notification triggered when a new job is enqueued so the scheduler claims immediately.
    pub work_notify: Notify,
    /// Last observed worker health snapshot.
    pub last_worker_health: RwLock<Option<WorkerHealthResponse>>,
    /// Timestamp when this process started.
    pub started_at: Instant,
    /// Last timestamp when a job was active (for idle metrics).
    pub last_work_epoch_secs: AtomicU64,
    /// Whether any job has been processed by this instance.
    pub work_observed: AtomicBool,
    /// Local counter of currently executing job (0 or 1 on a single-GPU host).
    pub local_active_jobs: AtomicU64,
}

impl AppState {
    pub fn new(
        config: AppConfig,
        auth: Arc<CognitoAuth>,
        db: Arc<dyn Database>,
        store: Arc<dyn ArtifactStore>,
        worker: Arc<dyn WorkerClient>,
        scratch: Arc<ScratchManager>,
    ) -> Arc<Self> {
        let now_secs = epoch_secs_now();
        Arc::new(Self {
            config,
            auth,
            db,
            store,
            worker,
            scratch,
            worker_ready: AtomicBool::new(false),
            accepting_submissions: AtomicBool::new(true),
            work_notify: Notify::new(),
            last_worker_health: RwLock::new(None),
            started_at: Instant::now(),
            last_work_epoch_secs: AtomicU64::new(now_secs),
            work_observed: AtomicBool::new(false),
            local_active_jobs: AtomicU64::new(0),
        })
    }

    pub fn is_worker_ready(&self) -> bool {
        self.worker_ready.load(Ordering::Acquire)
    }

    pub fn is_accepting(&self) -> bool {
        self.accepting_submissions.load(Ordering::Acquire)
    }

    pub fn mark_work_activity(&self) {
        self.work_observed.store(true, Ordering::Release);
        self.last_work_epoch_secs
            .store(epoch_secs_now(), Ordering::Release);
    }

    pub fn idle_seconds(&self) -> f64 {
        if self.local_active_jobs.load(Ordering::Acquire) > 0 {
            return 0.0;
        }
        let now = epoch_secs_now();
        let last = self.last_work_epoch_secs.load(Ordering::Acquire);
        now.saturating_sub(last) as f64
    }
}

pub fn epoch_secs_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
