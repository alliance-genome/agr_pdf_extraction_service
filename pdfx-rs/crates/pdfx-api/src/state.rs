use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use pdfx_core::config::AppConfig;
use pdfx_core::dto::WorkerHealthResponse;
use tokio::sync::{Notify, RwLock};
use uuid::Uuid;

use crate::auth::CognitoAuth;
use crate::db::Database;
use crate::s3::ArtifactStore;
use crate::scratch::ScratchManager;
use crate::worker::WorkerClient;

/// Represents one isolated local GPU worker process (e.g. `pdfx-worker@8081`, `pdfx-worker@8082`).
pub struct WorkerSlot {
    pub id: String,
    pub client: Arc<dyn WorkerClient>,
    pub ready: AtomicBool,
    /// Owned exclusively by the scheduler executor (`ActiveJobGuard`) while this slot owns a job.
    pub local_busy: AtomicBool,
    /// Owned exclusively by Loop 1 health poller from `worker-v2`'s `/internal/health` `busy` field.
    pub remote_busy: AtomicBool,
    pub last_health: RwLock<Option<WorkerHealthResponse>>,
}

impl WorkerSlot {
    pub fn new(id: impl Into<String>, client: Arc<dyn WorkerClient>) -> Arc<Self> {
        Arc::new(Self {
            id: id.into(),
            client,
            ready: AtomicBool::new(false),
            local_busy: AtomicBool::new(false),
            remote_busy: AtomicBool::new(false),
            last_health: RwLock::new(None),
        })
    }

    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    pub fn is_busy(&self) -> bool {
        self.local_busy.load(Ordering::Acquire) || self.remote_busy.load(Ordering::Acquire)
    }
}

struct ReadinessState {
    ever_ready: bool,
    unready_since: Option<Instant>,
}

pub struct AppState {
    pub config: AppConfig,
    pub auth: Arc<CognitoAuth>,
    pub db: Arc<dyn Database>,
    pub store: Arc<dyn ArtifactStore>,
    pub workers: Vec<Arc<WorkerSlot>>,
    pub scratch: Arc<ScratchManager>,

    /// Serialized recovery-window state (`ever_ready` latch + `unready_since` transition timestamp).
    readiness: Mutex<ReadinessState>,
    /// Set to `false` on SIGTERM to drain cleanly before shutdown.
    pub accepting_submissions: AtomicBool,
    /// Wakeup notification triggered when a new job is enqueued so idle worker slots claim immediately.
    pub work_notify: Notify,
    /// Maps locally running `process_id` -> `(generation, worker_slot_idx)` for targeted cancellation.
    /// Uses `std::sync::Mutex` (never held across `.await`) so `ActiveJobGuard::drop` cleans up synchronously.
    pub active_worker_slots: Mutex<HashMap<Uuid, (i32, usize)>>,
    /// Timestamp when this process started.
    pub started_at: Instant,
    /// Last timestamp when a job was active (for idle metrics).
    pub last_work_epoch_secs: AtomicU64,
    /// Whether any job has been processed by this instance.
    pub work_observed: AtomicBool,
    /// Local counter of currently executing jobs across all local worker slots.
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
        Self::with_workers(config, auth, db, store, vec![worker], scratch)
    }

    pub fn with_workers(
        config: AppConfig,
        auth: Arc<CognitoAuth>,
        db: Arc<dyn Database>,
        store: Arc<dyn ArtifactStore>,
        workers: Vec<Arc<dyn WorkerClient>>,
        scratch: Arc<ScratchManager>,
    ) -> Arc<Self> {
        assert!(!workers.is_empty(), "AppState requires at least one worker");
        let slots: Vec<Arc<WorkerSlot>> = workers
            .into_iter()
            .enumerate()
            .map(|(idx, client)| WorkerSlot::new(format!("worker-{}", idx + 1), client))
            .collect();
        let now_secs = epoch_secs_now();
        Arc::new(Self {
            config,
            auth,
            db,
            store,
            workers: slots,
            scratch,
            readiness: Mutex::new(ReadinessState {
                ever_ready: false,
                unready_since: None,
            }),
            accepting_submissions: AtomicBool::new(true),
            work_notify: Notify::new(),
            active_worker_slots: Mutex::new(HashMap::new()),
            started_at: Instant::now(),
            last_work_epoch_secs: AtomicU64::new(now_secs),
            work_observed: AtomicBool::new(false),
            local_active_jobs: AtomicU64::new(0),
        })
    }

    /// Derived strictly from live worker slot readiness flags (true iff >= 1 slot is ready).
    pub fn is_worker_ready(&self) -> bool {
        self.workers.iter().any(|w| w.is_ready())
    }

    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    pub fn ready_worker_count(&self) -> usize {
        self.workers.iter().filter(|w| w.is_ready()).count()
    }

    /// Count of ready local slots that are currently executing or reporting busy.
    pub fn busy_worker_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.is_ready() && w.is_busy())
            .count()
    }

    /// True only when no ready worker slot is currently idle (i.e., every ready slot is busy).
    pub fn all_ready_workers_busy(&self) -> bool {
        !self.workers.iter().any(|w| w.is_ready() && !w.is_busy())
    }

    pub fn has_ever_been_ready(&self) -> bool {
        self.readiness.lock().map(|g| g.ever_ready).unwrap_or(false)
    }

    /// Convenience helper (also used by unit tests) to set all slots ready/unready and update recovery state.
    pub fn set_worker_ready(&self, ready: bool) {
        for slot in &self.workers {
            slot.ready.store(ready, Ordering::Release);
        }
        self.refresh_aggregate_worker_ready();
    }

    /// Recompute recovery-window timestamps atomically from current live worker slot readiness flags.
    pub fn refresh_aggregate_worker_ready(&self) {
        let any_ready = self.is_worker_ready();
        if let Ok(mut guard) = self.readiness.lock() {
            if any_ready {
                guard.ever_ready = true;
                guard.unready_since = None;
            } else if guard.ever_ready && guard.unready_since.is_none() {
                guard.unready_since = Some(Instant::now());
            }
        }
    }

    pub fn unready_elapsed_secs(&self) -> Option<u64> {
        self.readiness
            .lock()
            .ok()
            .and_then(|g| g.unready_since.map(|t| t.elapsed().as_secs()))
    }

    pub fn is_accepting(&self) -> bool {
        self.accepting_submissions.load(Ordering::Acquire)
    }

    /// Forward immediate cancellation to the exact local worker slot running `process_id`
    /// (falling back to signalling all ready slots in parallel if called before registration).
    pub async fn cancel_active_worker(&self, process_id: Uuid) {
        let pid_str = process_id.to_string();
        let slot_idx = self
            .active_worker_slots
            .lock()
            .ok()
            .and_then(|m| m.get(&process_id).map(|(_, idx)| *idx));
        if let Some(idx) = slot_idx
            && let Some(slot) = self.workers.get(idx)
        {
            let _ = slot.client.cancel(&pid_str).await;
            return;
        }
        let futs: Vec<_> = self
            .workers
            .iter()
            .map(|slot| slot.client.cancel(&pid_str))
            .collect();
        let _ = futures_util::future::join_all(futs).await;
    }

    pub async fn total_worker_rss_mb(&self) -> Option<f64> {
        let mut total = 0.0_f64;
        let mut any = false;
        for slot in &self.workers {
            if let Some(h) = slot.last_health.read().await.as_ref()
                && let Some(rss) = h.rss_mb
            {
                total += rss;
                any = true;
            }
        }
        any.then(|| (total * 10.0).round() / 10.0)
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
