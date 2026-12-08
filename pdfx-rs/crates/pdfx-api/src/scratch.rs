use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::ApiError;

/// Tracks in-flight NVMe scratch space reservations and checks host filesystem free space
/// before admitting 500 MiB PDF uploads.
#[derive(Debug)]
pub struct ScratchManager {
    root: PathBuf,
    min_free_bytes: u64,
    reserved_bytes: AtomicU64,
}

pub struct ScratchReservation {
    manager: Arc<ScratchManager>,
    bytes: u64,
}

impl Drop for ScratchReservation {
    fn drop(&mut self) {
        self.manager
            .reserved_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// RAII temporary job directory that is removed automatically when dropped.
pub struct JobScratchDir {
    path: PathBuf,
}

impl JobScratchDir {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for JobScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

impl ScratchManager {
    pub fn new(root: PathBuf, min_free_bytes: u64) -> anyhow::Result<Self> {
        std::fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            min_free_bytes,
            reserved_bytes: AtomicU64::new(0),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn available_bytes(&self) -> std::io::Result<u64> {
        available_space_bytes(&self.root)
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes.load(Ordering::Acquire)
    }

    /// Atomically reserve `requested_bytes` if filesystem free space minus current reservations
    /// stays above `min_free_bytes`.
    pub fn try_reserve(self: &Arc<Self>, requested_bytes: u64) -> Result<ScratchReservation, ApiError> {
        let free = self.available_bytes().map_err(|_| {
            ApiError::service_unavailable("Scratch storage unavailable")
        })?;

        loop {
            let current = self.reserved_bytes.load(Ordering::Acquire);
            let effective_free = free.saturating_sub(current);
            if effective_free < self.min_free_bytes.saturating_add(requested_bytes) {
                return Err(ApiError::too_many_requests(
                    "Insufficient temporary scratch capacity; retry shortly.",
                    15,
                ));
            }
            if self
                .reserved_bytes
                .compare_exchange(
                    current,
                    current.saturating_add(requested_bytes),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                return Ok(ScratchReservation {
                    manager: Arc::clone(self),
                    bytes: requested_bytes,
                });
            }
        }
    }

    pub fn create_job_dir(&self, prefix: &str, process_id: &str) -> std::io::Result<JobScratchDir> {
        let dir = self.root.join(format!("{prefix}-{process_id}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir)?;
        Ok(JobScratchDir { path: dir })
    }

    pub fn upload_cache_path(&self, process_id: &str) -> PathBuf {
        self.root.join(format!("upload-{process_id}.pdf"))
    }

    /// Reap orphaned `upload-*.pdf` files and abandoned `job-*` directories older than `max_age`
    /// (e.g., uploaded to this host during 2-host Instance Refresh or left behind after a crash).
    pub fn reap_stale_uploads(&self, max_age: std::time::Duration) -> usize {
        let mut removed = 0usize;
        let Ok(entries) = std::fs::read_dir(&self.root) else {
            return 0;
        };
        let now = std::time::SystemTime::now();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let is_upload_file = name_str.starts_with("upload-") && name_str.ends_with(".pdf");
            let is_job_dir = name_str.starts_with("job-");
            if !is_upload_file && !is_job_dir {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let Ok(modified) = meta.modified() else {
                continue;
            };
            if let Ok(age) = now.duration_since(modified)
                && age >= max_age
            {
                let ok = if is_job_dir && meta.is_dir() {
                    std::fs::remove_dir_all(entry.path()).is_ok()
                } else if is_upload_file && meta.is_file() {
                    std::fs::remove_file(entry.path()).is_ok()
                } else {
                    false
                };
                if ok {
                    removed += 1;
                }
            }
        }
        removed
    }
}

fn available_space_bytes(path: &Path) -> std::io::Result<u64> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(stat.f_bavail.saturating_mul(stat.f_frsize))
}
