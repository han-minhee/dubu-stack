use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::media::workflows::sha256_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum JobStatus {
    Queued,
    Scheduled,
    Encoding,
    Denoising,
    VaeDecode,
    Transcoding,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }

    pub fn can_transition_to(self, next: Self) -> bool {
        match self {
            Self::Queued => matches!(next, Self::Scheduled | Self::Failed | Self::Cancelled),
            Self::Scheduled => matches!(next, Self::Encoding | Self::Failed | Self::Cancelled),
            Self::Encoding => matches!(next, Self::Denoising | Self::Failed | Self::Cancelled),
            Self::Denoising => {
                matches!(
                    next,
                    Self::Denoising | Self::VaeDecode | Self::Failed | Self::Cancelled
                )
            }
            Self::VaeDecode => {
                matches!(
                    next,
                    Self::Transcoding | Self::Succeeded | Self::Failed | Self::Cancelled
                )
            }
            Self::Transcoding => matches!(next, Self::Succeeded | Self::Failed | Self::Cancelled),
            Self::Succeeded | Self::Failed | Self::Cancelled => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    P1Audio,
    P2Image,
    P3Video,
}

impl Priority {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "P1_audio" => Ok(Self::P1Audio),
            "P2_image" => Ok(Self::P2Image),
            "P3_video" => Ok(Self::P3Video),
            _ => bail!("Unsupported media job priority: {value:?}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::P1Audio => "P1_audio",
            Self::P2Image => "P2_image",
            Self::P3Video => "P3_video",
        }
    }

    pub fn rank(self) -> u8 {
        match self {
            Self::P1Audio => 1,
            Self::P2Image => 2,
            Self::P3Video => 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaJob {
    pub job_id: String,
    pub idempotency_key: String,
    pub payload_sha256: String,
    pub media_type: String,
    pub model: String,
    pub priority: String,
    pub priority_rank: u8,
    pub status: JobStatus,
    pub step_current: u32,
    pub step_total: u32,
    pub cancel_requested: bool,
    pub retries: u32,
    pub payload: Value,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub artifact_path: Option<String>,
    pub artifact_sha256: Option<String>,
    pub artifact_mime: Option<String>,
    pub peak_gtt_bytes: Option<u64>,
    pub created_at: f64,
    pub updated_at: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PublicMediaJob {
    pub job_id: String,
    pub idempotency_key: String,
    pub media_type: String,
    pub model: String,
    pub priority: String,
    pub status: JobStatus,
    pub step_current: u32,
    pub step_total: u32,
    pub cancel_requested: bool,
    pub retries: u32,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub artifact_sha256: Option<String>,
    pub artifact_mime: Option<String>,
    pub created_at: f64,
    pub updated_at: f64,
}

impl From<&MediaJob> for PublicMediaJob {
    fn from(job: &MediaJob) -> Self {
        Self {
            job_id: job.job_id.clone(),
            idempotency_key: job.idempotency_key.clone(),
            media_type: job.media_type.clone(),
            model: job.model.clone(),
            priority: job.priority.clone(),
            status: job.status,
            step_current: job.step_current,
            step_total: job.step_total,
            cancel_requested: job.cancel_requested,
            retries: job.retries,
            error_code: job.error_code.clone(),
            error_message: job.error_message.clone(),
            artifact_sha256: job.artifact_sha256.clone(),
            artifact_mime: job.artifact_mime.clone(),
            created_at: job.created_at,
            updated_at: job.updated_at,
        }
    }
}

#[derive(Debug, Default)]
pub struct TransitionPatch {
    pub step_current: Option<u32>,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub artifact_path: Option<String>,
    pub artifact_sha256: Option<String>,
    pub artifact_mime: Option<String>,
    pub peak_gtt_bytes: Option<u64>,
    pub retries: Option<u32>,
}

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("media queue is at capacity")]
    Full,
    #[error("idempotency_key {0:?} already exists with a different payload")]
    Conflict(String),
    #[error("invalid media job: {0}")]
    Invalid(String),
    #[error("unknown job_id: {0}")]
    NotFound(String),
    #[error(transparent)]
    Io(#[from] anyhow::Error),
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Validates that `job_id` is a safe single-segment identifier without path traversal characters.
pub fn validate_job_id(job_id: &str) -> Result<()> {
    ensure!(
        !job_id.is_empty()
            && job_id != "."
            && job_id != ".."
            && job_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        "invalid job_id {job_id:?}"
    );
    Ok(())
}

pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{file_name}.{}.{seq}.part", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

// Only scheduling metadata lives in memory. The ledger remains authoritative.
#[derive(Default)]
struct JobIndex {
    loaded: bool,
    by_key: std::collections::HashMap<String, String>,
    active: std::collections::HashMap<String, (u8, u64)>,
    queued: std::collections::BTreeSet<(u8, u64, String)>,
}
impl JobIndex {
    fn update(&mut self, job: &MediaJob) {
        self.by_key
            .insert(job.idempotency_key.clone(), job.job_id.clone());
        // Remove by the original key. JSON round trips can change the low
        // bits of a floating-point timestamp between persistence and claim.
        if let Some((rank, time)) = self.active.remove(&job.job_id) {
            self.queued.remove(&(rank, time, job.job_id.clone()));
        }
        if !job.status.is_terminal() {
            let key = (job.priority_rank, job.created_at.to_bits());
            self.active.insert(job.job_id.clone(), key);
            if job.status == JobStatus::Queued {
                self.queued.insert((key.0, key.1, job.job_id.clone()));
            }
        }
    }
}

/// Crash-safe atomic file-per-job media ledger with scratch isolation and atomic artifacts.
pub struct JobStore {
    pub(crate) max_active_jobs: usize,
    pub state_dir: PathBuf,
    pub jobs_dir: PathBuf,
    pub scratch_root: PathBuf,
    pub artifacts_root: PathBuf,
    lock: Mutex<JobIndex>,
}

impl JobStore {
    pub fn new(state_dir: &Path) -> Result<Self> {
        let jobs_dir = state_dir.join("jobs");
        let scratch_root = state_dir.join("scratch");
        let artifacts_root = state_dir.join("artifacts");
        fs::create_dir_all(&jobs_dir)?;
        fs::create_dir_all(&scratch_root)?;
        fs::create_dir_all(&artifacts_root)?;
        Ok(Self {
            max_active_jobs: 64,
            state_dir: state_dir.to_path_buf(),
            jobs_dir,
            scratch_root,
            artifacts_root,
            lock: Mutex::new(JobIndex::default()),
        })
    }

    fn index(&self) -> Result<std::sync::MutexGuard<'_, JobIndex>> {
        let mut index = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if !index.loaded {
            for job in self.read_all_locked()? {
                validate_job_id(&job.job_id)?;
                index.update(&job);
            }
            index.loaded = true;
        }
        Ok(index)
    }

    pub(crate) fn has_queued(&self) -> bool {
        !self
            .lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queued
            .is_empty()
    }

    fn job_path(&self, job_id: &str) -> PathBuf {
        self.jobs_dir.join(format!("{job_id}.json"))
    }

    fn read_all_locked(&self) -> Result<Vec<MediaJob>> {
        let mut jobs = Vec::new();
        for entry in fs::read_dir(&self.jobs_dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.ends_with(".json") || name.starts_with('.') {
                continue;
            }
            let raw = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(err) => {
                    eprintln!(
                        "warning: failed reading job file {}: {err}; skipping",
                        path.display()
                    );
                    continue;
                }
            };
            let job: MediaJob = match serde_json::from_slice(&raw) {
                Ok(job) => job,
                Err(err) => {
                    let corrupt_path = path.with_extension("json.corrupt");
                    eprintln!(
                        "warning: quarantining corrupt job file {} -> {}: {err}",
                        path.display(),
                        corrupt_path.display()
                    );
                    let _ = fs::rename(&path, &corrupt_path);
                    continue;
                }
            };
            jobs.push(job);
        }
        Ok(jobs)
    }

    fn read_job_locked(&self, job_id: &str) -> Result<Option<MediaJob>> {
        validate_job_id(job_id)?;
        let path = self.job_path(job_id);
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read(&path)?;
        Ok(Some(serde_json::from_slice(&raw)?))
    }

    fn write_job_locked(&self, index: &mut JobIndex, job: &MediaJob) -> Result<()> {
        validate_job_id(&job.job_id)?;
        let bytes = serde_json::to_vec_pretty(job)?;
        atomic_write_bytes(&self.job_path(&job.job_id), &bytes)?;
        index.update(job);
        Ok(())
    }

    pub fn scratch_dir(&self, job_id: &str) -> Result<PathBuf> {
        validate_job_id(job_id)?;
        let path = self.scratch_root.join(job_id);
        fs::create_dir_all(&path)?;
        Ok(path)
    }

    pub fn purge_scratch(&self, job_id: &str) {
        if validate_job_id(job_id).is_err() {
            return;
        }
        let path = self.scratch_root.join(job_id);
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_job(
        &self,
        idempotency_key: &str,
        payload_sha256: &str,
        media_type: &str,
        model: &str,
        priority_str: &str,
        payload: Value,
        step_total: u32,
    ) -> Result<(MediaJob, bool), StoreError> {
        let priority =
            Priority::parse(priority_str).map_err(|e| StoreError::Invalid(e.to_string()))?;
        let mut index = self.index()?;
        if let Some(id) = index.by_key.get(idempotency_key) {
            let existing = self
                .read_job_locked(id)?
                .ok_or_else(|| StoreError::NotFound(id.clone()))?;
            if existing.payload_sha256 != payload_sha256 {
                return Err(StoreError::Conflict(idempotency_key.to_owned()));
            }
            return Ok((existing, false));
        }
        if index.active.len() >= self.max_active_jobs {
            return Err(StoreError::Full);
        }
        let now = now_secs();
        let job = MediaJob {
            job_id: format!("mj_{}", Uuid::new_v4().simple()),
            idempotency_key: idempotency_key.to_owned(),
            payload_sha256: payload_sha256.to_owned(),
            media_type: media_type.to_owned(),
            model: model.to_owned(),
            priority: priority.as_str().to_owned(),
            priority_rank: priority.rank(),
            status: JobStatus::Queued,
            step_current: 0,
            step_total,
            cancel_requested: false,
            retries: 0,
            payload,
            error_code: None,
            error_message: None,
            artifact_path: None,
            artifact_sha256: None,
            artifact_mime: None,
            peak_gtt_bytes: None,
            created_at: now,
            updated_at: now,
        };
        self.write_job_locked(&mut index, &job)?;
        Ok((job, true))
    }

    pub fn get_job(&self, job_id: &str) -> Result<Option<MediaJob>> {
        validate_job_id(job_id)?;
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.read_job_locked(job_id)
    }

    pub fn list_jobs(&self, limit: usize) -> Result<Vec<MediaJob>> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut jobs = self.read_all_locked()?;
        jobs.sort_by(|a, b| b.created_at.total_cmp(&a.created_at));
        jobs.truncate(limit);
        Ok(jobs)
    }

    pub fn claim_next_queued(&self) -> Result<Option<MediaJob>> {
        let mut index = self.index()?;
        while let Some(order) = index.queued.first().cloned() {
            let Some(mut job) = self.read_job_locked(&order.2)? else {
                index.queued.remove(&order);
                index.active.remove(&order.2);
                index.by_key.retain(|_, id| *id != order.2);
                continue;
            };
            ensure!(job.job_id == order.2, "job ID does not match ledger file");
            if job.status != JobStatus::Queued {
                index.update(&job);
                continue;
            }
            let now = now_secs();
            if job.cancel_requested {
                job.status = JobStatus::Cancelled;
                job.updated_at = now;
                self.write_job_locked(&mut index, &job)?;
                continue;
            }
            job.status = JobStatus::Scheduled;
            job.updated_at = now;
            self.write_job_locked(&mut index, &job)?;
            return Ok(Some(job));
        }
        Ok(None)
    }

    pub fn transition(
        &self,
        job_id: &str,
        new_status: JobStatus,
        patch: TransitionPatch,
    ) -> Result<MediaJob, StoreError> {
        validate_job_id(job_id).map_err(|e| StoreError::Invalid(e.to_string()))?;
        let result = {
            let mut index = self.index()?;
            let mut job = self
                .read_job_locked(job_id)?
                .ok_or_else(|| StoreError::NotFound(job_id.to_owned()))?;
            if !job.status.can_transition_to(new_status) {
                return Err(StoreError::Invalid(format!(
                    "Illegal media job transition: {:?} -> {:?}",
                    job.status, new_status
                )));
            }
            job.status = new_status;
            if let Some(v) = patch.step_current {
                job.step_current = v;
            }
            if let Some(v) = patch.error_code {
                job.error_code = Some(v);
            }
            if let Some(v) = patch.error_message {
                job.error_message = Some(v);
            }
            if let Some(v) = patch.artifact_path {
                job.artifact_path = Some(v);
            }
            if let Some(v) = patch.artifact_sha256 {
                job.artifact_sha256 = Some(v);
            }
            if let Some(v) = patch.artifact_mime {
                job.artifact_mime = Some(v);
            }
            if let Some(v) = patch.peak_gtt_bytes {
                job.peak_gtt_bytes = Some(v);
            }
            if let Some(v) = patch.retries {
                job.retries = v;
            }
            job.updated_at = now_secs();
            self.write_job_locked(&mut index, &job)?;
            job
        };
        if new_status.is_terminal() {
            self.purge_scratch(job_id);
        }
        Ok(result)
    }

    pub fn request_cancel(&self, job_id: &str) -> Result<Option<MediaJob>> {
        validate_job_id(job_id)?;
        let (result, purge) = {
            let mut index = self.index()?;
            let Some(mut job) = self.read_job_locked(job_id)? else {
                return Ok(None);
            };
            if job.status.is_terminal() {
                return Ok(Some(job));
            }
            job.cancel_requested = true;
            job.updated_at = now_secs();
            let purge = if job.status == JobStatus::Queued {
                job.status = JobStatus::Cancelled;
                true
            } else {
                false
            };
            self.write_job_locked(&mut index, &job)?;
            (job, purge)
        };
        if purge {
            self.purge_scratch(job_id);
        }
        Ok(Some(result))
    }

    pub fn is_cancel_requested(&self, job_id: &str) -> bool {
        if validate_job_id(job_id).is_err() {
            return false;
        }
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.read_job_locked(job_id)
            .ok()
            .flatten()
            .is_some_and(|j| j.cancel_requested)
    }

    pub fn recover_incomplete_jobs(&self) -> Result<Vec<String>> {
        let recovered = {
            let mut index = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let now = now_secs();
            let mut ids = Vec::new();
            let jobs = self.read_all_locked()?;
            *index = JobIndex::default();
            for mut job in jobs {
                validate_job_id(&job.job_id)?;
                index.update(&job);
                if matches!(
                    job.status,
                    JobStatus::Scheduled
                        | JobStatus::Encoding
                        | JobStatus::Denoising
                        | JobStatus::VaeDecode
                        | JobStatus::Transcoding
                ) {
                    job.status = JobStatus::Failed;
                    job.error_code = Some("worker_restarted".to_owned());
                    job.error_message = Some("Job interrupted by gateway restart".to_owned());
                    job.updated_at = now;
                    self.write_job_locked(&mut index, &job)?;
                    ids.push(job.job_id);
                }
            }
            index.loaded = true;
            ids
        };
        for job_id in &recovered {
            self.purge_scratch(job_id);
        }
        Ok(recovered)
    }

    pub fn commit_artifact(
        &self,
        job_id: &str,
        raw_bytes: &[u8],
        ext: &str,
    ) -> Result<(PathBuf, String)> {
        validate_job_id(job_id)?;
        let ext_clean = ext.trim_start_matches('.');
        ensure!(
            !ext_clean.is_empty() && ext_clean.bytes().all(|b| b.is_ascii_alphanumeric()),
            "invalid artifact extension: {ext:?}"
        );
        let scratch = self.scratch_dir(job_id)?;
        let tmp_path = scratch.join(format!("out.tmp.{ext_clean}"));
        let final_path = self.artifacts_root.join(format!("{job_id}.{ext_clean}"));
        {
            let mut f = File::create(&tmp_path)?;
            f.write_all(raw_bytes)?;
            f.sync_all()?;
        }
        let digest = sha256_bytes(raw_bytes);
        fs::rename(&tmp_path, &final_path)?;
        self.purge_scratch(job_id);
        Ok((final_path, digest))
    }
}
