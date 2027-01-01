use crate::media::audio::SttRequest;
use crate::media::errors::MediaError;
use crate::media::jobs::{
    JobStatus, MediaJob, PublicMediaJob, StoreError, TransitionPatch, validate_job_id,
};
use crate::media::video::{VCN_CODEC_ORDER, transcode_to_mp4_atomic_async};
use crate::media::workflows::canonical_digest;
use anyhow::Result;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use uuid::Uuid;

use super::*;

impl MediaService {
    fn fail_job(&self, job_id: &str, code: impl Into<String>, message: impl Into<String>) {
        let _ = self.job_store.transition(
            job_id,
            JobStatus::Failed,
            TransitionPatch {
                error_code: Some(code.into()),
                error_message: Some(message.into()),
                ..TransitionPatch::default()
            },
        );
    }

    pub fn submit_media_job(&self, body: Value) -> Result<(PublicMediaJob, bool), MediaError> {
        let (media_type, model, priority, step_total) = self.validate_media_job_payload(&body)?;
        let idem = body
            .get("idempotency_key")
            .or_else(|| body.get("request_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| Uuid::new_v4().simple().to_string());
        let payload_hash = canonical_digest(&body);
        let (job, created) = self
            .job_store
            .submit_job(
                &idem,
                &payload_hash,
                &media_type,
                &model,
                &priority,
                body,
                step_total,
            )
            .map_err(|err| match err {
                StoreError::Full => MediaError::new(
                    axum::http::StatusCode::TOO_MANY_REQUESTS,
                    "media_queue_full",
                    "Media queue full. Retry later.",
                ),
                StoreError::Conflict(msg) => MediaError::conflict("media_job_conflict", msg),
                StoreError::Invalid(msg) => MediaError::bad_request("invalid_media_job", msg),
                other => MediaError::bad_gateway("job_store_error", other.to_string()),
            })?;
        self.worker_wake.notify_waiters();
        Ok((PublicMediaJob::from(&job), created))
    }

    pub fn get_media_job(&self, job_id: &str) -> Result<PublicMediaJob, MediaError> {
        validate_job_id(job_id)
            .map_err(|_| MediaError::bad_request("invalid_job_id", "Invalid job_id"))?;
        let job = self
            .job_store
            .get_job(job_id)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?
            .ok_or_else(|| MediaError::not_found("job_not_found", ""))?;
        Ok(PublicMediaJob::from(&job))
    }

    pub fn list_media_jobs(&self) -> Result<Vec<PublicMediaJob>, MediaError> {
        let jobs = self
            .job_store
            .list_jobs(50)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?;
        Ok(jobs.iter().map(PublicMediaJob::from).collect())
    }

    pub fn cancel_media_job(&self, job_id: &str) -> Result<PublicMediaJob, MediaError> {
        validate_job_id(job_id)
            .map_err(|_| MediaError::bad_request("invalid_job_id", "Invalid job_id"))?;
        let job = self
            .job_store
            .request_cancel(job_id)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?
            .ok_or_else(|| MediaError::not_found("job_not_found", ""))?;
        self.worker_wake.notify_waiters();
        Ok(PublicMediaJob::from(&job))
    }

    pub fn get_media_artifact_meta(
        &self,
        job_id: &str,
    ) -> Result<(PathBuf, u64, String, String), MediaError> {
        validate_job_id(job_id)
            .map_err(|_| MediaError::bad_request("invalid_job_id", "Invalid job_id"))?;
        let job = self
            .job_store
            .get_job(job_id)
            .map_err(|e| MediaError::bad_gateway("job_store_error", e.to_string()))?
            .ok_or_else(|| MediaError::not_found("job_not_found", ""))?;
        if job.status != JobStatus::Succeeded {
            return Err(MediaError::conflict(
                "artifact_not_ready",
                format!("Job status is {:?}", job.status),
            ));
        }
        let path_str = job
            .artifact_path
            .as_deref()
            .ok_or_else(|| MediaError::not_found("artifact_missing", ""))?;
        let path = PathBuf::from(path_str);
        let meta = std::fs::metadata(&path)
            .ok()
            .filter(|m| m.is_file())
            .ok_or_else(|| MediaError::not_found("artifact_missing", ""))?;
        Ok((
            path,
            meta.len(),
            job.artifact_mime
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            job.artifact_sha256.unwrap_or_default(),
        ))
    }

    pub fn get_media_artifact(
        &self,
        job_id: &str,
    ) -> Result<(Vec<u8>, String, String), MediaError> {
        let (path, _len, mime, sha) = self.get_media_artifact_meta(job_id)?;
        let raw = std::fs::read(&path)
            .map_err(|e| MediaError::bad_gateway("artifact_read_error", e.to_string()))?;
        Ok((raw, mime, sha))
    }

    pub(super) async fn job_worker_loop(self: Arc<Self>) {
        while !self.stop_flag.load(Ordering::SeqCst) {
            if !self.job_store.has_queued() {
                tokio::select! {
                    _ = self.worker_wake.notified() => {}
                    _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                }
                continue;
            }
            // Probe before claiming when ComfyUI is the only available backend.
            if !self.backends.any_ready() {
                let Some(ref comfy) = self.comfy else {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    continue;
                };
                if !matches!(comfy.queue_idle().await, Ok(true)) {
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    continue;
                }
            }
            if self.stop_flag.load(Ordering::SeqCst) {
                break;
            }
            let store = self.job_store.clone();
            match tokio::task::spawn_blocking(move || store.claim_next_queued()).await {
                Ok(Ok(Some(job))) => {
                    let id = job.job_id.clone();
                    self.execute_media_job(job).await;
                    let store = self.job_store.clone();
                    // A queue probe can succeed even when prompt submission fails.
                    // Cool down this endpoint without replaying an ambiguous job.
                    if tokio::task::spawn_blocking(move || {
                        store
                            .get_job(&id)
                            .ok()
                            .flatten()
                            .and_then(|j| j.error_code)
                            .is_some_and(|code| code.starts_with("comfy_"))
                    })
                    .await
                    .unwrap_or(true)
                    {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
                Ok(Ok(None)) => {}
                error => {
                    tracing::error!("media job claim failed: {error:?}");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    }

    async fn commit_and_finish(&self, job_id: &str, bytes: &[u8], ext: &str, mime: String) {
        match self.job_store.commit_artifact(job_id, bytes, ext) {
            Ok((path, sha)) => {
                let _ = self.job_store.transition(
                    job_id,
                    JobStatus::Succeeded,
                    TransitionPatch {
                        artifact_path: Some(path.display().to_string()),
                        artifact_sha256: Some(sha),
                        artifact_mime: Some(mime),
                        ..TransitionPatch::default()
                    },
                );
            }
            Err(err) => self.fail_job(job_id, "artifact_commit_failed", err.to_string()),
        }
    }

    pub async fn execute_media_job(&self, job: MediaJob) {
        let job_id = job.job_id.clone();
        if let Some(ref y) = self.yield_hook {
            let start = Instant::now();
            while y(&job.priority, start.elapsed()) {
                if self.stop_flag.load(Ordering::SeqCst)
                    || self.job_store.is_cancel_requested(&job_id)
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }
        if self.stop_flag.load(Ordering::SeqCst) {
            return;
        }
        if let Some(ref hook) = self.admission_hook
            && let Err((reason, gtt)) = hook(&job.model)
        {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Failed,
                TransitionPatch {
                    error_code: Some(reason.to_ascii_uppercase()),
                    error_message: Some(format!("Admission denied before start: {reason}")),
                    peak_gtt_bytes: gtt,
                    ..TransitionPatch::default()
                },
            );
            return;
        }

        if self
            .job_store
            .transition(&job_id, JobStatus::Encoding, TransitionPatch::default())
            .is_err()
        {
            return;
        }

        if job.media_type == "tts" {
            self.execute_tts_job(&job).await;
            return;
        }
        if job.media_type == "stt" {
            self.execute_stt_job(&job).await;
            return;
        }
        if job.media_type == "music" {
            self.execute_music_job(&job).await;
            return;
        }

        let modality = if job.media_type == "video" {
            MediaModality::Video
        } else {
            MediaModality::Image
        };
        let backend_opt = match self.resolve_backend(modality, &job.model) {
            Ok(b) => b,
            Err(err) => {
                self.fail_job(&job_id, err.code, err.message);
                return;
            }
        };
        if let Some(backend) = backend_opt {
            if self.job_store.is_cancel_requested(&job_id) {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Cancelled,
                    TransitionPatch::default(),
                );
                return;
            }
            if self.stop_flag.load(Ordering::SeqCst) {
                return;
            }
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Denoising,
                TransitionPatch {
                    step_current: Some(0),
                    ..TransitionPatch::default()
                },
            );
            let res = if modality == MediaModality::Video {
                backend.generate_video(&job.model, &job.payload).await
            } else {
                backend.generate_image(&job.model, &job.payload).await
            };
            let artifact = match res {
                Ok(a) => a,
                Err(err) => {
                    self.fail_job(&job_id, err.code, err.message);
                    return;
                }
            };
            if self.job_store.is_cancel_requested(&job_id) {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Cancelled,
                    TransitionPatch::default(),
                );
                return;
            }
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::VaeDecode,
                TransitionPatch {
                    step_current: Some(job.step_total),
                    ..TransitionPatch::default()
                },
            );
            let rendered = crate::media::comfyui::RenderedMedia {
                bytes: artifact.bytes,
                filename: artifact.filename,
                mime: artifact.mime,
                text_output: None,
            };
            if job.media_type == "video" {
                self.finish_video_job(&job, rendered).await;
                return;
            }
            let ext = Path::new(&rendered.filename)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("png");
            self.commit_and_finish(&job_id, &rendered.bytes, ext, rendered.mime)
                .await;
            return;
        }

        let comfy = match self.require_comfy() {
            Ok(c) => c,
            Err(err) => {
                self.fail_job(&job_id, err.code, err.message);
                return;
            }
        };

        let (prompt_id, graph) = match self.build_media_job_graph(&job_id, &job.payload).await {
            Ok(v) => v,
            Err(err) => {
                self.fail_job(&job_id, err.code, err.message);
                return;
            }
        };

        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }
        if self.stop_flag.load(Ordering::SeqCst) {
            return;
        }

        let _ = self.job_store.transition(
            &job_id,
            JobStatus::Denoising,
            TransitionPatch {
                step_current: Some(0),
                ..TransitionPatch::default()
            },
        );
        let rendered = {
            let _guard = self.render_lock.lock().await;
            comfy
                .render_media(&prompt_id, &graph, || {
                    self.stop_flag.load(Ordering::SeqCst)
                        || self.job_store.is_cancel_requested(&job_id)
                })
                .await
        };
        let rendered = match rendered {
            Ok(r) => r,
            Err(err) if err.code == "job_cancelled" => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Cancelled,
                    TransitionPatch::default(),
                );
                return;
            }
            Err(err) => {
                self.fail_job(&job_id, err.code, err.message);
                return;
            }
        };

        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }

        let _ = self.job_store.transition(
            &job_id,
            JobStatus::VaeDecode,
            TransitionPatch {
                step_current: Some(job.step_total),
                ..TransitionPatch::default()
            },
        );

        if job.media_type == "video" {
            self.finish_video_job(&job, rendered).await;
            return;
        }

        if self.job_store.is_cancel_requested(&job_id) {
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Cancelled,
                TransitionPatch::default(),
            );
            return;
        }

        let ext = Path::new(&rendered.filename)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("png");
        self.commit_and_finish(&job_id, &rendered.bytes, ext, rendered.mime)
            .await;
    }

    async fn execute_tts_job(&self, job: &MediaJob) {
        let job_id = &job.job_id;
        let _ = self.job_store.transition(
            job_id,
            JobStatus::Denoising,
            TransitionPatch {
                step_current: Some(0),
                ..TransitionPatch::default()
            },
        );
        match self.synthesize_speech(job.payload.clone()).await {
            Ok((bytes, mime, _sha, _model)) => {
                let ext = match mime.as_str() {
                    "audio/mpeg" => "mp3",
                    "audio/ogg" => "opus",
                    "audio/flac" => "flac",
                    "audio/aac" => "aac",
                    "audio/pcm" => "pcm",
                    _ => "wav",
                };
                let _ = self.job_store.transition(
                    job_id,
                    JobStatus::VaeDecode,
                    TransitionPatch {
                        step_current: Some(job.step_total),
                        ..TransitionPatch::default()
                    },
                );
                self.commit_and_finish(job_id, &bytes, ext, mime).await;
            }
            Err(err) => self.fail_job(job_id, err.code, err.message),
        }
    }

    async fn execute_stt_job(&self, job: &MediaJob) {
        let job_id = &job.job_id;
        let _ = self.job_store.transition(
            job_id,
            JobStatus::Denoising,
            TransitionPatch {
                step_current: Some(0),
                ..TransitionPatch::default()
            },
        );
        let res = match SttRequest::from_json(&job.payload, "transcribe") {
            Ok(req) => self.transcribe_audio(req).await,
            Err(e) => Err(e),
        };
        match res {
            Ok((bytes, mime)) => {
                let ext = if mime.contains("subrip") {
                    "srt"
                } else if mime.contains("vtt") {
                    "vtt"
                } else if mime.contains("text/plain") {
                    "txt"
                } else {
                    "json"
                };
                let _ = self.job_store.transition(
                    job_id,
                    JobStatus::VaeDecode,
                    TransitionPatch {
                        step_current: Some(job.step_total),
                        ..TransitionPatch::default()
                    },
                );
                self.commit_and_finish(job_id, &bytes, ext, mime.to_owned())
                    .await;
            }
            Err(err) => self.fail_job(job_id, err.code, err.message),
        }
    }

    async fn execute_music_job(&self, job: &MediaJob) {
        let job_id = &job.job_id;
        let _ = self.job_store.transition(
            job_id,
            JobStatus::Denoising,
            TransitionPatch {
                step_current: Some(0),
                ..TransitionPatch::default()
            },
        );
        match self.synthesize_music(job.payload.clone()).await {
            Ok((bytes, mime, _sha, _model)) => {
                let ext = match mime.as_str() {
                    "audio/mpeg" => "mp3",
                    "audio/ogg" => "opus",
                    "audio/flac" => "flac",
                    "audio/aac" => "aac",
                    "audio/pcm" => "pcm",
                    _ => "wav",
                };
                let _ = self.job_store.transition(
                    job_id,
                    JobStatus::VaeDecode,
                    TransitionPatch {
                        step_current: Some(job.step_total),
                        ..TransitionPatch::default()
                    },
                );
                self.commit_and_finish(job_id, &bytes, ext, mime).await;
            }
            Err(err) => self.fail_job(job_id, err.code, err.message),
        }
    }

    async fn finish_video_job(
        &self,
        job: &MediaJob,
        rendered: crate::media::comfyui::RenderedMedia,
    ) {
        let job_id = &job.job_id;
        if rendered.filename.to_ascii_lowercase().ends_with(".mp4") {
            self.commit_and_finish(job_id, &rendered.bytes, "mp4", "video/mp4".into())
                .await;
            return;
        }
        let _ =
            self.job_store
                .transition(job_id, JobStatus::Transcoding, TransitionPatch::default());
        let scratch = match self.job_store.scratch_dir(job_id) {
            Ok(dir) => dir,
            Err(err) => {
                self.fail_job(job_id, "transcode_scratch_failed", err.to_string());
                return;
            }
        };
        let raw_ext = Path::new(&rendered.filename)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("webp");
        let raw_path = scratch.join(format!("raw.{raw_ext}"));
        if let Err(err) = std::fs::write(&raw_path, &rendered.bytes) {
            self.fail_job(job_id, "transcode_write_failed", err.to_string());
            return;
        }
        let final_mp4 = self.job_store.artifacts_root.join(format!("{job_id}.mp4"));
        let fps = job
            .payload
            .get("fps")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(24)
            .clamp(1, 120);
        let render_device = self.config.render_device.clone();
        let transcode_res = tokio::time::timeout(
            Duration::from_secs(600),
            transcode_to_mp4_atomic_async(
                &raw_path,
                &scratch,
                &final_mp4,
                &render_device,
                VCN_CODEC_ORDER,
                fps,
                22,
            ),
        )
        .await;
        match transcode_res {
            Ok(Ok(report)) => {
                if self.job_store.is_cancel_requested(job_id) {
                    let _ = std::fs::remove_file(&report.path);
                    let _ = self.job_store.transition(
                        job_id,
                        JobStatus::Cancelled,
                        TransitionPatch::default(),
                    );
                    return;
                }
                let _ = self.job_store.transition(
                    job_id,
                    JobStatus::Succeeded,
                    TransitionPatch {
                        artifact_path: Some(report.path),
                        artifact_sha256: Some(report.sha256),
                        artifact_mime: Some("video/mp4".into()),
                        ..TransitionPatch::default()
                    },
                );
            }
            Ok(Err(err)) => self.fail_job(job_id, "transcode_failed", err.to_string()),
            Err(_) => self.fail_job(
                job_id,
                "transcode_timeout",
                "ffmpeg transcode timed out after 600s",
            ),
        }
    }
}
