use crate::media::audio::{SttRequest, TtsRequest};
use crate::media::errors::MediaError;
use crate::media::jobs::{
    JobStatus, MediaJob, PublicMediaJob, StoreError, TransitionPatch, validate_job_id,
};
use crate::media::video::{VCN_CODEC_ORDER, transcode_to_mp4_atomic};
use crate::media::workflows::{
    allowed_dit_image_size, allowed_h3_size, allowed_krea_size, allowed_ltx25_size,
    allowed_minimax_h3_video_size, allowed_wan22_size, build_ltx25_workflow,
    build_minimax_h3_video_workflow, build_wan22_ti2v_workflow, canonical_digest,
};
use anyhow::Result;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use uuid::Uuid;

use super::*;

impl MediaService {
    fn validate_media_job_payload(
        &self,
        body: &Value,
    ) -> Result<(String, String, String, u32), MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "invalid_json"))?;
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        self.ensure_model_enabled(model)?;

        if matches!(model, "zonos3-mini" | "libra-tts") {
            let tts_req = TtsRequest::from_json(body)?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P1_audio");
            return Ok(("tts".into(), tts_req.model, priority.into(), 1));
        }

        if matches!(
            model,
            "cohere-transcribe-2.0" | "cohere-transcribe-2.0-nano"
        ) {
            let stt_req = SttRequest::from_json(body, "transcribe")?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P1_audio");
            return Ok(("stt".into(), stt_req.model, priority.into(), 1));
        }

        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 8000)
            .ok_or_else(|| MediaError::bad_request("invalid_prompt", "invalid_prompt"))?;

        if model == "wan2.2-ti2v-5b" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x704");
            let dims = allowed_wan22_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Wan 2.2 size: {size_str}"),
                )
            })?;
            let frames = parse_bounded_u32(
                obj.get("frames"),
                121,
                1,
                512,
                "invalid_frames",
                "frames must be an integer between 1 and 512",
            )?;
            let fps = parse_bounded_u32(
                obj.get("fps"),
                24,
                1,
                120,
                "invalid_fps",
                "fps must be an integer between 1 and 120",
            )?;
            let steps = parse_bounded_u32(
                obj.get("steps"),
                24,
                1,
                200,
                "invalid_steps",
                "steps must be an integer between 1 and 200",
            )?;
            let cfg = parse_bounded_f64(
                obj.get("cfg"),
                5.0,
                0.0,
                30.0,
                "invalid_cfg",
                "cfg must be a finite number between 0.0 and 30.0",
            )?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => 42u64,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let has_ref = if let Some(v) = obj.get("reference_b64")
                && !v.is_null()
            {
                let s = v
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                true
            } else {
                false
            };
            build_wan22_ti2v_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                frames,
                fps,
                steps,
                cfg,
                seed,
                has_ref.then_some("placeholder.png"),
                "dubu/wan22",
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P3_video");
            return Ok(("video".into(), model.into(), priority.into(), steps));
        }

        if model == "ltx-2.5-distilled" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x736");
            let dims = allowed_ltx25_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported LTX-2.5 size: {size_str}"),
                )
            })?;
            let frames = obj.get("frames").and_then(Value::as_u64).unwrap_or(121) as u32;
            let fps = obj.get("fps").and_then(Value::as_u64).unwrap_or(24) as u32;
            let steps = obj.get("steps").and_then(Value::as_u64).unwrap_or(8) as u32;
            let video_cfg = obj.get("cfg").and_then(Value::as_f64).unwrap_or(1.0);
            let audio_cfg = obj.get("audio_cfg").and_then(Value::as_f64).unwrap_or(1.0);
            let generate_audio = obj
                .get("generate_audio")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => 42u64,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let has_ref = if let Some(v) = obj.get("reference_b64")
                && !v.is_null()
            {
                let s = v
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                true
            } else {
                false
            };
            build_ltx25_workflow(
                &self.config.workflows_dir,
                prompt,
                obj.get("negative_prompt")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                dims.0,
                dims.1,
                frames,
                fps,
                seed,
                video_cfg,
                audio_cfg,
                generate_audio,
                has_ref.then_some("placeholder.png"),
                "dubu/ltx25",
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P3_video");
            return Ok(("video".into(), model.into(), priority.into(), steps));
        }

        if model == "minimax-h3-video" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x720");
            let dims = allowed_minimax_h3_video_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported MiniMax H3 video size: {size_str}"),
                )
            })?;
            let frames = obj.get("frames").and_then(Value::as_u64).unwrap_or(97) as u32;
            let fps = obj.get("fps").and_then(Value::as_u64).unwrap_or(24) as u32;
            let steps = obj.get("steps").and_then(Value::as_u64).unwrap_or(24) as u32;
            let cfg = obj.get("cfg").and_then(Value::as_f64).unwrap_or(5.0);
            let generate_audio = obj
                .get("generate_audio")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => 42u64,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let (lora_file, lora_strength) = self.resolve_model_lora(model, body)?;
            let has_first = if let Some(v) = obj
                .get("first_frame_b64")
                .or_else(|| obj.get("reference_b64"))
                .or_else(|| obj.get("image_b64"))
                && !v.is_null()
            {
                let s = v
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                true
            } else {
                false
            };
            let has_last = if let Some(v) = obj.get("last_frame_b64")
                && !v.is_null()
            {
                let s = v
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_last_frame_b64", ""))?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_last_frame_b64", ""))?;
                true
            } else {
                false
            };
            build_minimax_h3_video_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                frames,
                fps,
                steps,
                cfg,
                seed,
                generate_audio,
                lora_file.as_deref(),
                lora_strength,
                has_first.then_some("placeholder.png"),
                has_last.then_some("placeholder_last.png"),
                "dubu/minimax_h3_video",
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P3_video");
            return Ok(("video".into(), model.into(), priority.into(), steps));
        }

        if model == "krea-2-turbo-bf16" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1536x1024");
            if allowed_krea_size(size_str).is_none() {
                return Err(MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Krea size: {size_str}"),
                ));
            }
            let steps = parse_bounded_u32(
                obj.get("steps"),
                8,
                1,
                200,
                "invalid_steps",
                "steps must be an integer between 1 and 200",
            )?;
            let _ = parse_bounded_f64(
                obj.get("cfg"),
                1.0,
                0.0,
                30.0,
                "invalid_cfg",
                "cfg must be a finite number between 0.0 and 30.0",
            )?;
            self.resolve_model_lora(model, body)?;
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P2_image");
            return Ok(("image".into(), model.into(), priority.into(), steps));
        }

        if matches!(
            model,
            "flux-3-image-klein" | "qwen-image-2.1-turbo" | "moss-image-sft"
        ) {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1024x1024");
            if allowed_dit_image_size(size_str).is_none() {
                return Err(MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported {model} size: {size_str}"),
                ));
            }
            let default_steps = match model {
                "qwen-image-2.1-turbo" => 8,
                "flux-3-image-klein" => 15,
                _ => 25,
            };
            let steps = obj
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(default_steps) as u32;
            if matches!(model, "qwen-image-2.1-turbo" | "moss-image-sft") {
                self.resolve_model_lora(model, body)?;
            }
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P2_image");
            return Ok(("image".into(), model.into(), priority.into(), steps));
        }

        if model == "minimax-h3-image" {
            let has_any_ref = obj
                .get("references_b64")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
                || obj
                    .get("reference_b64")
                    .or_else(|| obj.get("image_b64"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
            let kind = obj
                .get("kind")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(if has_any_ref { "edit" } else { "cover" });
            if !matches!(
                kind,
                "cover" | "portrait" | "edit" | "reference" | "multiview"
            ) {
                return Err(MediaError::bad_request(
                    "invalid_kind",
                    "kind must be 'cover', 'portrait', 'edit', 'reference', or 'multiview'",
                ));
            }
            if matches!(kind, "edit" | "reference" | "multiview") {
                let size_str = obj
                    .get("size")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("1024x1024");
                if allowed_h3_size(kind, size_str).is_none() {
                    return Err(MediaError::bad_request(
                        "invalid_size",
                        format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
                    ));
                }
                let steps = parse_bounded_u32(
                    obj.get("steps"),
                    6,
                    1,
                    30,
                    "invalid_steps",
                    "steps must be an integer between 1 and 30",
                )?;
                if let Some(v) = obj.get("seed")
                    && !v.is_null()
                    && v.as_u64().is_none()
                {
                    return Err(MediaError::bad_request("invalid_seed", "invalid_seed"));
                }
                if let Some(arr) = obj.get("references_b64").and_then(Value::as_array) {
                    if arr.len() > 16 {
                        return Err(MediaError::bad_request(
                            "too_many_references",
                            "MiniMax H3 supports at most 16 reference images",
                        ));
                    }
                    for item in arr {
                        let s = item
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                        BASE64
                            .decode(s)
                            .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                    }
                } else if let Some(v) = obj.get("reference_b64").or_else(|| obj.get("image_b64"))
                    && !v.is_null()
                {
                    let s = v
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                    BASE64
                        .decode(s)
                        .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                }
                let priority = obj
                    .get("priority")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("P2_image");
                return Ok(("image".into(), model.into(), priority.into(), steps));
            }
            let default_size = if kind == "cover" {
                "1536x1152"
            } else {
                "1152x1536"
            };
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(default_size);
            if allowed_h3_size(kind, size_str).is_none() {
                return Err(MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
                ));
            }
            if let Some(v) = obj.get("seed")
                && !v.is_null()
                && v.as_u64().is_none()
            {
                return Err(MediaError::bad_request("invalid_seed", "invalid_seed"));
            }
            if kind == "portrait" {
                let s = obj
                    .get("reference_b64")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        MediaError::bad_request(
                            "missing_reference",
                            "Portraits require reference_b64",
                        )
                    })?;
                BASE64
                    .decode(s)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
            } else if obj.get("reference_b64").is_some_and(|v| !v.is_null()) {
                return Err(MediaError::bad_request(
                    "unexpected_reference",
                    "Covers do not accept reference_b64",
                ));
            }
            let priority = obj
                .get("priority")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("P2_image");
            return Ok(("image".into(), model.into(), priority.into(), 6));
        }

        Err(MediaError::bad_request(
            "unknown_model",
            format!("Unsupported media model: {model:?}"),
        ))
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

    pub fn get_media_artifact(
        &self,
        job_id: &str,
    ) -> Result<(Vec<u8>, String, String), MediaError> {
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
        let path = Path::new(path_str);
        if !path.is_file() {
            return Err(MediaError::not_found("artifact_missing", ""));
        }
        let raw = std::fs::read(path)
            .map_err(|e| MediaError::bad_gateway("artifact_read_error", e.to_string()))?;
        Ok((
            raw,
            job.artifact_mime
                .unwrap_or_else(|| "application/octet-stream".to_owned()),
            job.artifact_sha256.unwrap_or_default(),
        ))
    }

    async fn build_media_job_graph(
        &self,
        job_id: &str,
        payload: &Value,
    ) -> Result<(String, Value), MediaError> {
        let model = payload
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        if model == "wan2.2-ti2v-5b" {
            let size_str = payload
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x704");
            let dims = allowed_wan22_size(size_str)
                .ok_or_else(|| MediaError::bad_request("invalid_size", ""))?;
            let mut ref_uploaded = None;
            if let Some(ref_b64) = payload.get("reference_b64").and_then(Value::as_str)
                && !ref_b64.is_empty()
            {
                let ref_bytes = BASE64
                    .decode(ref_b64)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                let ref_name = payload
                    .get("reference_filename")
                    .and_then(Value::as_str)
                    .unwrap_or("reference.png");
                ref_uploaded = Some(self.comfy.upload_image(ref_name, ref_bytes).await?);
            }
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-video:wan22:{job_id}").as_bytes(),
            )
            .to_string();
            let prompt = payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let graph = build_wan22_ti2v_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                payload
                    .get("frames")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(121),
                payload
                    .get("fps")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(24),
                payload
                    .get("steps")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(24),
                payload.get("cfg").and_then(Value::as_f64).unwrap_or(5.0),
                payload.get("seed").and_then(Value::as_u64).unwrap_or(42),
                ref_uploaded.as_deref(),
                &format!("dubu/wan22/{job_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            return Ok((prompt_id, graph));
        }

        if model == "ltx-2.5-distilled" {
            let size_str = payload
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x736");
            let dims = allowed_ltx25_size(size_str)
                .ok_or_else(|| MediaError::bad_request("invalid_size", ""))?;
            let ref_uploaded = payload
                .as_object()
                .map(|o| self.upload_optional_reference(o));
            let ref_uploaded = match ref_uploaded {
                Some(fut) => fut.await?,
                None => None,
            };
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-video:ltx25:{job_id}").as_bytes(),
            )
            .to_string();
            let prompt = payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let graph = build_ltx25_workflow(
                &self.config.workflows_dir,
                prompt,
                payload
                    .get("negative_prompt")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                dims.0,
                dims.1,
                payload.get("frames").and_then(Value::as_u64).unwrap_or(121) as u32,
                payload.get("fps").and_then(Value::as_u64).unwrap_or(24) as u32,
                payload.get("seed").and_then(Value::as_u64).unwrap_or(42),
                payload.get("cfg").and_then(Value::as_f64).unwrap_or(1.0),
                payload
                    .get("audio_cfg")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0),
                payload
                    .get("generate_audio")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                ref_uploaded.as_deref(),
                &format!("dubu/ltx25/{job_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            return Ok((prompt_id, graph));
        }

        if model == "minimax-h3-video" {
            let size_str = payload
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1280x720");
            let dims = allowed_minimax_h3_video_size(size_str)
                .ok_or_else(|| MediaError::bad_request("invalid_size", ""))?;
            let ref_uploaded = if let Some(first_b64) = payload
                .get("first_frame_b64")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let bytes = BASE64
                    .decode(first_b64)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                Some(self.comfy.upload_image("first_frame.png", bytes).await?)
            } else {
                match payload.as_object() {
                    Some(o) => self.upload_optional_reference(o).await?,
                    None => None,
                }
            };
            let last_uploaded = if let Some(b64) = payload
                .get("last_frame_b64")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let bytes = BASE64
                    .decode(b64)
                    .map_err(|_| MediaError::bad_request("invalid_last_frame_b64", ""))?;
                Some(self.comfy.upload_image("last_frame.png", bytes).await?)
            } else {
                None
            };
            let (lora_file, lora_strength) = self.resolve_model_lora(model, payload)?;
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-video:minimax_h3:{job_id}").as_bytes(),
            )
            .to_string();
            let prompt = payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let graph = build_minimax_h3_video_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                payload.get("frames").and_then(Value::as_u64).unwrap_or(97) as u32,
                payload.get("fps").and_then(Value::as_u64).unwrap_or(24) as u32,
                payload.get("steps").and_then(Value::as_u64).unwrap_or(24) as u32,
                payload.get("cfg").and_then(Value::as_f64).unwrap_or(5.0),
                payload.get("seed").and_then(Value::as_u64).unwrap_or(42),
                payload
                    .get("generate_audio")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                lora_file.as_deref(),
                lora_strength,
                ref_uploaded.as_deref(),
                last_uploaded.as_deref(),
                &format!("dubu/minimax_h3_video/{job_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_video_request", e.to_string()))?;
            return Ok((prompt_id, graph));
        }

        let (prompt_id, graph, _, _) = self.prepare_image_request(payload).await?;
        Ok((prompt_id, graph))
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
            // Probe before claiming. An unavailable endpoint must never drain the queue.
            if !matches!(self.comfy.queue_idle().await, Ok(true)) {
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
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
            Err(err) => {
                let _ = self.job_store.transition(
                    job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some("artifact_commit_failed".into()),
                        error_message: Some(err.to_string()),
                        ..TransitionPatch::default()
                    },
                );
            }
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
            let _ = self.job_store.transition(
                &job_id,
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
                        &job_id,
                        JobStatus::VaeDecode,
                        TransitionPatch {
                            step_current: Some(job.step_total),
                            ..TransitionPatch::default()
                        },
                    );
                    self.commit_and_finish(&job_id, &bytes, ext, mime).await;
                }
                Err(err) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some(err.code.to_owned()),
                            error_message: Some(err.message),
                            ..TransitionPatch::default()
                        },
                    );
                }
            }
            return;
        }

        if job.media_type == "stt" {
            let _ = self.job_store.transition(
                &job_id,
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
                        &job_id,
                        JobStatus::VaeDecode,
                        TransitionPatch {
                            step_current: Some(job.step_total),
                            ..TransitionPatch::default()
                        },
                    );
                    self.commit_and_finish(&job_id, &bytes, ext, mime.to_owned())
                        .await;
                }
                Err(err) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some(err.code.to_owned()),
                            error_message: Some(err.message),
                            ..TransitionPatch::default()
                        },
                    );
                }
            }
            return;
        }

        let (prompt_id, graph) = match self.build_media_job_graph(&job_id, &job.payload).await {
            Ok(v) => v,
            Err(err) => {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some(err.code.to_owned()),
                        error_message: Some(err.message),
                        ..TransitionPatch::default()
                    },
                );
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
            self.comfy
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
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some(err.code.to_owned()),
                        error_message: Some(err.message),
                        ..TransitionPatch::default()
                    },
                );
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
            if rendered.filename.to_ascii_lowercase().ends_with(".mp4") {
                self.commit_and_finish(&job_id, &rendered.bytes, "mp4", "video/mp4".into())
                    .await;
                return;
            }
            let _ = self.job_store.transition(
                &job_id,
                JobStatus::Transcoding,
                TransitionPatch::default(),
            );
            let scratch = match self.job_store.scratch_dir(&job_id) {
                Ok(dir) => dir,
                Err(err) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_scratch_failed".into()),
                            error_message: Some(err.to_string()),
                            ..TransitionPatch::default()
                        },
                    );
                    return;
                }
            };
            let raw_ext = Path::new(&rendered.filename)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("webp");
            let raw_path = scratch.join(format!("raw.{raw_ext}"));
            if let Err(err) = std::fs::write(&raw_path, &rendered.bytes) {
                let _ = self.job_store.transition(
                    &job_id,
                    JobStatus::Failed,
                    TransitionPatch {
                        error_code: Some("transcode_write_failed".into()),
                        error_message: Some(err.to_string()),
                        ..TransitionPatch::default()
                    },
                );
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
                tokio::task::spawn_blocking(move || {
                    transcode_to_mp4_atomic(
                        &raw_path,
                        &scratch,
                        &final_mp4,
                        &render_device,
                        VCN_CODEC_ORDER,
                        fps,
                        22,
                    )
                }),
            )
            .await;
            match transcode_res {
                Ok(Ok(Ok(report))) => {
                    if self.job_store.is_cancel_requested(&job_id) {
                        let _ = std::fs::remove_file(&report.path);
                        let _ = self.job_store.transition(
                            &job_id,
                            JobStatus::Cancelled,
                            TransitionPatch::default(),
                        );
                        return;
                    }
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Succeeded,
                        TransitionPatch {
                            artifact_path: Some(report.path),
                            artifact_sha256: Some(report.sha256),
                            artifact_mime: Some("video/mp4".into()),
                            ..TransitionPatch::default()
                        },
                    );
                }
                Ok(Ok(Err(err))) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_failed".into()),
                            error_message: Some(err.to_string()),
                            ..TransitionPatch::default()
                        },
                    );
                }
                Ok(Err(join_err)) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_panicked".into()),
                            error_message: Some(join_err.to_string()),
                            ..TransitionPatch::default()
                        },
                    );
                }
                Err(_) => {
                    let _ = self.job_store.transition(
                        &job_id,
                        JobStatus::Failed,
                        TransitionPatch {
                            error_code: Some("transcode_timeout".into()),
                            error_message: Some("ffmpeg transcode timed out after 600s".into()),
                            ..TransitionPatch::default()
                        },
                    );
                }
            }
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
}
