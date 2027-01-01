use crate::media::errors::MediaError;
use crate::media::workflows::{
    allowed_ltx25_size, allowed_minimax_h3_video_size, allowed_wan22_size, build_ltx25_workflow,
    build_minimax_h3_video_workflow, build_wan22_ti2v_workflow,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::Value;
use uuid::Uuid;

use super::*;

impl MediaService {
    pub(super) async fn build_media_job_graph(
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
                let comfy = self.require_comfy()?;
                ref_uploaded = Some(comfy.upload_image(ref_name, ref_bytes).await?);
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
            let mut graph = build_wan22_ti2v_workflow(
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
            self.apply_request_speed_optimizations(model, payload, &mut graph);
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
            let mut graph = build_ltx25_workflow(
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
            self.apply_request_speed_optimizations(model, payload, &mut graph);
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
                Some(
                    self.require_comfy()?
                        .upload_image("first_frame.png", bytes)
                        .await?,
                )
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
                Some(
                    self.require_comfy()?
                        .upload_image("last_frame.png", bytes)
                        .await?,
                )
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
            let mut graph = build_minimax_h3_video_workflow(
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
            self.apply_request_speed_optimizations(model, payload, &mut graph);
            return Ok((prompt_id, graph));
        }

        let (prompt_id, mut graph, _, _) = self.prepare_image_request(payload).await?;
        self.apply_request_speed_optimizations(model, payload, &mut graph);
        Ok((prompt_id, graph))
    }
}
