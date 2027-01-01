use crate::media::audio::{MusicRequest, SttRequest, TtsRequest};
use crate::media::errors::MediaError;
use crate::media::workflows::{
    allowed_dit_image_size, allowed_h3_size, allowed_krea_size, allowed_ltx25_size,
    allowed_minimax_h3_video_size, allowed_wan22_size, build_ltx25_workflow,
    build_minimax_h3_video_workflow, build_wan22_ti2v_workflow,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Map, Value};

use super::*;

fn priority_or<'a>(obj: &'a Map<String, Value>, default: &'a str) -> String {
    obj.get("priority")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
        .into()
}

fn size_or<'a>(obj: &'a Map<String, Value>, default: &'a str) -> &'a str {
    obj.get("size")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
}

fn parse_optional_seed(obj: &Map<String, Value>) -> Result<u64, MediaError> {
    match obj.get("seed") {
        None | Some(Value::Null) => Ok(42u64),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed")),
    }
}

fn decode_b64_value(val: &Value, code: &'static str) -> Result<(), MediaError> {
    let s = val
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MediaError::bad_request(code, ""))?;
    BASE64
        .decode(s)
        .map_err(|_| MediaError::bad_request(code, ""))?;
    Ok(())
}

fn has_valid_optional_b64(val: Option<&Value>, code: &'static str) -> Result<bool, MediaError> {
    match val {
        Some(v) if !v.is_null() => {
            decode_b64_value(v, code)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

impl MediaService {
    pub(super) fn validate_media_job_payload(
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

        if matches!(
            model,
            "zonos3-mini" | "libra-tts" | "drama-3" | "llada3-live"
        ) {
            let tts_req = TtsRequest::from_json(body)?;
            return Ok(("tts".into(), tts_req.model, priority_or(obj, "P1_audio"), 1));
        }

        if model == "groova-music" {
            let req = MusicRequest::from_json(body)?;
            return Ok((
                "music".into(),
                req.model,
                priority_or(obj, "P1_audio"),
                req.steps,
            ));
        }

        if matches!(
            model,
            "cohere-transcribe-2.0" | "cohere-transcribe-2.0-nano" | "tinyasr" | "tinyasr-en-ru-uk"
        ) {
            let stt_req = SttRequest::from_json(body, "transcribe")?;
            return Ok(("stt".into(), stt_req.model, priority_or(obj, "P1_audio"), 1));
        }

        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 8000)
            .ok_or_else(|| MediaError::bad_request("invalid_prompt", "invalid_prompt"))?;

        match model {
            "wan2.2-ti2v-5b" => self.validate_wan22(obj, model, prompt),
            "ltx-2.5-distilled" => self.validate_ltx25(obj, model, prompt),
            "minimax-h3-video" => self.validate_minimax_h3_video(body, obj, model, prompt),
            "krea-2-turbo-bf16" => self.validate_krea2(body, obj, model),
            "flux-3-image-klein"
            | "qwen-image-2.1-turbo"
            | "moss-image-sft"
            | "dreamlite2-base"
            | "dreamlite2-mobile" => self.validate_dit_image(body, obj, model),
            "minimax-h3-image" => self.validate_minimax_h3_image(obj, model),
            _ => Err(MediaError::bad_request(
                "unknown_model",
                format!("Unsupported media model: {model:?}"),
            )),
        }
    }

    fn validate_wan22(
        &self,
        obj: &Map<String, Value>,
        model: &str,
        prompt: &str,
    ) -> Result<(String, String, String, u32), MediaError> {
        let size_str = size_or(obj, "1280x704");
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
        let seed = parse_optional_seed(obj)?;
        let has_ref = has_valid_optional_b64(obj.get("reference_b64"), "invalid_reference_b64")?;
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
        Ok((
            "video".into(),
            model.into(),
            priority_or(obj, "P3_video"),
            steps,
        ))
    }

    fn validate_ltx25(
        &self,
        obj: &Map<String, Value>,
        model: &str,
        prompt: &str,
    ) -> Result<(String, String, String, u32), MediaError> {
        let size_str = size_or(obj, "1280x736");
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
        let seed = parse_optional_seed(obj)?;
        let has_ref = has_valid_optional_b64(obj.get("reference_b64"), "invalid_reference_b64")?;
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
        Ok((
            "video".into(),
            model.into(),
            priority_or(obj, "P3_video"),
            steps,
        ))
    }

    fn validate_minimax_h3_video(
        &self,
        body: &Value,
        obj: &Map<String, Value>,
        model: &str,
        prompt: &str,
    ) -> Result<(String, String, String, u32), MediaError> {
        let size_str = size_or(obj, "1280x720");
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
        let seed = parse_optional_seed(obj)?;
        let (lora_file, lora_strength) = self.resolve_model_lora(model, body)?;
        let has_first = has_valid_optional_b64(
            obj.get("first_frame_b64")
                .or_else(|| obj.get("reference_b64"))
                .or_else(|| obj.get("image_b64")),
            "invalid_reference_b64",
        )?;
        let has_last = has_valid_optional_b64(obj.get("last_frame_b64"), "invalid_last_frame_b64")?;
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
        Ok((
            "video".into(),
            model.into(),
            priority_or(obj, "P3_video"),
            steps,
        ))
    }

    fn validate_krea2(
        &self,
        body: &Value,
        obj: &Map<String, Value>,
        model: &str,
    ) -> Result<(String, String, String, u32), MediaError> {
        let size_str = size_or(obj, "1536x1024");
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
        Ok((
            "image".into(),
            model.into(),
            priority_or(obj, "P2_image"),
            steps,
        ))
    }

    fn validate_dit_image(
        &self,
        body: &Value,
        obj: &Map<String, Value>,
        model: &str,
    ) -> Result<(String, String, String, u32), MediaError> {
        let size_str = size_or(obj, "1024x1024");
        if allowed_dit_image_size(size_str).is_none() {
            return Err(MediaError::bad_request(
                "invalid_size",
                format!("Unsupported {model} size: {size_str}"),
            ));
        }
        let default_steps = match model {
            "dreamlite2-mobile" => 4,
            "qwen-image-2.1-turbo" => 8,
            "flux-3-image-klein" => 15,
            "dreamlite2-base" => 20,
            _ => 25,
        };
        let steps = obj
            .get("steps")
            .and_then(Value::as_u64)
            .unwrap_or(default_steps) as u32;
        if matches!(model, "qwen-image-2.1-turbo" | "moss-image-sft") {
            self.resolve_model_lora(model, body)?;
        }
        Ok((
            "image".into(),
            model.into(),
            priority_or(obj, "P2_image"),
            steps,
        ))
    }

    fn validate_minimax_h3_image(
        &self,
        obj: &Map<String, Value>,
        model: &str,
    ) -> Result<(String, String, String, u32), MediaError> {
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
            let size_str = size_or(obj, "1024x1024");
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
            let _ = parse_optional_seed(obj)?;
            if let Some(arr) = obj.get("references_b64").and_then(Value::as_array) {
                if arr.len() > 16 {
                    return Err(MediaError::bad_request(
                        "too_many_references",
                        "MiniMax H3 supports at most 16 reference images",
                    ));
                }
                for item in arr {
                    decode_b64_value(item, "invalid_reference_b64")?;
                }
            } else {
                let _ = has_valid_optional_b64(
                    obj.get("reference_b64").or_else(|| obj.get("image_b64")),
                    "invalid_reference_b64",
                )?;
            }
            return Ok((
                "image".into(),
                model.into(),
                priority_or(obj, "P2_image"),
                steps,
            ));
        }
        let default_size = if kind == "cover" {
            "1536x1152"
        } else {
            "1152x1536"
        };
        let size_str = size_or(obj, default_size);
        if allowed_h3_size(kind, size_str).is_none() {
            return Err(MediaError::bad_request(
                "invalid_size",
                format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
            ));
        }
        let _ = parse_optional_seed(obj)?;
        if kind == "portrait" {
            let val = obj
                .get("reference_b64")
                .filter(|v| v.as_str().is_some_and(|s| !s.is_empty()))
                .ok_or_else(|| {
                    MediaError::bad_request("missing_reference", "Portraits require reference_b64")
                })?;
            decode_b64_value(val, "invalid_reference_b64")?;
        } else if obj.get("reference_b64").is_some_and(|v| !v.is_null()) {
            return Err(MediaError::bad_request(
                "unexpected_reference",
                "Covers do not accept reference_b64",
            ));
        }
        Ok((
            "image".into(),
            model.into(),
            priority_or(obj, "P2_image"),
            6,
        ))
    }
}
