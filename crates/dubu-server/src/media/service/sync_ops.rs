use crate::media::audio::{
    MusicRequest, SttRequest, TranscriptResult, TtsRequest, format_stt_response,
};
use crate::media::errors::MediaError;
use crate::media::jobs::atomic_write_bytes;
use crate::media::workflows::{
    allowed_dit_image_size, allowed_h3_size, allowed_krea_size, build_dreamlite2_workflow,
    build_flux3_klein_workflow, build_groova_music_workflow, build_krea2_workflow,
    build_minimax_h3_multi_ref_workflow, build_minimax_h3_workflow, build_moss_image_workflow,
    build_qwen_image_2_1_workflow, build_stt_workflow, build_tts_workflow, canonical_digest,
    sha256_bytes,
};
use anyhow::Result;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Value, json};
use uuid::Uuid;

use super::*;

impl MediaService {
    fn acquire_sync_slot(&self) -> Result<tokio::sync::SemaphorePermit<'_>, MediaError> {
        self.sync_slots.try_acquire().map_err(|_| {
            MediaError::new(
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                "media_queue_full",
                "Too many synchronous requests",
            )
        })
    }

    pub(super) async fn upload_optional_reference(
        &self,
        obj: &serde_json::Map<String, Value>,
    ) -> Result<Option<String>, MediaError> {
        let comfy = self.require_comfy()?;
        self.upload_optional_reference_on(comfy, obj).await
    }

    pub(super) async fn upload_optional_reference_on(
        &self,
        client: &crate::media::comfyui::ComfyClient,
        obj: &serde_json::Map<String, Value>,
    ) -> Result<Option<String>, MediaError> {
        let Some(ref_b64) = obj
            .get("reference_b64")
            .or_else(|| obj.get("image_b64"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return Ok(None);
        };
        let ref_bytes = BASE64
            .decode(ref_b64)
            .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
        let ref_name = obj
            .get("reference_filename")
            .and_then(Value::as_str)
            .unwrap_or("reference.png");
        Ok(Some(client.upload_image(ref_name, ref_bytes).await?))
    }

    pub(super) async fn upload_reference_list_on(
        &self,
        client: &crate::media::comfyui::ComfyClient,
        obj: &serde_json::Map<String, Value>,
    ) -> Result<Vec<String>, MediaError> {
        if let Some(arr) = obj.get("references_b64").and_then(Value::as_array) {
            if arr.len() > 16 {
                return Err(MediaError::bad_request(
                    "too_many_references",
                    "MiniMax H3 supports at most 16 reference images",
                ));
            }
            let names = obj.get("reference_filenames").and_then(Value::as_array);
            let mut decoded = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let b64 = item
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MediaError::bad_request("invalid_reference_b64", ""))?;
                let bytes = BASE64
                    .decode(b64)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                let fname = names
                    .and_then(|ns| ns.get(idx))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("reference_{}.png", idx + 1));
                decoded.push((fname, bytes));
            }
            let uploaded = futures_util::future::try_join_all(
                decoded
                    .into_iter()
                    .map(|(fname, bytes)| async move { client.upload_image(&fname, bytes).await }),
            )
            .await?;
            return Ok(uploaded);
        }
        if let Some(single) = self.upload_optional_reference_on(client, obj).await? {
            return Ok(vec![single]);
        }
        Ok(Vec::new())
    }

    pub(super) async fn prepare_image_request(
        &self,
        body: &Value,
    ) -> Result<(String, Value, u64, Value), MediaError> {
        let comfy = self.require_comfy()?;
        self.prepare_image_request_on(comfy, body).await
    }

    pub(super) async fn prepare_image_request_on(
        &self,
        client: &crate::media::comfyui::ComfyClient,
        body: &Value,
    ) -> Result<(String, Value, u64, Value), MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "invalid_json"))?;
        if obj.get("n").and_then(Value::as_u64).unwrap_or(1) != 1 {
            return Err(MediaError::bad_request(
                "invalid_n",
                "Only n=1 is supported",
            ));
        }
        let fmt = obj
            .get("response_format")
            .and_then(Value::as_str)
            .unwrap_or("b64_json");
        if fmt != "b64_json" {
            return Err(MediaError::bad_request(
                "invalid_response_format",
                "Only response_format='b64_json' is supported",
            ));
        }
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 8000)
            .ok_or_else(|| MediaError::bad_request("invalid_prompt", "invalid_prompt"))?;

        let request_id = match obj.get("request_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if is_hex64(s) => Some(s.as_str()),
            _ => {
                return Err(MediaError::bad_request(
                    "invalid_request_id",
                    "request_id must be 64 lowercase hex chars",
                ));
            }
        };

        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        self.ensure_model_enabled(model)?;
        let payload_hash = canonical_digest(body);

        if model == "krea-2-turbo-bf16" {
            if let Some(wf_sha) = obj.get("workflow_sha256").and_then(Value::as_str)
                && !wf_sha.is_empty()
                && wf_sha != self.krea_workflow_sha
            {
                return Err(MediaError::bad_request(
                    "workflow_sha256_mismatch",
                    "workflow_sha256_mismatch",
                ));
            }
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1536x1024");
            let dims = allowed_krea_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Krea size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let steps = parse_bounded_u32(
                obj.get("steps"),
                8,
                1,
                200,
                "invalid_steps",
                "steps must be an integer between 1 and 200",
            )?;
            let cfg = parse_bounded_f64(
                obj.get("cfg"),
                1.0,
                0.0,
                30.0,
                "invalid_cfg",
                "cfg must be a finite number between 0.0 and 30.0",
            )?;
            let (lora_file, lora_strength) = self.resolve_model_lora(model, body)?;
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:krea2:{key}").as_bytes(),
            )
            .to_string();
            let graph = build_krea2_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                seed,
                steps,
                cfg,
                lora_file.as_deref(),
                lora_strength,
                &format!("dubu/krea2/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_krea_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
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
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:h3:{key}").as_bytes(),
            )
            .to_string();
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => 42u64,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            if matches!(kind, "edit" | "reference" | "multiview") {
                let size_str = obj
                    .get("size")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("1024x1024");
                let dims = allowed_h3_size(kind, size_str).ok_or_else(|| {
                    MediaError::bad_request(
                        "invalid_size",
                        format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
                    )
                })?;
                let steps = parse_bounded_u32(
                    obj.get("steps"),
                    6,
                    1,
                    30,
                    "invalid_steps",
                    "steps must be an integer between 1 and 30",
                )?;
                let refs = self.upload_reference_list_on(client, obj).await?;
                let graph = build_minimax_h3_multi_ref_workflow(
                    &self.config.workflows_dir,
                    prompt,
                    dims.0,
                    dims.1,
                    seed,
                    steps,
                    &refs,
                    &format!("dubu/minimax_h3/{kind}/{prompt_id}"),
                )
                .map_err(|e| MediaError::bad_request("invalid_h3_request", e.to_string()))?;
                let meta = json!({
                    "model": model,
                    "kind": kind,
                    "size": size_str,
                    "seed": seed,
                    "steps": steps,
                    "reference_count": refs.len(),
                    "prompt_id": prompt_id,
                });
                return Ok((prompt_id, graph, seed, meta));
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
            let dims = allowed_h3_size(kind, size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported MiniMax H3 {kind} size: {size_str}"),
                )
            })?;
            let mut ref_uploaded = None;
            if kind == "portrait" {
                let ref_b64 = obj
                    .get("reference_b64")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        MediaError::bad_request(
                            "missing_reference",
                            "Portraits require reference_b64",
                        )
                    })?;
                let ref_bytes = BASE64
                    .decode(ref_b64)
                    .map_err(|_| MediaError::bad_request("invalid_reference_b64", ""))?;
                let ref_name = obj
                    .get("reference_filename")
                    .and_then(Value::as_str)
                    .unwrap_or("reference.png");
                ref_uploaded = Some(client.upload_image(ref_name, ref_bytes).await?);
            } else if obj.get("reference_b64").is_some_and(|v| !v.is_null()) {
                return Err(MediaError::bad_request(
                    "unexpected_reference",
                    "Covers do not accept reference_b64",
                ));
            }
            let graph = build_minimax_h3_workflow(
                &self.config.workflows_dir,
                prompt,
                kind,
                seed,
                Some(dims.0),
                Some(dims.1),
                ref_uploaded.as_deref(),
                Some(&format!("flowy/{kind}/{prompt_id}")),
            )
            .map_err(|e| MediaError::bad_request("invalid_h3_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "kind": kind,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        if matches!(model, "dreamlite2-base" | "dreamlite2-mobile") {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1024x1024");
            let dims = allowed_dit_image_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported DreamLite2 size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let is_mobile = model == "dreamlite2-mobile";
            let steps = obj
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(if is_mobile { 4 } else { 20 }) as u32;
            let cfg = obj
                .get("cfg")
                .and_then(Value::as_f64)
                .unwrap_or(if is_mobile { 1.0 } else { 4.5 });
            let denoise = obj.get("denoise").and_then(Value::as_f64).unwrap_or(1.0);
            let neg = obj
                .get("negative_prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let ref_uploaded = self.upload_optional_reference_on(client, obj).await?;
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:{model}:{key}").as_bytes(),
            )
            .to_string();
            let graph = build_dreamlite2_workflow(
                &self.config.workflows_dir,
                model,
                prompt,
                neg,
                dims.0,
                dims.1,
                seed,
                steps,
                cfg,
                denoise,
                ref_uploaded.as_deref(),
                &format!("dubu/{model}/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_dreamlite2_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        if model == "flux-3-image-klein" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1024x1024");
            let dims = allowed_dit_image_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported FLUX.3 Klein size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let steps = obj.get("steps").and_then(Value::as_u64).unwrap_or(15) as u32;
            let cfg = obj.get("cfg").and_then(Value::as_f64).unwrap_or(1.0);
            let denoise = obj.get("denoise").and_then(Value::as_f64).unwrap_or(0.75);
            let neg = obj
                .get("negative_prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let ref_uploaded = self.upload_optional_reference_on(client, obj).await?;
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:flux3:{key}").as_bytes(),
            )
            .to_string();
            let graph = build_flux3_klein_workflow(
                &self.config.workflows_dir,
                prompt,
                neg,
                dims.0,
                dims.1,
                seed,
                steps,
                cfg,
                denoise,
                ref_uploaded.as_deref(),
                &format!("dubu/flux3/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_flux3_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        if model == "qwen-image-2.1-turbo" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1024x1024");
            let dims = allowed_dit_image_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported Qwen-Image 2.1 size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let steps = obj.get("steps").and_then(Value::as_u64).unwrap_or(8) as u32;
            let cfg = obj.get("cfg").and_then(Value::as_f64).unwrap_or(1.0);
            let denoise = obj.get("denoise").and_then(Value::as_f64).unwrap_or(0.75);
            let (lora_file, lora_strength) = self.resolve_model_lora(model, body)?;
            let ref_uploaded = self.upload_optional_reference_on(client, obj).await?;
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:qwen21:{key}").as_bytes(),
            )
            .to_string();
            let graph = build_qwen_image_2_1_workflow(
                &self.config.workflows_dir,
                prompt,
                dims.0,
                dims.1,
                seed,
                steps,
                cfg,
                denoise,
                lora_file.as_deref(),
                lora_strength,
                ref_uploaded.as_deref(),
                &format!("dubu/qwen_image_2_1/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_qwen_image_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        if model == "moss-image-sft" {
            let size_str = obj
                .get("size")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("1024x1024");
            let dims = allowed_dit_image_size(size_str).ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_size",
                    format!("Unsupported MOSS-Image size: {size_str}"),
                )
            })?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let steps = obj.get("steps").and_then(Value::as_u64).unwrap_or(25) as u32;
            let cfg = obj.get("cfg").and_then(Value::as_f64).unwrap_or(2.5);
            let denoise = obj.get("denoise").and_then(Value::as_f64).unwrap_or(0.75);
            let neg = obj
                .get("negative_prompt")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let (lora_file, lora_strength) = self.resolve_model_lora(model, body)?;
            let ref_uploaded = self.upload_optional_reference_on(client, obj).await?;
            let key = request_id.unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:moss:{key}").as_bytes(),
            )
            .to_string();
            let graph = build_moss_image_workflow(
                &self.config.workflows_dir,
                prompt,
                neg,
                dims.0,
                dims.1,
                seed,
                steps,
                cfg,
                denoise,
                lora_file.as_deref(),
                lora_strength,
                ref_uploaded.as_deref(),
                &format!("dubu/moss_image/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_moss_request", e.to_string()))?;
            let meta = json!({
                "model": model,
                "size": size_str,
                "seed": seed,
                "prompt_id": prompt_id,
            });
            return Ok((prompt_id, graph, seed, meta));
        }

        Err(MediaError::bad_request(
            "unknown_model",
            format!("Unsupported image model: {model:?}"),
        ))
    }

    fn check_admission(&self, model: &str) -> Result<(), MediaError> {
        if let Some(hook) = &self.admission_hook
            && let Err((reason, _gtt)) = hook(model)
        {
            return Err(MediaError::unavailable(
                "admission_denied",
                format!("Unified-memory/thermal admission denied: {reason}"),
            ));
        }
        Ok(())
    }

    fn read_cached_sync_generation(
        &self,
        req_id: &str,
        payload_hash: &str,
    ) -> Result<Option<Value>, MediaError> {
        let record_path = self.config.state_dir.join(format!("{req_id}.json"));
        let image_path = self.config.state_dir.join(format!("{req_id}.png"));
        if !record_path.is_file() {
            return Ok(None);
        }
        let record: Value = serde_json::from_str(
            &std::fs::read_to_string(&record_path)
                .map_err(|e| MediaError::bad_gateway("state_read_error", e.to_string()))?,
        )
        .map_err(|e| MediaError::bad_gateway("state_read_error", e.to_string()))?;
        if record.get("payload_sha256").and_then(Value::as_str) != Some(payload_hash) {
            return Err(MediaError::conflict("image_request_id_conflict", ""));
        }
        if record.get("state").and_then(Value::as_str) == Some("completed") && image_path.is_file()
        {
            let raw = std::fs::read(&image_path)
                .map_err(|e| MediaError::bad_gateway("state_read_error", e.to_string()))?;
            let digest = sha256_bytes(&raw);
            if Some(digest.as_str()) != record.get("output_sha256").and_then(Value::as_str) {
                return Err(MediaError::conflict("image_output_changed", ""));
            }
            return Ok(Some(json!({
                "data": [{
                    "b64_json": BASE64.encode(&raw),
                    "seed": record["seed"],
                    "sha256": digest,
                    "prompt_id": record["prompt_id"],
                    "request_id": req_id,
                }]
            })));
        }
        Ok(None)
    }

    pub async fn generate(&self, body: Value) -> Result<Value, MediaError> {
        let request_id = body
            .get("request_id")
            .and_then(Value::as_str)
            .filter(|s| is_hex64(s))
            .map(str::to_owned);
        let payload_hash = canonical_digest(&body);

        if let Some(ref req_id) = request_id
            && let Some(cached) = self.read_cached_sync_generation(req_id, &payload_hash)?
        {
            return Ok(cached);
        }

        let model_for_admission = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("krea-2-turbo-bf16");
        self.ensure_model_enabled(model_for_admission)?;
        self.check_admission(model_for_admission)?;

        let _slot = self.acquire_sync_slot()?;
        if let Some(backend) = self.resolve_backend(MediaModality::Image, model_for_admission)? {
            let obj = body
                .as_object()
                .ok_or_else(|| MediaError::bad_request("invalid_json", "invalid_json"))?;
            let _prompt = obj
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty() && s.len() <= 8000)
                .ok_or_else(|| MediaError::bad_request("invalid_prompt", "invalid_prompt"))?;
            let seed = match obj.get("seed") {
                None | Some(Value::Null) => u64::from_str_radix(&payload_hash[..15], 16)
                    .map_err(|_| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| MediaError::bad_request("invalid_seed", "invalid_seed"))?,
            };
            let key = request_id.as_deref().unwrap_or(payload_hash.as_str());
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-image:{}:{key}", backend.id()).as_bytes(),
            )
            .to_string();
            let artifact = backend.generate_image(model_for_admission, &body).await?;
            let out_sha = sha256_bytes(&artifact.bytes);
            if let Some(ref req_id) = request_id {
                atomic_write_bytes(
                    &self.config.state_dir.join(format!("{req_id}.png")),
                    &artifact.bytes,
                )
                .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
                let rec = json!({
                    "model": model_for_admission,
                    "backend": backend.id(),
                    "payload_sha256": payload_hash,
                    "prompt_id": prompt_id,
                    "seed": seed,
                    "output_sha256": out_sha,
                    "state": "completed",
                });
                let bytes = serde_json::to_vec_pretty(&rec)
                    .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
                atomic_write_bytes(
                    &self.config.state_dir.join(format!("{req_id}.json")),
                    &bytes,
                )
                .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            }
            let mut item = json!({
                "b64_json": BASE64.encode(&artifact.bytes),
                "seed": seed,
                "sha256": out_sha,
                "prompt_id": prompt_id,
                "backend": backend.id(),
            });
            if let Some(req_id) = request_id {
                item["request_id"] = json!(req_id);
            }
            if !artifact.metadata.is_null() {
                item["metadata"] = artifact.metadata;
            }
            return Ok(json!({ "data": [item] }));
        }

        let multi_worker = self.worker_pool.len() > 1;
        // Single-worker deployments serialize on `render_lock`; multi-worker pools dispatch
        // concurrently across workers with model/text-encoder affinity.
        let _single_guard = if !multi_worker {
            Some(self.render_lock.lock().await)
        } else {
            None
        };
        if let Some(ref req_id) = request_id
            && let Some(cached) = self.read_cached_sync_generation(req_id, &payload_hash)?
        {
            return Ok(cached);
        }
        let affinity = self.encoder_cache.preferred_worker(model_for_admission);
        let worker_lease = self.worker_pool.acquire_worker(affinity);
        let worker_client = worker_lease.client.clone();
        if !worker_client.queue_idle().await? {
            return Err(MediaError::unavailable("image_worker_busy", ""));
        }
        let (prompt_id, mut graph, seed, meta) =
            self.prepare_image_request_on(&worker_client, &body).await?;
        self.apply_request_speed_optimizations(model_for_admission, &body, &mut graph);
        let prompt_txt = body
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let neg_txt = body
            .get("negative_prompt")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let _prompt_cache_hit = self.encoder_cache.record_prompt(
            model_for_admission,
            prompt_txt,
            neg_txt,
            worker_lease.worker_idx,
        );
        if let Some(ref req_id) = request_id {
            let mut rec = meta.as_object().cloned().unwrap_or_default();
            rec.insert("payload_sha256".into(), json!(payload_hash));
            rec.insert("prompt_id".into(), json!(prompt_id));
            rec.insert("seed".into(), json!(seed));
            rec.insert("state".into(), json!("submitted"));
            let bytes = serde_json::to_vec_pretty(&Value::Object(rec))
                .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            atomic_write_bytes(
                &self.config.state_dir.join(format!("{req_id}.json")),
                &bytes,
            )
            .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
        }
        let mut drop_guard = SyncRenderDropGuard {
            comfy: worker_client.clone(),
            prompt_id: prompt_id.clone(),
            armed: true,
        };
        let rendered = worker_client
            .render_media(&prompt_id, &graph, || false)
            .await?;
        drop_guard.disarm();
        let out_sha = sha256_bytes(&rendered.bytes);
        if let Some(ref req_id) = request_id {
            atomic_write_bytes(
                &self.config.state_dir.join(format!("{req_id}.png")),
                &rendered.bytes,
            )
            .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            let mut rec = meta.as_object().cloned().unwrap_or_default();
            rec.insert("payload_sha256".into(), json!(payload_hash));
            rec.insert("prompt_id".into(), json!(prompt_id));
            rec.insert("seed".into(), json!(seed));
            rec.insert("output_sha256".into(), json!(out_sha));
            rec.insert("state".into(), json!("completed"));
            let bytes = serde_json::to_vec_pretty(&Value::Object(rec))
                .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
            atomic_write_bytes(
                &self.config.state_dir.join(format!("{req_id}.json")),
                &bytes,
            )
            .map_err(|e| MediaError::bad_gateway("state_write_error", e.to_string()))?;
        }
        let mut item = json!({
            "b64_json": BASE64.encode(&rendered.bytes),
            "seed": seed,
            "sha256": out_sha,
            "prompt_id": prompt_id,
        });
        if let Some(req_id) = request_id {
            item["request_id"] = json!(req_id);
        }
        Ok(json!({ "data": [item] }))
    }

    pub async fn edit_image(&self, mut body: Value) -> Result<Value, MediaError> {
        let Some(obj) = body.as_object_mut() else {
            return Err(MediaError::bad_request("invalid_json", "invalid_json"));
        };
        let has_ref = obj
            .get("references_b64")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
            || obj
                .get("reference_b64")
                .or_else(|| obj.get("image_b64"))
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
        if !has_ref {
            return Err(MediaError::bad_request(
                "missing_reference",
                "Image editing requires 'image' (multipart), 'reference_b64', or 'references_b64'",
            ));
        }
        if obj
            .get("model")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        {
            obj.insert("model".into(), json!("flux-3-image-klein"));
        }
        if obj.get("model").and_then(Value::as_str) == Some("minimax-h3-image")
            && obj
                .get("kind")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        {
            obj.insert("kind".into(), json!("edit"));
        }
        self.generate(body).await
    }

    pub async fn generate_3d(&self, body: Value) -> Result<Value, MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "invalid_json"))?;
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("minimax-h3-3d");
        self.ensure_model_enabled(model)?;
        self.check_admission(model)?;
        let _slot = self.acquire_sync_slot()?;
        let backend = self
            .backends
            .resolve(MediaModality::ThreeD, model)
            .ok_or_else(|| {
                MediaError::unavailable(
                    "three_d_backend_unavailable",
                    format!("No ready 3D backend registered for model {model:?}"),
                )
            })?;
        let artifact = backend.generate_3d(model, &body).await?;
        let sha = sha256_bytes(&artifact.bytes);
        Ok(json!({
            "data": [{
                "b64_json": BASE64.encode(&artifact.bytes),
                "filename": artifact.filename,
                "mime": artifact.mime,
                "sha256": sha,
                "model": model,
                "backend": backend.id(),
                "metadata": artifact.metadata,
            }]
        }))
    }

    pub async fn synthesize_speech(
        &self,
        body: Value,
    ) -> Result<(Vec<u8>, String, String, String), MediaError> {
        let req = TtsRequest::from_json(&body)?;
        self.ensure_model_enabled(&req.model)?;
        self.check_admission(&req.model)?;

        if let Some(backend) = self.resolve_backend(MediaModality::Tts, &req.model)? {
            let artifact = backend.synthesize_speech(&req).await?;
            let digest = sha256_bytes(&artifact.bytes);
            return Ok((artifact.bytes, artifact.mime, digest, req.model));
        }

        let bytes = if let Some(tts_url) = &self.config.tts_url {
            self.audio_client.speech(tts_url, &req).await?
        } else {
            let comfy = self.require_comfy()?;
            let _slot = self.acquire_sync_slot()?;
            let _guard = self.render_lock.lock().await;
            if !comfy.queue_idle().await? {
                return Err(MediaError::unavailable("audio_worker_busy", ""));
            }
            let ref_uploaded = match &req.reference_audio {
                Some(ref_bytes) => Some(
                    comfy
                        .upload_audio("reference.wav", ref_bytes.clone())
                        .await?,
                ),
                None => None,
            };
            let key = canonical_digest(&body);
            let prompt_id = Uuid::new_v5(
                &Uuid::NAMESPACE_URL,
                format!("dubu-tts:{}:{key}", req.model).as_bytes(),
            )
            .to_string();
            let graph = build_tts_workflow(
                &self.config.workflows_dir,
                &req.model,
                &req.input,
                &req.voice,
                &req.language,
                req.speed,
                req.emotion.as_deref(),
                req.seed,
                ref_uploaded.as_deref(),
                &format!("dubu/tts/{prompt_id}"),
            )
            .map_err(|e| MediaError::bad_request("invalid_tts_request", e.to_string()))?;
            let rendered = comfy.render_media(&prompt_id, &graph, || false).await?;
            rendered.bytes
        };
        let digest = sha256_bytes(&bytes);
        Ok((
            bytes,
            req.response_format.mime_type().to_owned(),
            digest,
            req.model,
        ))
    }

    pub async fn transcribe_audio(
        &self,
        req: SttRequest,
    ) -> Result<(Vec<u8>, &'static str), MediaError> {
        req.validate()?;
        self.ensure_model_enabled(&req.model)?;
        self.check_admission(&req.model)?;

        let transcript =
            if let Some(backend) = self.resolve_backend(MediaModality::Stt, &req.model)? {
                backend.transcribe_audio(&req).await?
            } else if let Some(stt_url) = &self.config.stt_url {
                self.audio_client.transcribe(stt_url, &req).await?
            } else {
                let comfy = self.require_comfy()?;
                let _slot = self.acquire_sync_slot()?;
                let _guard = self.render_lock.lock().await;
                if !comfy.queue_idle().await? {
                    return Err(MediaError::unavailable("audio_worker_busy", ""));
                }
                let uploaded = comfy
                    .upload_audio(&req.filename, req.audio_bytes.clone())
                    .await?;
                let prompt_id = Uuid::new_v4().to_string();
                let graph = build_stt_workflow(
                    &self.config.workflows_dir,
                    &req.model,
                    &uploaded,
                    &req.language,
                    &req.task,
                    &req.transcript_mode,
                    req.word_timestamps,
                    &req.prompt,
                )
                .map_err(|e| MediaError::bad_request("invalid_stt_request", e.to_string()))?;
                let rendered = comfy.render_media(&prompt_id, &graph, || false).await?;
                if let Some(val) = rendered.text_output {
                    TranscriptResult::from_comfy_value(&val)
                } else {
                    let parsed: Value = serde_json::from_slice(&rendered.bytes).unwrap_or_else(
                        |_| json!({ "text": String::from_utf8_lossy(&rendered.bytes).to_string() }),
                    );
                    TranscriptResult::from_comfy_value(&parsed)
                }
            };

        let (formatted, content_type) = format_stt_response(&transcript, req.response_format);
        Ok((formatted.into_bytes(), content_type))
    }

    pub async fn synthesize_music(
        &self,
        body: Value,
    ) -> Result<(Vec<u8>, String, String, String), MediaError> {
        let req = MusicRequest::from_json(&body)?;
        self.ensure_model_enabled(&req.model)?;
        self.check_admission(&req.model)?;

        if let Some(backend) = self.resolve_backend(MediaModality::Music, &req.model)? {
            let artifact = backend.synthesize_music(&req).await?;
            let digest = sha256_bytes(&artifact.bytes);
            return Ok((artifact.bytes, artifact.mime, digest, req.model));
        }

        let comfy = self.require_comfy()?;
        let _slot = self.acquire_sync_slot()?;
        let _guard = self.render_lock.lock().await;
        if !comfy.queue_idle().await? {
            return Err(MediaError::unavailable("audio_worker_busy", ""));
        }
        let key = canonical_digest(&body);
        let prompt_id = Uuid::new_v5(
            &Uuid::NAMESPACE_URL,
            format!("dubu-music:{}:{key}", req.model).as_bytes(),
        )
        .to_string();
        let graph = build_groova_music_workflow(
            &self.config.workflows_dir,
            &req.style_prompt,
            &req.lyrics,
            req.cot,
            req.seed,
            req.steps,
            req.cfg,
            &format!("dubu/music/{prompt_id}"),
        )
        .map_err(|e| MediaError::bad_request("invalid_music_request", e.to_string()))?;
        let rendered = comfy.render_media(&prompt_id, &graph, || false).await?;
        let digest = sha256_bytes(&rendered.bytes);
        Ok((
            rendered.bytes,
            req.response_format.mime_type().to_owned(),
            digest,
            req.model,
        ))
    }
}
