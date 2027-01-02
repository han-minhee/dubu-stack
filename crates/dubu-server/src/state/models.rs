use super::*;

impl ServerState {
    pub fn unload_model(&self, id: &str) -> Result<()> {
        self.evict_slot(id, ModelLoadState::Unloaded)
    }

    pub fn sleep_model(&self, id: &str) -> Result<()> {
        self.evict_slot(id, ModelLoadState::Sleeping)
    }

    pub async fn wake_model(&self, id: &str) -> Result<ModelLoadState> {
        self.load_model_with_mode(id, false).await
    }

    fn evict_slot(&self, id: &str, target: ModelLoadState) -> Result<()> {
        anyhow::ensure!(
            !self.fixed_model,
            "restart all ranks to unload or sleep the distributed model"
        );
        let dropped = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot = slots.get_mut(id).context("unknown model")?;
            slot.generation = slot.generation.wrapping_add(1);
            let old = (slot.engine.take(), slot.batcher.take());
            slot.state = target;
            slot.failed = false;
            old
        };
        drop(dropped);
        Ok(())
    }

    pub fn has_any_ready_model(&self) -> bool {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots.values().any(|s| s.engine.is_some())
    }

    pub fn slot_status_json(&self) -> Vec<Value> {
        let unhealthy = self.device_lost.load(Ordering::Relaxed);
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .values()
            .map(|s| {
                let context = s
                    .engine
                    .as_ref()
                    .map_or(s.spec.max_context_len, |engine| engine.max_context_len());
                let arch = s
                    .engine
                    .as_ref()
                    .map(|e| format!("{:?}", e.model.config.arch).to_ascii_lowercase());
                let quant = s
                    .engine
                    .as_ref()
                    .map(|e| format!("{:?}", e.model.quant_tier()).to_ascii_lowercase());
                let kv_dtype = s
                    .engine
                    .as_ref()
                    .map_or(s.spec.kv_dtype, |e| e.kv_dtype());
                let capabilities: Vec<&'static str> = match s.spec.role {
                    ModelRole::Generation => vec![
                        "chat",
                        "completions",
                        "tools",
                        "reasoning",
                        "json_schema",
                        "prefix_cache",
                        "compaction",
                        "anthropic_messages",
                    ],
                    ModelRole::Embedding => vec!["embeddings"],
                    ModelRole::Live => vec!["realtime", "live"],
                };
                json!({
                    "id": s.spec.id,
                    "object": "model",
                    "created": s.created_at,
                    "owned_by": "dubu",
                    "role": s.spec.role,
                    "arch": arch,
                    "quant": quant,
                    "kv_dtype": kv_dtype,
                    "max_model_len": context,
                    "context_length": context,
                    "capabilities": capabilities,
                    "supports_prefix_cache": true,
                    "supports_compaction": true,
                    "supports_tools": true,
                    "supports_reasoning_effort": true,
                    "kv_used_blocks": s.engine.as_ref().map(|e| e.kv_used_blocks()),
                    "kv_available_blocks": s.engine.as_ref().map(|e| e.kv_available_blocks()),
                    "kv_max_blocks": s.engine.as_ref().map(|e| e.kv_max_blocks()),
                    "kv_compaction_stats": s.engine.as_ref().and_then(|e| e.try_kv_compaction_stats()),
                    "npu": s.engine.as_ref().map(|e| e.npu.stats()),
                    "batcher": s.batcher.as_ref().map(|b| b.stats()),
                    "status": {
                        "value": s.state,
                        "failed": s.failed || unhealthy,
                    }
                })
            })
            .collect()
    }

    pub(crate) async fn resolve_or_load_slot(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<ResolvedSlot, HttpError> {
        if self.device_lost.load(Ordering::Relaxed) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": "inference node unhealthy (GPU/transport fault); awaiting restart",
                        "type": "server_error",
                        "code": "device_lost"
                    }
                })),
            ));
        }
        if let Some(ref hook) = self.admission_hook
            && let crate::serving::AdmissionDecision::Denied { code, reason, .. } = hook()
        {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": reason,
                        "type": "server_busy",
                        "code": code
                    }
                })),
            ));
        }
        let target_id = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(id) = model.filter(|s| !s.is_empty()) {
                let Some(slot) = slots.get_mut(id) else {
                    return Err((
                        StatusCode::NOT_FOUND,
                        Json(json!({
                            "error": {
                                "message": format!("unknown model '{id}'"),
                                "type": "invalid_request_error",
                                "code": "model_not_found"
                            }
                        })),
                    ));
                };
                if let Some(ref eng) = slot.engine {
                    slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
                    return Ok((id.to_owned(), eng.clone(), slot.batcher.clone()));
                }
                if self.fixed_model {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({
                            "error": {
                                "message": format!("model '{id}' is not loaded"),
                                "type": "server_error",
                                "code": "model_not_loaded"
                            }
                        })),
                    ));
                }
                id.to_owned()
            } else {
                for (id, slot) in slots.iter_mut() {
                    if let Some(ref eng) = slot.engine {
                        slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
                        return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
                    }
                }
                if self.fixed_model {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({
                            "error": {
                                "message": "no model is currently loaded",
                                "type": "server_error",
                                "code": "model_not_loaded"
                            }
                        })),
                    ));
                }
                let default_id = self
                    .dubu_cfg
                    .runtime
                    .default_model
                    .as_deref()
                    .filter(|id| slots.contains_key(*id))
                    .map(str::to_owned)
                    .or_else(|| slots.keys().next().cloned());
                let Some(chosen) = default_id else {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({
                            "error": {
                                "message": "no models registered",
                                "type": "server_error",
                                "code": "model_not_loaded"
                            }
                        })),
                    ));
                };
                chosen
            }
        };

        // Router Mode: load unloaded or sleeping slot on demand (with LRU eviction).
        if let Err(err) = self.load_model_with_mode(&target_id, false).await {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": format!("failed to load model '{target_id}': {err}"),
                        "type": "server_error",
                        "code": "model_load_failed"
                    }
                })),
            ));
        }
        self.resolve_slot(Some(&target_id))
    }

    pub(crate) async fn resolve_or_load_engine_and_lora(
        &self,
        model: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> std::result::Result<ResolvedEngineAndLora, HttpError> {
        let (base_model, colon_adapter) = match model {
            Some(m) => {
                let slots = self
                    .slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if slots.contains_key(m) {
                    (Some(m), None)
                } else if let Some((base, ad)) = m.split_once(':') {
                    (Some(base), Some(ad.to_owned()))
                } else {
                    (Some(m), None)
                }
            }
            None => (None, None),
        };
        let (model_id, engine, batcher) = self.resolve_or_load_slot(base_model).await?;
        let lora_adapter = explicit_lora.map(str::to_owned).or(colon_adapter);
        Ok((model_id, engine, batcher, lora_adapter))
    }

    pub(crate) fn shutdown_workers(&self) {
        let engines: Vec<Arc<Engine>> = {
            let slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots
                .values()
                .filter_map(|s| s.engine.as_ref().map(Arc::clone))
                .collect()
        };
        for eng in engines {
            let _ = eng.shutdown_workers();
        }
    }
}
