use super::*;

impl ServerState {
    pub async fn load_model(&self, id: &str) -> Result<()> {
        self.load_model_with_mode(id, false).await?;
        Ok(())
    }

    pub async fn load_model_with_mode(&self, id: &str, async_load: bool) -> Result<ModelLoadState> {
        let max_loaded = self.server_cfg.max_loaded_models.max(1);
        let fixed_model = self.fixed_model;
        let start_gen = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let slot = slots.get_mut(id).context("unknown model")?;
            if slot.state == ModelLoadState::Loaded && slot.engine.is_some() {
                slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
                return Ok(ModelLoadState::Loaded);
            }
            if slot.state == ModelLoadState::Loading && async_load {
                return Ok(ModelLoadState::Loading);
            }
            slot.state = ModelLoadState::Loading;
            slot.failed = false;
            slot.generation
        };

        let dev = self.dev.clone();
        let slots_arc = Arc::clone(&self.slots);
        let load_lock = Arc::clone(&self.load_lock);
        let lru_seq = Arc::clone(&self.lru_seq);
        let default_max_batch = self.default_max_batch;
        let reserve_ram_fraction = self.reserve_ram_fraction;
        let memory_tiers = self.dubu_cfg.memory.clone();
        let suffix_batcher = self.suffix_batcher;
        let suffix_max_draft = self.dubu_cfg.engine.speculative.k;
        let max_concurrent_requests = self.server_cfg.max_concurrent_requests;
        let model_id = id.to_owned();

        let task = tokio::spawn(async move {
            let _lock = load_lock.lock().await;
            let spec = {
                let mut slots = slots_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                {
                    let slot = slots.get_mut(&model_id).context("unknown model")?;
                    if slot.generation != start_gen {
                        anyhow::bail!("model '{model_id}' unloaded during load");
                    }
                    if slot.state == ModelLoadState::Loaded && slot.engine.is_some() {
                        slot.last_used_seq = lru_seq.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                if !fixed_model {
                    loop {
                        let loaded_count = slots
                            .iter()
                            .filter(|(k, s)| k.as_str() != model_id && s.engine.is_some())
                            .count();
                        if loaded_count < max_loaded {
                            break;
                        }
                        let victim = slots
                            .iter()
                            .filter(|(k, s)| k.as_str() != model_id && s.engine.is_some())
                            .min_by_key(|(_, s)| s.last_used_seq)
                            .map(|(k, _)| k.clone());
                        if let Some(victim_id) = victim
                            && let Some(vslot) = slots.get_mut(&victim_id)
                        {
                            tracing::info!(
                                evicted_model = %victim_id,
                                loading_model = %model_id,
                                max_loaded_models = max_loaded,
                                "evicting LRU model slot to respect max_loaded_models"
                            );
                            vslot.engine = None;
                            vslot.batcher = None;
                            vslot.state = ModelLoadState::Unloaded;
                            vslot.failed = false;
                        } else {
                            break;
                        }
                    }
                }
                let slot = slots.get_mut(&model_id).context("unknown model")?;
                slot.state = ModelLoadState::Loading;
                slot.failed = false;
                slot.spec.clone()
            };

            let mut guard = LoadGuard {
                slots: Arc::clone(&slots_arc),
                id: model_id.clone(),
                start_gen,
                armed: true,
            };

            let max_batch = spec.max_batch.unwrap_or(default_max_batch).max(1);
            let join_res = tokio::task::spawn_blocking(move || {
                Engine::load(
                    dev,
                    &spec.path,
                    EngineConfig {
                        load_options: LoadOptions {
                            repack_soa: spec.repack_soa,
                            ssd_offload: spec.ssd_offload,
                            ..LoadOptions::default()
                        },
                        max_context_len: spec.max_context_len,
                        kv_dtype: spec.kv_dtype,
                        max_batch,
                        npu_offload: spec.npu_offload,
                        memory_tiers,
                        reserve_ram_fraction,
                        ..EngineConfig::default()
                    },
                )
            })
            .await;

            match join_res {
                Ok(Ok(engine)) => {
                    let engine = Arc::new(engine);
                    let batcher = batcher_for_engine(
                        &engine,
                        max_concurrent_requests,
                        suffix_batcher,
                        suffix_max_draft,
                    );
                    let mut dropped_res = None;
                    {
                        let mut slots = slots_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let slot = slots.get_mut(&model_id).context("unknown model")?;
                        guard.armed = false;
                        if slot.generation == start_gen {
                            slot.batcher = batcher;
                            slot.engine = Some(engine);
                            slot.state = ModelLoadState::Loaded;
                            slot.failed = false;
                            slot.last_used_seq = lru_seq.fetch_add(1, Ordering::Relaxed);
                        } else {
                            // Unload raced while loading; drop newly loaded engine outside lock.
                            dropped_res = Some((engine, batcher));
                        }
                    }
                    drop(dropped_res);
                    Ok(())
                }
                Ok(Err(err)) => {
                    {
                        let mut slots = slots_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if let Some(slot) = slots.get_mut(&model_id)
                            && slot.generation == start_gen
                        {
                            slot.engine = None;
                            slot.batcher = None;
                            slot.state = ModelLoadState::Unloaded;
                            slot.failed = true;
                        }
                        guard.armed = false;
                    }
                    Err(err.into())
                }
                Err(join_err) => {
                    drop(guard);
                    Err(anyhow::anyhow!("model load task failed: {join_err}"))
                }
            }
        });

        if async_load {
            return Ok(ModelLoadState::Loading);
        }
        task.await??;
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slots
            .get(id)
            .is_some_and(|s| s.state == ModelLoadState::Loaded && s.engine.is_some())
        {
            Ok(ModelLoadState::Loaded)
        } else {
            anyhow::bail!("model '{id}' was unloaded during load")
        }
    }

    pub(crate) fn resolve_slot(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<ResolvedSlot, HttpError> {
        if self.device_lost.load(Ordering::Relaxed) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": "inference node unhealthy (GPU/transport fault); awaiting restart",
                        "type": "server_error"
                    }
                })),
            ));
        }
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(id) = model.filter(|s| !s.is_empty()) {
            let Some(slot) = slots.get_mut(id) else {
                return Err((
                    StatusCode::NOT_FOUND,
                    Json(
                        json!({"error": {"message": format!("unknown model '{id}'"), "type": "invalid_request_error"}}),
                    ),
                ));
            };
            let Some(ref eng) = slot.engine else {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(
                        json!({"error": {"message": format!("model '{id}' is not loaded"), "type": "server_error"}}),
                    ),
                ));
            };
            slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
            return Ok((id.to_owned(), eng.clone(), slot.batcher.clone()));
        }
        // Fallback to first loaded model only when caller omitted model.
        for (id, slot) in slots.iter_mut() {
            if let Some(ref eng) = slot.engine {
                slot.last_used_seq = self.lru_seq.fetch_add(1, Ordering::Relaxed);
                return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
            }
        }
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(
                json!({"error": {"message": "no model is currently loaded", "type": "server_error"}}),
            ),
        ))
    }

    pub(crate) fn resolve_engine(
        &self,
        model: Option<&str>,
    ) -> std::result::Result<(String, Arc<Engine>), HttpError> {
        let (id, eng, _) = self.resolve_slot(model)?;
        Ok((id, eng))
    }

    pub(crate) fn loaded_model_ids(&self) -> Vec<String> {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .iter()
            .filter(|(_, s)| s.state == ModelLoadState::Loaded && s.engine.is_some())
            .map(|(k, _)| k.clone())
            .collect()
    }

    pub fn resolve_live_slot(
        &self,
        requested: Option<&str>,
    ) -> std::result::Result<ResolvedSlot, HttpError> {
        if self.device_lost.load(Ordering::Relaxed) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "error": {
                        "message": "inference node unhealthy (GPU/transport fault); awaiting restart",
                        "type": "server_error"
                    }
                })),
            ));
        }
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(id) = requested
            && let Some(slot) = slots.get(id)
            && let Some(ref eng) = slot.engine
        {
            return Ok((id.to_owned(), eng.clone(), slot.batcher.clone()));
        }
        if let Some(live_id) = self.defaults.live_model.as_deref()
            && let Some(slot) = slots.get(live_id)
            && let Some(ref eng) = slot.engine
        {
            return Ok((live_id.to_owned(), eng.clone(), slot.batcher.clone()));
        }
        for (id, slot) in slots.iter() {
            if slot.spec.role == ModelRole::Live
                && let Some(ref eng) = slot.engine
            {
                return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
            }
        }
        for (id, slot) in slots.iter() {
            if let Some(ref eng) = slot.engine {
                return Ok((id.clone(), eng.clone(), slot.batcher.clone()));
            }
        }
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(
                json!({"error": {"message": "no model is currently loaded", "type": "server_error"}}),
            ),
        ))
    }
}
