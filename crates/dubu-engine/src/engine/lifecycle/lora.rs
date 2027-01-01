use std::path::Path;

use dubu_dist::dist::WorkerCommand;
use dubu_models::models::HostLoraPair;

use crate::engine::*;

impl Engine {
    pub fn resolve_lora(&self, requested: Option<&str>) -> Result<ResolvedLora<'_>> {
        let dyn_guard = self
            .dynamic_lora
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(name) = requested {
            if name.is_empty() || name.eq_ignore_ascii_case("base") {
                return Ok(ResolvedLora::None);
            }
            if let Some(ad) = dyn_guard.get(name) {
                if ad.exec_mode.is_merged() {
                    return Ok(ResolvedLora::None);
                }
                return Ok(ResolvedLora::Dyn(dyn_guard, name.to_owned()));
            }
            if let Some(ad) = self.model.lora.get(name) {
                if ad.exec_mode.is_merged() {
                    return Ok(ResolvedLora::None);
                }
                return Ok(ResolvedLora::Model(ad));
            }
            return Err(EngineError::Model(
                dubu_models::models::ModelError::Unsupported(format!(
                    "unknown LoRA adapter '{name}'"
                )),
            ));
        }
        if let Some(def_name) = dyn_guard.active_default.clone()
            && let Some(ad) = dyn_guard.get(&def_name)
        {
            if ad.exec_mode.is_merged() {
                return Ok(ResolvedLora::None);
            }
            return Ok(ResolvedLora::Dyn(dyn_guard, def_name));
        }
        if let Some(def_name) = self.model.lora.active_default.as_deref()
            && let Some(ad) = self.model.lora.get(def_name)
            && !ad.exec_mode.is_merged()
        {
            return Ok(ResolvedLora::Model(ad));
        }
        Ok(ResolvedLora::None)
    }

    /// Load a runtime (unmerged) LoRA adapter dynamically into a live shared [`Engine`].
    pub fn load_lora_runtime(
        &self,
        path: &Path,
        name: Option<String>,
        scale: f32,
        mode: LoraExecMode,
        dtype: Option<LoraDtype>,
    ) -> Result<String> {
        if mode.is_merged() {
            return Err(EngineError::Model(dubu_models::models::ModelError::Unsupported(
                "merged LoRA modes (merged-q8 / merged-bf16) cannot be dynamically loaded onto a shared Engine; pass --lora at load time or use an unmerged mode".into(),
            )));
        }
        let adapter = LoraAdapter::load(&self.dev, path, name, scale, mode, dtype)?;
        let out_name = adapter.name.clone();
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.insert(&self.dev, adapter)?;
        Ok(out_name)
    }

    /// Unload a dynamically loaded runtime LoRA adapter.
    pub fn unload_lora_runtime(&self, name: &str) -> Result<bool> {
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(reg.remove(&self.dev, name)?.is_some())
    }

    /// Set or clear the default dynamically loaded runtime LoRA adapter.
    pub fn set_default_lora_runtime(&self, name: Option<String>) -> Result<()> {
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref n) = name
            && reg.get(n).is_none()
            && self.model.lora.get(n).is_none()
        {
            return Err(EngineError::Model(
                dubu_models::models::ModelError::Unsupported(format!("unknown LoRA adapter '{n}'")),
            ));
        }
        reg.active_default = name;
        Ok(())
    }

    /// List all LoRA adapters loaded at startup (`model.lora`) and dynamically (`dynamic_lora`).
    pub fn list_loras(&self) -> Vec<LoraAdapterInfo> {
        let dyn_guard = self
            .dynamic_lora
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let push_adapter = |out: &mut Vec<LoraAdapterInfo>, ad: &LoraAdapter, is_def: bool| {
            out.push(LoraAdapterInfo {
                name: ad.name.clone(),
                source: ad.source.display().to_string(),
                mode: ad.exec_mode.as_str().to_owned(),
                dtype: format!("{:?}", ad.dtype).to_ascii_lowercase(),
                scale: ad.user_scale,
                n_targets: ad.pairs.len(),
                total_bytes: ad.total_bytes(),
                is_merged: ad.exec_mode.is_merged(),
                is_default: is_def,
            });
        };
        let mut out = Vec::new();
        for ad in self.model.lora.adapters.values() {
            let is_def = self.model.lora.active_default.as_deref() == Some(ad.name.as_str())
                && dyn_guard.active_default.is_none();
            push_adapter(&mut out, ad, is_def);
        }
        for ad in dyn_guard.adapters.values() {
            let is_def = dyn_guard.active_default.as_deref() == Some(ad.name.as_str());
            push_adapter(&mut out, ad, is_def);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub fn load_lora_mut(
        &mut self,
        path: &Path,
        name: Option<String>,
        scale: f32,
        mode: LoraExecMode,
        dtype: Option<LoraDtype>,
    ) -> Result<String> {
        Ok(self.model.load_lora(path, name, scale, mode, dtype)?)
    }

    pub fn set_active_lora_mut(
        &mut self,
        name: Option<String>,
        mode: Option<LoraExecMode>,
    ) -> Result<()> {
        Ok(self.model.set_active_lora(name, mode)?)
    }

    pub fn set_in_memory_lora_local(&self, adapter: Option<LoraAdapter>) -> Result<()> {
        const KEY: &str = "__heretic_trial__";
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.bgmv_pools.clear();
        match adapter {
            Some(mut ad) => {
                ad.name = KEY.to_owned();
                reg.adapters.insert(KEY.to_owned(), ad);
                reg.active_default = Some(KEY.to_owned());
            }
            None => {
                reg.adapters.remove(KEY);
                if reg.active_default.as_deref() == Some(KEY) {
                    reg.active_default = None;
                }
            }
        }
        Ok(())
    }

    /// Install or clear a single in-memory runtime LoRA adapter (zero disk I/O, skips BGMV pool rebuild).
    /// When clearing on a distributed coordinator, broadcasts `ClearInMemoryLora` to workers.
    pub fn set_in_memory_lora(&self, adapter: Option<LoraAdapter>) -> Result<()> {
        if let Some(d) = &self.model.dist {
            if d.rank() > 0 {
                return Err(EngineError::Dist(dubu_dist::dist::DistError::InvalidArg(
                    "distributed worker ranks must not call set_in_memory_lora directly".into(),
                )));
            }
            if adapter.is_none() {
                self.broadcast_cmd(&WorkerCommand::ClearInMemoryLora)?;
            } else {
                return Err(EngineError::Dist(dubu_dist::dist::DistError::InvalidArg(
                    "use set_in_memory_lora_host for distributed in-memory LoRA updates".into(),
                )));
            }
        }
        self.set_in_memory_lora_local(adapter)
    }

    /// Install or clear an in-memory runtime LoRA from unsharded [`HostLoraPair`]s across all ranks.
    /// Row-parallel TP targets are automatically sliced along `in_dim` per rank.
    pub fn set_in_memory_lora_host(
        &self,
        pairs: Option<&[HostLoraPair]>,
        dtype: LoraDtype,
        exec_mode: LoraExecMode,
        user_scale: f32,
    ) -> Result<()> {
        let Some(host_pairs) = pairs.filter(|p| !p.is_empty()) else {
            if self.model.dist.is_some() {
                self.broadcast_cmd(&WorkerCommand::ClearInMemoryLora)?;
            }
            return self.set_in_memory_lora_local(None);
        };
        if self.model.dist.is_some() {
            self.broadcast_cmd(&WorkerCommand::HereticLoraBegin {
                dtype: lora_dtype_to_u8(dtype),
                exec_mode: lora_exec_mode_to_u8(exec_mode),
                user_scale_bits: user_scale.to_bits(),
                n_pairs: host_pairs.len(),
            })?;
            for hp in host_pairs {
                if hp.r == 0 {
                    continue;
                }
                self.broadcast_cmd(&WorkerCommand::HereticLoraPair {
                    target: hp.target.clone(),
                    r: hp.r,
                    in_dim: hp.in_dim,
                    out_dim: hp.out_dim,
                    alpha_bits: hp.alpha.to_bits(),
                    use_rslora: hp.use_rslora,
                    a_bytes: encode_f32_to_dtype_bytes(&hp.a_f32, dtype),
                    b_bytes: encode_f32_to_dtype_bytes(&hp.b_f32, dtype),
                })?;
            }
            self.broadcast_cmd(&WorkerCommand::HereticLoraCommit)?;
        }
        let mut local_pairs = Vec::with_capacity(host_pairs.len());
        for hp in host_pairs {
            if hp.r == 0 {
                continue;
            }
            local_pairs.push(self.model.slice_host_lora_pair_for_tp(hp)?);
        }
        let adapter = LoraAdapter::from_host_pairs(
            &self.dev,
            "__heretic_trial__",
            &local_pairs,
            dtype,
            exec_mode,
            user_scale,
        )?;
        self.set_in_memory_lora_local(Some(adapter))
    }
}
