use std::path::Path;

use crate::*;

impl Engine {
    pub(crate) fn resolve_lora(&self, requested: Option<&str>) -> Result<ResolvedLora<'_>> {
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
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
                format!("unknown LoRA adapter '{name}'"),
            )));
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
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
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
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
                format!("unknown LoRA adapter '{n}'"),
            )));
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

    /// Install or clear a single in-memory runtime LoRA adapter (zero disk I/O, skips BGMV pool rebuild).
    pub fn set_in_memory_lora(&self, adapter: Option<LoraAdapter>) -> Result<()> {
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
}
