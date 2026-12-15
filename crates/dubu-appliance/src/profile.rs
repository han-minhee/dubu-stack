use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use dubu_kv::KvDType;
use dubu_server::{CatalogModel, ModelRole, NpuOffloadConfig, SsdOffloadConfig, SsdOffloadMode};

use crate::catalog::{Cache, Model};

pub fn native_model(model: &Model, path: PathBuf) -> Result<CatalogModel> {
    native_model_with_role(model, path, ModelRole::default())
}

pub fn native_model_with_role(
    model: &Model,
    path: PathBuf,
    role: ModelRole,
) -> Result<CatalogModel> {
    let kv_dtype = match model.cache {
        Cache::F16 => KvDType::F16,
        Cache::Q4H => KvDType::Q4H,
        Cache::Q8_0 => KvDType::Q8_0,
        Cache::Q4_0 => bail!(
            "{} uses q4_0, which the native engine does not support",
            model.id
        ),
    };
    ensure!(
        model.context >= 64,
        "{} requires at least 64 context tokens",
        model.id
    );
    let mut ssd_offload = SsdOffloadConfig::default();
    if model.lazy_table {
        ssd_offload.mode = SsdOffloadMode::ForceSsd;
    }
    Ok(CatalogModel {
        id: model.id.clone(),
        path,
        max_context_len: usize::try_from(model.context)?,
        kv_dtype,
        max_batch: model.microbatch.and_then(|m| usize::try_from(m).ok()),
        repack_soa: true,
        ssd_offload,
        role,
        npu_offload: NpuOffloadConfig::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Manifest;

    #[test]
    fn native_catalog_preserves_model_identity_and_context() -> Result<()> {
        let manifest = Manifest::parse(
            include_bytes!("../../../catalog/profiles/200gb-2node.json"),
            2,
            true,
        )?;
        let mut model = manifest.models[0].clone();
        model.cache = Cache::Q8_0;
        let path = PathBuf::from("/weights/model with spaces.gguf");
        let entry = native_model(&model, path.clone())?;
        assert_eq!(entry.id, model.id);
        assert_eq!(entry.path, path);
        assert_eq!(entry.max_context_len as u64, model.context);
        assert_eq!(entry.kv_dtype, KvDType::Q8_0);

        model.cache = Cache::Q4H;
        let q4h_entry = native_model(&model, path.clone())?;
        assert_eq!(q4h_entry.kv_dtype, KvDType::Q4H);

        model.cache = Cache::Q4_0;
        assert!(native_model(&model, path).is_err());
        Ok(())
    }

    #[test]
    fn native_catalog_enables_force_ssd_when_lazy_table_is_set() -> Result<()> {
        let mut manifest = Manifest::parse(
            include_bytes!("../../../catalog/profiles/200gb-2node.json"),
            2,
            true,
        )?;
        let model = &mut manifest.models[0];
        model.cache = Cache::Q8_0;
        let path = PathBuf::from("/weights/hy4.gguf");
        model.lazy_table = true;
        let forced = native_model(model, path.clone())?;
        assert_eq!(forced.ssd_offload.mode, SsdOffloadMode::ForceSsd);
        model.lazy_table = false;
        let auto = native_model(model, path)?;
        assert_eq!(auto.ssd_offload.mode, SsdOffloadMode::Auto);
        Ok(())
    }

    #[test]
    fn documented_smoke_catalogs_pin_the_same_model() -> Result<()> {
        let local = Manifest::parse(
            include_bytes!("../../../deploy/examples/qwen3-1-node.json"),
            1,
            true,
        )?;
        let cluster = Manifest::parse(
            include_bytes!("../../../deploy/examples/qwen3-2-node.json"),
            2,
            true,
        )?;
        let (local, cluster) = (&local.models[0], &cluster.models[0]);
        assert_eq!(local.id, cluster.id);
        assert_eq!(local.files[0].sha256, cluster.files[0].sha256);
        assert_eq!(local.context, cluster.context);
        assert_eq!(local.cache, cluster.cache);
        assert_eq!(cluster.placement, crate::catalog::Placement::Pooled);
        Ok(())
    }
}
