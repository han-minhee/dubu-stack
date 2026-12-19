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
    native_model_with_options(model, path, role, None)
}

/// Adapt a size-based catalog [`Model`] to the active host's [`dubu_core::PlatformComputePlan`],
/// clamping `max_batch` to platform-safe watchdog bounds and selecting SSD table residency policy.
pub fn native_model_for_platform(
    model: &Model,
    path: PathBuf,
    role: ModelRole,
    plan: &dubu_core::PlatformComputePlan,
) -> Result<CatalogModel> {
    native_model_with_options(model, path, role, Some(plan))
}

fn native_model_with_options(
    model: &Model,
    path: PathBuf,
    role: ModelRole,
    plan: Option<&dubu_core::PlatformComputePlan>,
) -> Result<CatalogModel> {
    let kv_dtype = match model.cache {
        Cache::F16 => KvDType::F16,
        Cache::Q4 => KvDType::Q4,
        Cache::Q8 => KvDType::Q8,
        Cache::K4V3 => KvDType::K4V3,
        Cache::K4V2 => KvDType::K4V2,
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
    if model.lazy_table || plan.is_some_and(|p| p.prefer_ssd_offload_tables) {
        ssd_offload.mode = SsdOffloadMode::ForceSsd;
    }
    let raw_batch = model.microbatch.and_then(|m| usize::try_from(m).ok());
    let max_batch = match (raw_batch, plan) {
        (Some(m), Some(p)) => Some(m.min(p.max_safe_prefill_batch).max(1)),
        (None, Some(p)) => Some(p.max_safe_prefill_batch.max(1)),
        (other, None) => other,
    };
    Ok(CatalogModel {
        id: model.id.clone(),
        path,
        max_context_len: usize::try_from(model.context)?,
        kv_dtype,
        max_batch,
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
        model.cache = Cache::Q8;
        let path = PathBuf::from("/weights/model with spaces.gguf");
        let entry = native_model(&model, path.clone())?;
        assert_eq!(entry.id, model.id);
        assert_eq!(entry.path, path);
        assert_eq!(entry.max_context_len as u64, model.context);
        assert_eq!(entry.kv_dtype, KvDType::Q8);

        model.cache = Cache::Q4;
        let q4h_entry = native_model(&model, path.clone())?;
        assert_eq!(q4h_entry.kv_dtype, KvDType::Q4);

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
        model.cache = Cache::Q8;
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

    #[test]
    fn native_model_for_platform_clamps_microbatch_to_running_host() -> Result<()> {
        let manifest = Manifest::parse(
            include_bytes!("../../../catalog/profiles/28gb.json"),
            1,
            true,
        )?;
        let model = &manifest.models[0];
        let m4 = dubu_core::DeviceProfile::for_apple_silicon(
            "Apple M4",
            "metal-native",
            32,
            32768,
            true,
        );
        let m4_plan = m4.compute_plan_for_os(
            "macos",
            24 * (1u64 << 30),
            false,
            false,
            true,
            false,
            false,
            16 * (1u64 << 30),
            None,
        );
        let m4_entry = native_model_for_platform(
            model,
            PathBuf::from("/weights/model-28gb.dubu"),
            ModelRole::default(),
            &m4_plan,
        )?;
        assert_eq!(m4_entry.max_batch, Some(32));
        assert_eq!(m4_entry.ssd_offload.mode, SsdOffloadMode::ForceSsd);

        let halo = dubu_core::DeviceProfile::for_strix_halo(
            "AMD Radeon 8060S (gfx1151)",
            "rocm-hip",
            64,
            65536,
            true,
        );
        let halo_plan = halo.compute_plan_for_os(
            "linux",
            128 * (1u64 << 30),
            true,
            true,
            false,
            false,
            false,
            100 * (1u64 << 30),
            None,
        );
        let halo_entry = native_model_for_platform(
            model,
            PathBuf::from("/weights/model-28gb.dubu"),
            ModelRole::default(),
            &halo_plan,
        )?;
        assert_eq!(halo_entry.max_batch, Some(256));
        Ok(())
    }
}
