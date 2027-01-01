//! Extensible optimization, kernel specialization, accelerator, and quant-codec registries.
//!
//! New model architectures, hardware targets, and model/system-specific optimizations register
//! declarative specs here so core scheduling and execution recipes stay open for extension
//! without editing unrelated layers.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::core::profile::{ExecutionRecipeOverride, TargetFamily};

/// Scope selector matching a target hardware family, optional silicon arch ID, and optional model family.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationTarget {
    /// Hardware family filter (`None` matches every family).
    pub target_family: Option<TargetFamily>,
    /// Exact silicon/driver architecture identifier (e.g. `"gfx1151"`, `"sm_120"`, `"apple-m4"`).
    pub arch_id: Option<String>,
    /// Canonical model family identifier (e.g. `"qwen4"`, `"gemma4"`, `"deepseek-v4.1"`).
    pub model_family: Option<String>,
}

impl OptimizationTarget {
    /// Returns `true` when this selector matches the supplied `(family, arch_id, model_family)`.
    pub fn matches(
        &self,
        family: TargetFamily,
        arch_id: Option<&str>,
        model_family: Option<&str>,
    ) -> bool {
        if let Some(expected) = self.target_family
            && expected != family
        {
            return false;
        }
        if let Some(expected_arch) = self.arch_id.as_deref()
            && arch_id != Some(expected_arch)
        {
            return false;
        }
        if let Some(expected_model) = self.model_family.as_deref()
            && model_family != Some(expected_model)
        {
            return false;
        }
        true
    }
}

/// Declarative, composable optimization override layer registered in [`OptimizationRegistry`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationPassSpec {
    /// Stable unique identifier (e.g. `"amd.strix_halo.qwen4_deltanet"`).
    pub id: String,
    /// Human-readable description of the optimization.
    pub description: String,
    /// Match selector determining when this override applies.
    pub target: OptimizationTarget,
    /// Ascending application priority (higher values override lower values).
    pub priority: i32,
    /// Recipe overrides contributed by this pass.
    pub overrides: ExecutionRecipeOverride,
}

/// Priority-ordered registry of hardware- and model-specific optimization passes.
#[derive(Debug, Clone, Default)]
pub struct OptimizationRegistry {
    passes: Vec<OptimizationPassSpec>,
}

impl OptimizationRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace an optimization pass by `id`.
    pub fn register(&mut self, spec: OptimizationPassSpec) {
        if let Some(existing) = self.passes.iter_mut().find(|p| p.id == spec.id) {
            *existing = spec;
        } else {
            self.passes.push(spec);
        }
    }

    /// Return all registered passes.
    pub fn all(&self) -> &[OptimizationPassSpec] {
        &self.passes
    }

    /// Return all matching passes sorted in ascending `priority` order.
    /// Ties are broken deterministically by `id`.
    pub fn matching(
        &self,
        family: TargetFamily,
        arch_id: Option<&str>,
        model_family: Option<&str>,
    ) -> Vec<&OptimizationPassSpec> {
        let mut out: Vec<&OptimizationPassSpec> = self
            .passes
            .iter()
            .filter(|p| p.target.matches(family, arch_id, model_family))
            .collect();
        out.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.id.cmp(&b.id)));
        out
    }

    /// Resolve a merged [`ExecutionRecipeOverride`] from all matching passes in priority order.
    pub fn resolve_overrides(
        &self,
        family: TargetFamily,
        arch_id: Option<&str>,
        model_family: Option<&str>,
    ) -> ExecutionRecipeOverride {
        let mut merged = ExecutionRecipeOverride::default();
        for pass in self.matching(family, arch_id, model_family) {
            merge_recipe_override(&mut merged, &pass.overrides);
        }
        merged
    }
}

fn merge_recipe_override(dst: &mut ExecutionRecipeOverride, src: &ExecutionRecipeOverride) {
    if let Ok(mut dst_val) = serde_json::to_value(&*dst)
        && let Ok(src_val) = serde_json::to_value(src)
        && let (Some(dst_obj), Some(src_obj)) = (dst_val.as_object_mut(), src_val.as_object())
    {
        for (k, v) in src_obj {
            if !v.is_null() {
                dst_obj.insert(k.clone(), v.clone());
            }
        }
        if let Ok(updated) = serde_json::from_value(dst_val) {
            *dst = updated;
        }
    }
}

/// Dispatch key for selecting specialized kernel implementations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelSpecializationKey {
    pub backend: String,
    pub target_family: TargetFamily,
    pub model_family: Option<String>,
    pub op_kind: String,
    pub dtype: String,
}

/// Metadata descriptor for built-in or plugin-loaded compute accelerators (`DUBU_ACCEL_ABI_V1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorDescriptor {
    pub id: String,
    pub vendor: String,
    pub kind: String,
    pub arch_id: String,
    pub supports_zero_copy: bool,
    pub supported_dtypes: Vec<String>,
    pub peak_tflops_fp16: f32,
}

/// Declarative metadata for a built-in or future quantization codec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantCodecSpec {
    pub name: String,
    pub bits_per_weight: f32,
    pub block_size: usize,
    pub group_alignment: usize,
    pub supports_gpu_gemv: bool,
    pub supports_cpu_simd: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimization_registry_merges_in_priority_order() {
        let mut reg = OptimizationRegistry::new();
        reg.register(OptimizationPassSpec {
            id: "amd.uma.base".into(),
            description: "AMD UMA baseline".into(),
            target: OptimizationTarget {
                target_family: Some(TargetFamily::AmdRdnaUma),
                arch_id: None,
                model_family: None,
            },
            priority: 10,
            overrides: ExecutionRecipeOverride {
                sync_every_n_layers: Some(4),
                ..Default::default()
            },
        });
        reg.register(OptimizationPassSpec {
            id: "amd.gfx1151.qwen4".into(),
            description: "Strix Halo Qwen4 override".into(),
            target: OptimizationTarget {
                target_family: Some(TargetFamily::AmdRdnaUma),
                arch_id: Some("gfx1151".into()),
                model_family: Some("qwen4".into()),
            },
            priority: 50,
            overrides: ExecutionRecipeOverride {
                sync_every_n_layers: Some(8),
                ..Default::default()
            },
        });
        reg.register(OptimizationPassSpec {
            id: "nvidia.base".into(),
            description: "NVIDIA only".into(),
            target: OptimizationTarget {
                target_family: Some(TargetFamily::NvidiaGpu),
                arch_id: None,
                model_family: None,
            },
            priority: 100,
            overrides: ExecutionRecipeOverride {
                sync_every_n_layers: Some(1),
                ..Default::default()
            },
        });

        let matched = reg.matching(TargetFamily::AmdRdnaUma, Some("gfx1151"), Some("qwen4"));
        assert_eq!(matched.len(), 2);
        assert_eq!(matched[0].id, "amd.uma.base");
        assert_eq!(matched[1].id, "amd.gfx1151.qwen4");

        let merged =
            reg.resolve_overrides(TargetFamily::AmdRdnaUma, Some("gfx1151"), Some("qwen4"));
        assert_eq!(merged.sync_every_n_layers, Some(8));

        let other =
            reg.resolve_overrides(TargetFamily::AmdRdnaUma, Some("gfx1150"), Some("gemma4"));
        assert_eq!(other.sync_every_n_layers, Some(4));
    }

    #[test]
    fn quant_codec_spec_round_trips_json() {
        let spec = QuantCodecSpec {
            name: "dq4".into(),
            bits_per_weight: 4.5,
            block_size: 32,
            group_alignment: 128,
            supports_gpu_gemv: true,
            supports_cpu_simd: true,
        };
        let json = serde_json::to_string(&spec).unwrap();
        let back: QuantCodecSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(spec, back);
    }
}
