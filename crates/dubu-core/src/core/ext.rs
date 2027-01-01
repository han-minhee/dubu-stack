//! Extensible optimization, kernel, accelerator, and quant-codec registries.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::core::profile::{ExecutionRecipeOverride, TargetFamily};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptTarget {
    /// `None` matches every family.
    pub target_family: Option<TargetFamily>,
    /// Silicon/driver arch ID (e.g. `"gfx1151"`, `"sm_120"`, `"apple-m4"`).
    pub arch_id: Option<String>,
    /// Canonical model family ID (e.g. `"qwen4"`, `"gemma4"`, `"deepseek-v4.1"`).
    pub model_family: Option<String>,
}

impl OptTarget {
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

/// Composable optimization override registered in [`OptRegistry`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptPass {
    pub id: String,
    pub description: String,
    pub target: OptTarget,
    /// Ascending priority; higher values override lower ones.
    pub priority: i32,
    pub overrides: ExecutionRecipeOverride,
}

#[derive(Debug, Clone, Default)]
pub struct OptRegistry {
    passes: Vec<OptPass>,
}

impl OptRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, spec: OptPass) {
        if let Some(existing) = self.passes.iter_mut().find(|p| p.id == spec.id) {
            *existing = spec;
        } else {
            self.passes.push(spec);
        }
    }

    pub fn all(&self) -> &[OptPass] {
        &self.passes
    }

    /// Matching passes in ascending priority order (ties broken by `id`).
    pub fn matching(
        &self,
        family: TargetFamily,
        arch_id: Option<&str>,
        model_family: Option<&str>,
    ) -> Vec<&OptPass> {
        let mut out: Vec<&OptPass> = self
            .passes
            .iter()
            .filter(|p| p.target.matches(family, arch_id, model_family))
            .collect();
        out.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.id.cmp(&b.id)));
        out
    }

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

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelKey {
    pub backend: String,
    pub target_family: TargetFamily,
    pub model_family: Option<String>,
    pub op_kind: String,
    pub dtype: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorInfo {
    pub id: String,
    pub vendor: String,
    pub kind: String,
    pub arch_id: String,
    pub supports_zero_copy: bool,
    pub supported_dtypes: Vec<String>,
    pub peak_tflops_fp16: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantCodec {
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
        let mut reg = OptRegistry::new();
        reg.register(OptPass {
            id: "amd.uma.base".into(),
            description: "AMD UMA baseline".into(),
            target: OptTarget {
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
        reg.register(OptPass {
            id: "amd.gfx1151.qwen4".into(),
            description: "Strix Halo Qwen4 override".into(),
            target: OptTarget {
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
        reg.register(OptPass {
            id: "nvidia.base".into(),
            description: "NVIDIA only".into(),
            target: OptTarget {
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
        let spec = QuantCodec {
            name: "dq4".into(),
            bits_per_weight: 4.5,
            block_size: 32,
            group_alignment: 128,
            supports_gpu_gemv: true,
            supports_cpu_simd: true,
        };
        let json = serde_json::to_string(&spec).unwrap();
        let back: QuantCodec = serde_json::from_str(&json).unwrap();
        assert_eq!(spec, back);
    }
}
