//! Extensible optimization, kernel, accelerator, and quant-codec registries.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::core::dtype::{DType, QuantFormatTier};
use crate::core::media_quant::{DEFAULT_CONVROT_GROUP_SIZE, MediaQuantFormat};
use crate::core::profile::{ExecutionRecipeOverride, TargetFamily};
use crate::core::shard::DUBU_FORMAT_VERSION;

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
    /// Lifecycle tier; defaults to [`QuantFormatTier::Experimental`] when omitted in JSON.
    #[serde(default)]
    pub tier: QuantFormatTier,
    /// Codec wire-format schema version (`0` when unspecified in legacy JSON).
    #[serde(default)]
    pub format_version: u32,
    /// Whether this codec targets compute-native diffusion/media checkpoints (`comfy_quant`).
    #[serde(default)]
    pub media_compatible: bool,
}

/// Registry of built-in and custom quantization codecs across LLM and media workloads.
#[derive(Debug, Clone, Default)]
pub struct QuantCodecRegistry {
    codecs: Vec<QuantCodec>,
}

impl QuantCodecRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_builtins() -> Self {
        builtin_quant_codecs()
    }

    pub fn register(&mut self, codec: QuantCodec) {
        if let Some(existing) = self.codecs.iter_mut().find(|c| c.name == codec.name) {
            *existing = codec;
        } else {
            self.codecs.push(codec);
        }
    }

    pub fn get(&self, name: &str) -> Option<&QuantCodec> {
        self.codecs.iter().find(|c| c.name == name)
    }

    pub fn all(&self) -> &[QuantCodec] {
        &self.codecs
    }

    pub fn by_tier(&self, tier: QuantFormatTier) -> Vec<&QuantCodec> {
        self.codecs.iter().filter(|c| c.tier == tier).collect()
    }
}

/// Return a [`QuantCodecRegistry`] pre-populated with canonical LLM, FP4, and media codecs.
pub fn builtin_quant_codecs() -> QuantCodecRegistry {
    let mut reg = QuantCodecRegistry::new();
    let llm_dtypes = [
        DType::DQ2,
        DType::DQ4,
        DType::DQ6,
        DType::DQ8,
        DType::DQ2_64,
        DType::DQ3,
        DType::DQ3X,
        DType::DQ4R,
        DType::DQ5,
        DType::Q8_0,
        DType::MXFP4,
        DType::NVFP4,
    ];
    for dt in llm_dtypes {
        let is_fp4 = matches!(dt, DType::MXFP4 | DType::NVFP4);
        reg.register(QuantCodec {
            name: dt.name().into(),
            bits_per_weight: dt.bits_per_weight() as f32,
            block_size: dt.block_size(),
            group_alignment: dt.block_size(),
            supports_gpu_gemv: true,
            supports_cpu_simd: !is_fp4,
            tier: dt.quant_tier(),
            format_version: DUBU_FORMAT_VERSION,
            media_compatible: false,
        });
    }
    let media_specs = [
        (
            MediaQuantFormat::W8A8Int8ConvRot {
                group_size: DEFAULT_CONVROT_GROUP_SIZE,
            },
            "w8a8-int8-convrot",
            8.0f32,
            DEFAULT_CONVROT_GROUP_SIZE,
            DEFAULT_CONVROT_GROUP_SIZE,
        ),
        (MediaQuantFormat::Fp8E4M3Scaled, "fp8-e4m3", 8.0f32, 1, 4),
        (
            MediaQuantFormat::SvdQuantW4A4 { rank: 32 },
            "svdquant-w4a4",
            4.0f32,
            32,
            32,
        ),
    ];
    for (fmt, name, bpw, block_size, group_alignment) in media_specs {
        reg.register(QuantCodec {
            name: name.into(),
            bits_per_weight: bpw,
            block_size,
            group_alignment,
            supports_gpu_gemv: true,
            supports_cpu_simd: true,
            tier: fmt.tier(),
            format_version: 1,
            media_compatible: true,
        });
    }
    reg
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
            tier: QuantFormatTier::Production,
            format_version: DUBU_FORMAT_VERSION,
            media_compatible: false,
        };
        let json = serde_json::to_string(&spec).unwrap();
        let back: QuantCodec = serde_json::from_str(&json).unwrap();
        assert_eq!(spec, back);

        // Legacy JSON omitting tier/format_version/media_compatible still deserializes cleanly.
        let legacy = r#"{
            "name": "legacy_q4",
            "bits_per_weight": 4.25,
            "block_size": 32,
            "group_alignment": 32,
            "supports_gpu_gemv": true,
            "supports_cpu_simd": false
        }"#;
        let parsed: QuantCodec = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.tier, QuantFormatTier::Experimental);
        assert_eq!(parsed.format_version, 0);
        assert!(!parsed.media_compatible);
    }

    #[test]
    fn builtin_quant_codec_registry_covers_tiers_and_custom_registration() {
        let mut reg = builtin_quant_codecs();
        assert_eq!(
            reg.all().len(),
            QuantCodecRegistry::with_builtins().all().len()
        );

        let prod_names: Vec<&str> = reg
            .by_tier(QuantFormatTier::Production)
            .into_iter()
            .map(|c| c.name.as_str())
            .collect();
        for name in [
            "dq2",
            "dq4",
            "dq6",
            "dq8",
            "q8_0",
            "w8a8-int8-convrot",
            "fp8-e4m3",
        ] {
            assert!(
                prod_names.contains(&name),
                "missing production codec {name} in {prod_names:?}"
            );
        }

        let exp_names: Vec<&str> = reg
            .by_tier(QuantFormatTier::Experimental)
            .into_iter()
            .map(|c| c.name.as_str())
            .collect();
        for name in [
            "dq2_64",
            "dq3",
            "dq3x",
            "dq4r",
            "dq5",
            "mxfp4",
            "nvfp4",
            "svdquant-w4a4",
        ] {
            assert!(
                exp_names.contains(&name),
                "missing experimental codec {name} in {exp_names:?}"
            );
        }

        assert!(reg.get("w8a8-int8-convrot").unwrap().media_compatible);
        assert!(reg.get("fp8-e4m3").unwrap().media_compatible);
        assert!(reg.get("svdquant-w4a4").unwrap().media_compatible);
        assert!(!reg.get("dq4").unwrap().media_compatible);
        assert_eq!(reg.get("dq4").unwrap().format_version, DUBU_FORMAT_VERSION);
        assert!(reg.get("does-not-exist").is_none());

        reg.register(QuantCodec {
            name: "custom-iq2".into(),
            bits_per_weight: 2.5,
            block_size: 64,
            group_alignment: 64,
            supports_gpu_gemv: true,
            supports_cpu_simd: false,
            tier: QuantFormatTier::Experimental,
            format_version: 1,
            media_compatible: false,
        });
        assert_eq!(reg.get("custom-iq2").unwrap().block_size, 64);

        // Re-registering by name replaces in place rather than duplicating.
        let count_before = reg.all().len();
        reg.register(QuantCodec {
            name: "custom-iq2".into(),
            bits_per_weight: 2.75,
            block_size: 64,
            group_alignment: 64,
            supports_gpu_gemv: true,
            supports_cpu_simd: true,
            tier: QuantFormatTier::Experimental,
            format_version: 2,
            media_compatible: false,
        });
        assert_eq!(reg.all().len(), count_before);
        assert_eq!(reg.get("custom-iq2").unwrap().format_version, 2);
    }
}
