//! Extensible model-family capability registry for LLM and native media architectures.
//!
//! New architectures plug in by implementing their module under `arch/<family>/` or
//! `diffusion/<engine>/` and registering a [`ModelFamilySpec`] entry here.

use serde::{Deserialize, Serialize};

/// Orthogonal runtime capabilities supported by a model family.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilityFlags {
    pub npu_bridge: bool,
    pub prefix_cache: bool,
    pub mtp_spec: bool,
    pub lora: bool,
    pub tensor_parallel: bool,
    pub pipeline_parallel: bool,
    pub diffusion: bool,
    pub audio: bool,
}

impl ModelCapabilityFlags {
    /// Standard capability baseline for LLM architectures.
    pub const fn llm_default() -> Self {
        Self {
            npu_bridge: true,
            prefix_cache: true,
            mtp_spec: false,
            lora: true,
            tensor_parallel: true,
            pipeline_parallel: true,
            diffusion: false,
            audio: false,
        }
    }

    /// Standard capability baseline for native diffusion DiT engines.
    pub const fn diffusion_default() -> Self {
        Self {
            npu_bridge: true,
            prefix_cache: false,
            mtp_spec: false,
            lora: true,
            tensor_parallel: false,
            pipeline_parallel: false,
            diffusion: true,
            audio: false,
        }
    }
}

/// Declarative registration entry for an LLM or native media model family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFamilySpec {
    pub canonical_id: String,
    pub aliases: Vec<String>,
    pub display_name: String,
    pub capabilities: ModelCapabilityFlags,
}

/// Registry mapping canonical IDs and aliases to model capabilities.
#[derive(Debug, Clone, Default)]
pub struct ModelFamilyRegistry {
    families: Vec<ModelFamilySpec>,
}

impl ModelFamilyRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry pre-populated with all compiled-in `dubu-stack` model families.
    pub fn builtin() -> Self {
        let mut reg = Self::new();
        let llm = ModelCapabilityFlags::llm_default();
        #[cfg(any(feature = "model-qwen4", feature = "model-deepseek41"))]
        let llm_mtp = ModelCapabilityFlags {
            mtp_spec: true,
            ..llm
        };
        let builtins_llm: &[(&str, &[&str], &str, ModelCapabilityFlags)] = &[
            ("llama", &["llama3", "llama3.1", "llama3.2"], "Llama", llm),
            ("qwen2", &["qwen2.5"], "Qwen 2", llm),
            ("qwen3", &[], "Qwen 3", llm),
            ("qwen3_moe", &["qwen3moe"], "Qwen 3 MoE", llm),
            ("mixtral", &[], "Mixtral", llm),
            #[cfg(feature = "model-qwen4")]
            ("qwen4", &["qwen4_moe", "qwen4-35b-a3b"], "Qwen 4", llm_mtp),
            #[cfg(feature = "model-gemma4")]
            ("gemma4", &["gemma-4", "gemma4-31b"], "Gemma 4", llm),
            #[cfg(feature = "model-deepseek41")]
            (
                "deepseek_v41",
                &["deepseek41", "deepseek-v4.1-flash"],
                "DeepSeek V4.1 Flash",
                llm_mtp,
            ),
            #[cfg(feature = "model-inkling2")]
            ("inkling2", &["inkling2_loop"], "Inkling 2", llm),
            #[cfg(feature = "model-minimax-m3")]
            ("minimax_m3", &["minimax-m3"], "MiniMax M3", llm),
            #[cfg(feature = "model-hy4-flash")]
            ("hy4_flash", &["hy4-flash"], "HY4 Flash", llm),
            #[cfg(feature = "model-ernie55")]
            ("ernie55", &["ernie-5.5"], "ERNIE 5.5", llm),
            #[cfg(feature = "model-nemochonk")]
            (
                "nemochonk",
                &["mistral5_nemochonk", "mistral-5-nano"],
                "NemoChonk",
                llm,
            ),
            #[cfg(feature = "model-muse-glimmer")]
            ("muse_glimmer", &["muse-glimmer"], "Muse Glimmer", llm),
            #[cfg(feature = "model-ling3")]
            ("ling3", &["ling-3", "ling-3-3-flash"], "Ling 3", llm),
            #[cfg(feature = "model-llada3-live")]
            (
                "llada3_live",
                &["llada3-live", "llada_live", "llada3_live_text"],
                "LLaDA 3.0 Live",
                ModelCapabilityFlags { audio: true, ..llm },
            ),
            #[cfg(feature = "model-drama3")]
            (
                "fish_omni",
                &["drama3", "drama-3", "fish_omni_text"],
                "Fish Omni / Drama 3",
                ModelCapabilityFlags { audio: true, ..llm },
            ),
        ];
        for &(id, aliases, name, caps) in builtins_llm {
            reg.register(ModelFamilySpec {
                canonical_id: id.to_owned(),
                aliases: aliases.iter().map(|a| (*a).to_owned()).collect(),
                display_name: name.to_owned(),
                capabilities: caps,
            });
        }
        #[cfg(feature = "diffusion-core")]
        {
            let diff = ModelCapabilityFlags::diffusion_default();
            let builtins_diff: &[(&str, &[&str], &str)] = &[
                #[cfg(feature = "model-flux3")]
                (
                    "flux3_klein",
                    &["flux3", "flux.3-klein"][..],
                    "FLUX.3 Klein",
                ),
                #[cfg(feature = "model-krea2")]
                ("krea2_turbo", &["krea2"][..], "Krea 2 Turbo"),
                #[cfg(feature = "model-magi2")]
                ("magi2", &["magi-2"][..], "MAGI-2"),
                #[cfg(feature = "model-minimax-h3")]
                ("minimax_h3", &["minimax-h3"][..], "MiniMax H3"),
                #[cfg(feature = "model-dreamlite2")]
                (
                    "dreamlite2",
                    &["dreamlite-2", "dreamlite2-mobile"][..],
                    "DreamLite2",
                ),
            ];
            for &(id, aliases, name) in builtins_diff {
                reg.register(ModelFamilySpec {
                    canonical_id: id.to_owned(),
                    aliases: aliases.iter().map(|a| (*a).to_owned()).collect(),
                    display_name: name.to_owned(),
                    capabilities: diff,
                });
            }
        }
        #[cfg(feature = "audio-core")]
        {
            let audio = ModelCapabilityFlags {
                audio: true,
                ..ModelCapabilityFlags::default()
            };
            let builtins_audio: &[(&str, &[&str], &str)] = &[
                #[cfg(feature = "model-tinyasr")]
                ("tinyasr", &["tiny-asr"][..], "TinyASR"),
                #[cfg(feature = "model-groova-music")]
                (
                    "groova_music",
                    &["groova", "groova-music"][..],
                    "GroovaMusic",
                ),
            ];
            for &(id, aliases, name) in builtins_audio {
                reg.register(ModelFamilySpec {
                    canonical_id: id.to_owned(),
                    aliases: aliases.iter().map(|a| (*a).to_owned()).collect(),
                    display_name: name.to_owned(),
                    capabilities: audio,
                });
            }
        }
        reg
    }

    /// Register or replace a model family specification.
    pub fn register(&mut self, spec: ModelFamilySpec) {
        if let Some(existing) = self
            .families
            .iter_mut()
            .find(|f| f.canonical_id == spec.canonical_id)
        {
            *existing = spec;
        } else {
            self.families.push(spec);
        }
    }

    /// Look up a model family by canonical ID or alias (case-insensitive).
    pub fn find_by_alias(&self, name: &str) -> Option<&ModelFamilySpec> {
        let needle = name.trim().to_ascii_lowercase();
        self.families.iter().find(|f| {
            f.canonical_id.to_ascii_lowercase() == needle
                || f.aliases.iter().any(|a| a.to_ascii_lowercase() == needle)
        })
    }

    /// Return all registered model families.
    pub fn all(&self) -> &[ModelFamilySpec] {
        &self.families
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_registry_resolves_aliases_and_allows_extensions() {
        let mut reg = ModelFamilyRegistry::builtin();
        assert!(reg.find_by_alias("llama3").is_some());
        assert!(reg.find_by_alias("qwen3").is_some());

        #[cfg(feature = "model-qwen4")]
        {
            let q4 = reg.find_by_alias("qwen4-35b-a3b").expect("qwen4 alias");
            assert_eq!(q4.canonical_id, "qwen4");
            assert!(q4.capabilities.mtp_spec);
            assert!(q4.capabilities.npu_bridge);
        }
        #[cfg(feature = "model-minimax-h3")]
        {
            let h3 = reg.find_by_alias("minimax-h3").expect("minimax-h3 alias");
            assert!(h3.capabilities.diffusion);
            assert!(!h3.capabilities.prefix_cache);
        }
        #[cfg(feature = "model-dreamlite2")]
        {
            let dl2 = reg.find_by_alias("dreamlite-2").expect("dreamlite2 alias");
            assert!(dl2.capabilities.diffusion);
        }
        #[cfg(feature = "model-llada3-live")]
        {
            let ll = reg.find_by_alias("llada3-live").expect("llada3-live alias");
            assert!(ll.capabilities.audio);
        }
        #[cfg(feature = "model-drama3")]
        {
            let d3 = reg.find_by_alias("drama3").expect("drama3 alias");
            assert_eq!(d3.canonical_id, "fish_omni");
            assert!(d3.capabilities.audio);
        }
        #[cfg(feature = "model-tinyasr")]
        assert!(
            reg.find_by_alias("tinyasr")
                .expect("tinyasr")
                .capabilities
                .audio
        );
        #[cfg(feature = "model-groova-music")]
        assert!(
            reg.find_by_alias("groova-music")
                .expect("groova")
                .capabilities
                .audio
        );

        reg.register(ModelFamilySpec {
            canonical_id: "future_arch_v1".into(),
            aliases: vec!["future-1".into()],
            display_name: "Future Arch V1".into(),
            capabilities: ModelCapabilityFlags {
                audio: true,
                ..ModelCapabilityFlags::llm_default()
            },
        });
        let custom = reg.find_by_alias("FUTURE-1").expect("custom alias");
        assert_eq!(custom.canonical_id, "future_arch_v1");
        assert!(custom.capabilities.audio);
    }
}
