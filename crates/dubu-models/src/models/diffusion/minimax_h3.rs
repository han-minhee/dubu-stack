//! Native MiniMax H3 DiT scaffold: configs, 3D multimodal RoPE layout,
//! staged UMA residency planning, weight manifest inspection, and host reference denoiser.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::models::diffusion::{
    DiffusionBackend, DiffusionModality, LatentShape, RadialAttnConfig, RadialBlockSchedule,
    RectifiedFlowSchedule, plan_radial_block_schedule,
};
use dubu_core::gguf::GgufFile;

/// MiniMax H3 architectural variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MiniMaxH3Variant {
    Image33B,
    VideoFl2va33B,
}

/// Architectural configuration for MiniMax H3 dense single-stream DiT.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniMaxH3DitConfig {
    pub variant: MiniMaxH3Variant,
    pub modality: DiffusionModality,
    pub model_params_billions: f32,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub condition_dim: usize,
    pub token_refiner_layers: usize,
    pub adaln_table_size: usize,
    pub adaln_embed_dim: usize,
    pub patch_in_dim: usize,
    pub video_out_dim: usize,
    pub text_encoder_hidden_layer: usize,
    pub latent_channels: usize,
    pub spatial_downsample: u32,
    pub temporal_downsample: u32,
    pub patch_size: u32,
    pub default_steps: usize,
    pub default_cfg: f32,
    pub default_shift: f32,
    pub max_reference_images: usize,
    pub pdd_sigmas: Option<Vec<f32>>,
    pub estimated_text_encoder_bytes: u64,
    pub estimated_dit_bytes: u64,
    pub estimated_vae_bytes: u64,
}

impl MiniMaxH3DitConfig {
    /// Distilled 6-step MiniMax H3 Image configuration verified against
    /// `MiniMax-H3-Image-Pruned-Q4_K_M.gguf` (50 blocks, d=5376, 56 heads, Qwen3-VL-32B layer 50).
    pub fn image_33b() -> Self {
        Self {
            variant: MiniMaxH3Variant::Image33B,
            modality: DiffusionModality::Image,
            model_params_billions: 33.1,
            hidden_size: 5376,
            num_layers: 50,
            num_heads: 56,
            head_dim: 128,
            mlp_hidden: 14336,
            condition_dim: 5120,
            token_refiner_layers: 2,
            adaln_table_size: 1025,
            adaln_embed_dim: 8,
            patch_in_dim: 96,
            video_out_dim: 576,
            text_encoder_hidden_layer: 50,
            latent_channels: 24,
            spatial_downsample: 16,
            temporal_downsample: 1,
            patch_size: 2,
            default_steps: 6,
            default_cfg: 1.0,
            default_shift: 3.0,
            max_reference_images: 16,
            pdd_sigmas: Some(vec![
                1.0,
                0.967_523_7,
                0.887_548_5,
                0.75,
                0.532_773_9,
                0.232_008_87,
                0.0,
            ]),
            estimated_text_encoder_bytes: 14_576_977_960,
            estimated_dit_bytes: 11_573_106_304,
            estimated_vae_bytes: 1_168_505_312,
        }
    }

    /// MiniMax H3 FL2VA Video configuration verified against
    /// `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (50 blocks, d=5376, 56 heads).
    pub fn video_fl2va_33b() -> Self {
        Self {
            variant: MiniMaxH3Variant::VideoFl2va33B,
            modality: DiffusionModality::AudioVideo,
            model_params_billions: 33.0,
            hidden_size: 5376,
            num_layers: 50,
            num_heads: 56,
            head_dim: 128,
            mlp_hidden: 14336,
            condition_dim: 5120,
            token_refiner_layers: 2,
            adaln_table_size: 1025,
            adaln_embed_dim: 8,
            patch_in_dim: 96,
            video_out_dim: 96,
            text_encoder_hidden_layer: 50,
            latent_channels: 24,
            spatial_downsample: 16,
            temporal_downsample: 4,
            patch_size: 2,
            default_steps: 24,
            default_cfg: 5.0,
            default_shift: 3.0,
            max_reference_images: 16,
            pdd_sigmas: None,
            estimated_text_encoder_bytes: 15_687_142_551,
            estimated_dit_bytes: 20_970_379_616,
            estimated_vae_bytes: 2_811_065_184 + 605_254_808,
        }
    }

    /// Derive the video radial-attention block grid from latent frame geometry.
    ///
    /// `frame_tokens` is the number of DiT patch tokens per latent frame:
    /// `(latent_height / patch_size) * (latent_width / patch_size)`.
    pub fn radial_attn_config_for_latent_video(
        &self,
        latent_frames: usize,
        latent_height: usize,
        latent_width: usize,
        block_size: usize,
    ) -> Result<RadialAttnConfig> {
        ensure!(latent_frames > 0, "latent_frames must be > 0");
        let patch = self.patch_size as usize;
        ensure!(patch > 0, "patch_size must be > 0");
        ensure!(
            latent_height > 0 && latent_height.is_multiple_of(patch),
            "latent_height ({latent_height}) must be a positive multiple of patch_size ({patch})"
        );
        ensure!(
            latent_width > 0 && latent_width.is_multiple_of(patch),
            "latent_width ({latent_width}) must be a positive multiple of patch_size ({patch})"
        );
        let frame_tokens = (latent_height / patch)
            .checked_mul(latent_width / patch)
            .ok_or_else(|| anyhow::anyhow!("MiniMax H3 frame token count overflow"))?;
        Ok(RadialAttnConfig::new(latent_frames, frame_tokens).with_block_size(block_size))
    }

    /// Plan video radial-attention block skip metrics from pixel geometry.
    pub fn plan_radial_block_schedule_for_video(
        &self,
        target_w: u32,
        target_h: u32,
        target_frames: u32,
        block_size: usize,
    ) -> Result<RadialBlockSchedule> {
        let shape = LatentShape::from_pixel_dims(
            target_w,
            target_h,
            target_frames,
            self.spatial_downsample,
            self.temporal_downsample,
            self.latent_channels,
        )?;
        let config = self.radial_attn_config_for_latent_video(
            shape.frames,
            shape.height,
            shape.width,
            block_size,
        )?;
        plan_radial_block_schedule(&config)
    }

    /// Compact configuration for deterministic CPU forward-pass unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            variant: MiniMaxH3Variant::Image33B,
            modality: DiffusionModality::Image,
            model_params_billions: 0.0,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            head_dim: 8,
            mlp_hidden: 64,
            condition_dim: 16,
            token_refiner_layers: 1,
            adaln_table_size: 17,
            adaln_embed_dim: 8,
            patch_in_dim: 16,
            video_out_dim: 16,
            text_encoder_hidden_layer: 1,
            latent_channels: 4,
            spatial_downsample: 4,
            temporal_downsample: 1,
            patch_size: 2,
            default_steps: 3,
            default_cfg: 1.0,
            default_shift: 1.0,
            max_reference_images: 4,
            pdd_sigmas: Some(vec![1.0, 0.66, 0.33, 0.0]),
            estimated_text_encoder_bytes: 0,
            estimated_dit_bytes: 0,
            estimated_vae_bytes: 0,
        }
    }
}

/// Semantic role for each reference slot injected as `<Picture N>` in MiniMax H3 prompts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceRole {
    Concept,
    ClayBaseMesh,
    DepthMap,
    NormalMap,
    TurntableFirstFrame,
    TurntableLastFrame,
}

/// Reference image slot bound to a 1-indexed `<Picture N>` tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiniMaxH3ReferenceSlot {
    pub index: u8,
    pub role: ReferenceRole,
    pub width: u32,
    pub height: u32,
}

impl MiniMaxH3ReferenceSlot {
    pub fn prompt_tag(&self) -> String {
        format!("<Picture {}>", self.index)
    }
}

/// 3D multimodal RoPE coordinate `(temporal, vertical, horizontal)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RopeCoord3D {
    pub t: u32,
    pub y: u32,
    pub x: u32,
}

/// Staged Unified Memory Architecture (UMA) execution memory plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UmaStagedPlan {
    pub stage1_text_encode_bytes: u64,
    pub stage2_dit_denoise_bytes: u64,
    pub stage3_vae_decode_bytes: u64,
    pub kv_and_activation_headroom_bytes: u64,
    pub peak_working_set_bytes: u64,
}

/// Packed sequence plan and 3D RoPE grid for MiniMax H3 conditioning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MiniMaxH3ConditioningPlan {
    pub text_token_count: usize,
    pub reference_token_count: usize,
    pub target_token_count: usize,
    pub target_latent_shape: LatentShape,
    pub rope_coords: Vec<RopeCoord3D>,
    pub uma_plan: UmaStagedPlan,
}

impl MiniMaxH3ConditioningPlan {
    /// Number of target video tokens per latent frame in the packed DiT sequence.
    pub fn video_frame_tokens(&self) -> Result<usize> {
        let frames = self.target_latent_shape.frames;
        ensure!(frames > 0, "target latent frames must be > 0");
        ensure!(
            self.target_token_count.is_multiple_of(frames),
            "target token count ({}) is not divisible by latent frames ({frames})",
            self.target_token_count
        );
        Ok(self.target_token_count / frames)
    }

    /// Build a radial-attention config covering the plan's video target tokens.
    pub fn radial_attn_config(&self, block_size: usize) -> Result<RadialAttnConfig> {
        Ok(
            RadialAttnConfig::new(self.target_latent_shape.frames, self.video_frame_tokens()?)
                .with_block_size(block_size),
        )
    }

    /// Plan exact block-skip metrics and per-query active KV block ranges for this plan.
    pub fn plan_radial_block_schedule(&self, block_size: usize) -> Result<RadialBlockSchedule> {
        plan_radial_block_schedule(&self.radial_attn_config(block_size)?)
    }

    /// Validate dimensions/references and build packed 3D multimodal RoPE coordinates.
    pub fn build(
        config: &MiniMaxH3DitConfig,
        text_tokens: usize,
        refs: &[MiniMaxH3ReferenceSlot],
        target_w: u32,
        target_h: u32,
        target_frames: u32,
    ) -> Result<Self> {
        ensure!(
            refs.len() <= config.max_reference_images,
            "reference count ({}) exceeds MiniMax H3 limit ({})",
            refs.len(),
            config.max_reference_images
        );
        let align = config.spatial_downsample * config.patch_size;
        ensure!(
            target_w > 0 && target_w.is_multiple_of(align),
            "target width ({target_w}) must be a positive multiple of {align}"
        );
        ensure!(
            target_h > 0 && target_h.is_multiple_of(align),
            "target height ({target_h}) must be a positive multiple of {align}"
        );
        if config.modality == DiffusionModality::Image {
            ensure!(
                target_frames == 1,
                "MiniMax H3 Image requires target_frames == 1"
            );
        }

        let target_latent_shape = LatentShape::from_pixel_dims(
            target_w,
            target_h,
            target_frames,
            config.spatial_downsample,
            config.temporal_downsample,
            config.latent_channels,
        )?;

        let mut rope_coords = Vec::new();
        // Text tokens occupy temporal slot 0 along the x axis.
        for i in 0..text_tokens {
            rope_coords.push(RopeCoord3D {
                t: 0,
                y: 0,
                x: i as u32,
            });
        }

        let mut next_t: u32 = 1;
        let mut reference_token_count = 0usize;
        for slot in refs {
            ensure!(
                slot.index >= 1 && usize::from(slot.index) <= config.max_reference_images,
                "reference slot index ({}) must be in 1..={}",
                slot.index,
                config.max_reference_images
            );
            ensure!(
                slot.width > 0 && slot.width.is_multiple_of(align),
                "reference {} width ({}) must be a positive multiple of {align}",
                slot.index,
                slot.width
            );
            ensure!(
                slot.height > 0 && slot.height.is_multiple_of(align),
                "reference {} height ({}) must be a positive multiple of {align}",
                slot.index,
                slot.height
            );
            let py = slot.height / align;
            let px = slot.width / align;
            for y in 0..py {
                for x in 0..px {
                    rope_coords.push(RopeCoord3D { t: next_t, y, x });
                    reference_token_count += 1;
                }
            }
            next_t += 1;
        }

        let tgt_py = target_h / align;
        let tgt_px = target_w / align;
        let mut target_token_count = 0usize;
        for f in 0..target_latent_shape.frames {
            for y in 0..tgt_py {
                for x in 0..tgt_px {
                    rope_coords.push(RopeCoord3D {
                        t: next_t + f as u32,
                        y,
                        x,
                    });
                    target_token_count += 1;
                }
            }
        }

        let total_tokens = rope_coords.len() as u64;
        // Rough f16 activation/headroom reservation per packed token across attention buffers.
        let kv_and_activation_headroom_bytes = total_tokens
            .saturating_mul(config.hidden_size as u64)
            .saturating_mul(8);
        let stage1_text_encode_bytes =
            config.estimated_text_encoder_bytes + kv_and_activation_headroom_bytes / 2;
        let stage2_dit_denoise_bytes =
            config.estimated_dit_bytes + kv_and_activation_headroom_bytes;
        let stage3_vae_decode_bytes =
            config.estimated_vae_bytes + kv_and_activation_headroom_bytes / 4;
        let peak_working_set_bytes = stage1_text_encode_bytes
            .max(stage2_dit_denoise_bytes)
            .max(stage3_vae_decode_bytes);

        Ok(Self {
            text_token_count: text_tokens,
            reference_token_count,
            target_token_count,
            target_latent_shape,
            rope_coords,
            uma_plan: UmaStagedPlan {
                stage1_text_encode_bytes,
                stage2_dit_denoise_bytes,
                stage3_vae_decode_bytes,
                kv_and_activation_headroom_bytes,
                peak_working_set_bytes,
            },
        })
    }
}

/// Inspected metadata for a single MiniMax H3 weight file (GGUF or safetensors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniMaxH3WeightFileInfo {
    pub role: String,
    pub rel_path: String,
    pub format: String,
    pub exists: bool,
    pub byte_size: u64,
    pub tensor_count: Option<usize>,
    pub architecture: Option<String>,
    pub detected_blocks: Option<usize>,
    pub pdd_sigmas: Option<Vec<f32>>,
}

/// Inspection summary matching `catalog/media/models.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniMaxH3InspectionReport {
    pub variant: MiniMaxH3Variant,
    pub model_root: String,
    pub complete: bool,
    pub files: Vec<MiniMaxH3WeightFileInfo>,
}

/// Expected relative weight paths aligned with `catalog/media/models.json`.
pub struct MiniMaxH3WeightManifest;

impl MiniMaxH3WeightManifest {
    pub fn expected_files(variant: MiniMaxH3Variant) -> &'static [(&'static str, &'static str)] {
        match variant {
            MiniMaxH3Variant::Image33B => &[
                (
                    "diffusion",
                    "diffusion_models/MiniMax-H3-Image-Pruned-Q4_K_M.gguf",
                ),
                ("clip", "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
                ("vae", "vae/minimax_h3_image_vae_fp16.safetensors"),
            ],
            MiniMaxH3Variant::VideoFl2va33B => &[
                (
                    "diffusion",
                    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                ),
                (
                    "clip",
                    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                ),
                ("vae", "vae/minimax_h3_video_vae_int8_convrot.safetensors"),
                ("audio_vae", "vae/minimax_h3_audio_vae_fp32.safetensors"),
            ],
        }
    }

    /// Inspect a model root directory without loading tensor weights into memory.
    pub fn inspect_dir(
        model_root: &Path,
        variant: MiniMaxH3Variant,
    ) -> Result<MiniMaxH3InspectionReport> {
        let mut files = Vec::new();
        let mut complete = true;
        for &(role, rel_path) in Self::expected_files(variant) {
            let full = model_root.join(rel_path);
            let format = full
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("unknown")
                .to_ascii_lowercase();
            if !full.is_file() {
                complete = false;
                files.push(MiniMaxH3WeightFileInfo {
                    role: role.to_owned(),
                    rel_path: rel_path.to_owned(),
                    format,
                    exists: false,
                    byte_size: 0,
                    tensor_count: None,
                    architecture: None,
                    detected_blocks: None,
                    pdd_sigmas: None,
                });
                continue;
            }
            let byte_size = full.metadata()?.len();
            let (tensor_count, architecture, detected_blocks, pdd_sigmas) = match format.as_str() {
                "gguf" => {
                    let gguf = GgufFile::open(&full)
                        .with_context(|| format!("inspect GGUF header {}", full.display()))?;
                    let arch = gguf
                        .metadata
                        .get("general.architecture")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned);
                    let blocks = count_transformer_blocks(gguf.tensors.keys().map(String::as_str));
                    let sigmas = gguf
                        .metadata
                        .get("config")
                        .and_then(|v| v.as_str())
                        .and_then(parse_pdd_sigmas_from_config_json);
                    (Some(gguf.tensors.len()), arch, blocks, sigmas)
                }
                "safetensors" => {
                    let (count, blocks) = inspect_safetensors_header(&full)?;
                    (Some(count), None, blocks, None)
                }
                _ => (None, None, None, None),
            };
            files.push(MiniMaxH3WeightFileInfo {
                role: role.to_owned(),
                rel_path: rel_path.to_owned(),
                format,
                exists: true,
                byte_size,
                tensor_count,
                architecture,
                detected_blocks,
                pdd_sigmas,
            });
        }
        Ok(MiniMaxH3InspectionReport {
            variant,
            model_root: model_root.display().to_string(),
            complete,
            files,
        })
    }
}

fn count_transformer_blocks<'a>(names: impl Iterator<Item = &'a str>) -> Option<usize> {
    let mut blocks = std::collections::BTreeSet::new();
    for name in names {
        if let Some(rest) = name.strip_prefix("blocks.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            blocks.insert(idx);
        }
    }
    (!blocks.is_empty()).then_some(blocks.len())
}

fn parse_pdd_sigmas_from_config_json(raw: &str) -> Option<Vec<f32>> {
    let doc: serde_json::Value = serde_json::from_str(raw).ok()?;
    let arr = doc
        .get("transformer")
        .and_then(|t| t.get("pdd_sigmas"))
        .and_then(serde_json::Value::as_array)?;
    let sigmas: Option<Vec<f32>> = arr.iter().map(|v| v.as_f64().map(|f| f as f32)).collect();
    sigmas.filter(|v| !v.is_empty())
}

fn inspect_safetensors_header(path: &Path) -> Result<(usize, Option<usize>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("read safetensors header length {}", path.display()))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    ensure!(
        header_len <= 64 * 1024 * 1024,
        "safetensors header length ({header_len}) exceeds 64 MiB safety limit"
    );
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)
        .with_context(|| format!("read safetensors header {}", path.display()))?;
    let map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)
        .with_context(|| format!("parse safetensors header JSON {}", path.display()))?;
    let count = map.keys().filter(|k| k.as_str() != "__metadata__").count();
    let blocks = count_transformer_blocks(map.keys().map(String::as_str));
    Ok((count, blocks))
}

/// Deterministic CPU reference denoiser for testing the Rectified Flow loop end-to-end
/// before CubeCL DiT kernels land.
#[derive(Debug, Clone)]
pub struct MiniMaxH3HostReferenceDenoiser {
    pub config: MiniMaxH3DitConfig,
}

impl MiniMaxH3HostReferenceDenoiser {
    pub fn new(config: MiniMaxH3DitConfig) -> Self {
        Self { config }
    }

    /// Execute a full Rectified Flow Euler denoising pass from initial noise latent.
    pub fn denoise(
        &self,
        initial_latent: &[f32],
        shape: LatentShape,
        conditioning: &[f32],
        schedule: &RectifiedFlowSchedule,
    ) -> Result<Vec<f32>> {
        let expected = shape.element_count()?;
        ensure!(
            initial_latent.len() == expected,
            "initial_latent length ({}) != shape element_count ({expected})",
            initial_latent.len()
        );
        let sigmas = schedule.sigmas();
        let mut sample = initial_latent.to_vec();
        for pair in sigmas.windows(2) {
            let sigma = pair[0];
            let next_sigma = pair[1];
            let dt = next_sigma - sigma;
            let velocity = self.predict_velocity(&sample, shape, sigma, conditioning)?;
            RectifiedFlowSchedule::euler_step(&mut sample, &velocity, dt)?;
        }
        Ok(sample)
    }
}

impl DiffusionBackend for MiniMaxH3HostReferenceDenoiser {
    fn name(&self) -> &'static str {
        "minimax-h3-host-ref"
    }

    fn modality(&self) -> DiffusionModality {
        self.config.modality
    }

    fn predict_velocity(
        &self,
        latent: &[f32],
        shape: LatentShape,
        sigma: f32,
        conditioning: &[f32],
    ) -> Result<Vec<f32>> {
        let expected = shape.element_count()?;
        ensure!(
            latent.len() == expected,
            "latent length ({}) != shape element_count ({expected})",
            latent.len()
        );
        if conditioning.is_empty() {
            bail!("conditioning slice must be non-empty");
        }
        // Simple deterministic linear velocity pulling latent toward conditioning signal.
        let scale = 1.0 / (1.0 + sigma.max(0.0));
        let mut velocity = Vec::with_capacity(latent.len());
        for (idx, &x) in latent.iter().enumerate() {
            let target = conditioning[idx % conditioning.len()];
            velocity.push((x - target) * scale);
        }
        Ok(velocity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};
    use std::io::Write;

    #[test]
    fn rectified_flow_schedule_is_monotonic() {
        let sched = RectifiedFlowSchedule::new(6, 3.0).unwrap();
        let sigmas = sched.sigmas();
        assert_eq!(sigmas.len(), 7);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(*sigmas.last().unwrap(), 0.0);
        for w in sigmas.windows(2) {
            assert!(w[0] > w[1], "expected strict decrease: {} > {}", w[0], w[1]);
        }
    }

    #[test]
    fn conditioning_plan_builds_3d_rope_and_rejects_excess_refs() {
        let cfg = MiniMaxH3DitConfig::image_33b();
        let refs = vec![
            MiniMaxH3ReferenceSlot {
                index: 1,
                role: ReferenceRole::Concept,
                width: 512,
                height: 512,
            },
            MiniMaxH3ReferenceSlot {
                index: 2,
                role: ReferenceRole::ClayBaseMesh,
                width: 512,
                height: 512,
            },
        ];
        assert_eq!(refs[0].prompt_tag(), "<Picture 1>");
        let plan = MiniMaxH3ConditioningPlan::build(&cfg, 32, &refs, 1024, 1024, 1).unwrap();
        // 512/32 = 16 -> 16*16 = 256 per ref; 1024/32 = 32 -> 32*32 = 1024 target
        assert_eq!(plan.text_token_count, 32);
        assert_eq!(plan.reference_token_count, 512);
        assert_eq!(plan.target_token_count, 1024);
        assert_eq!(plan.rope_coords.len(), 32 + 512 + 1024);
        assert_eq!(plan.target_latent_shape.channels, 24);
        assert_eq!(plan.target_latent_shape.height, 64);
        assert_eq!(plan.target_latent_shape.width, 64);
        assert!(plan.uma_plan.peak_working_set_bytes >= cfg.estimated_text_encoder_bytes);

        let too_many: Vec<MiniMaxH3ReferenceSlot> = (1..=17)
            .map(|i| MiniMaxH3ReferenceSlot {
                index: i as u8,
                role: ReferenceRole::Concept,
                width: 512,
                height: 512,
            })
            .collect();
        assert!(MiniMaxH3ConditioningPlan::build(&cfg, 8, &too_many, 512, 512, 1).is_err());
    }

    #[test]
    fn radial_video_schedule_matches_minimax_conditioning_token_math() {
        let cfg = MiniMaxH3DitConfig::video_fl2va_33b();
        for pixel_frames in [4u32, 16, 64] {
            let plan =
                MiniMaxH3ConditioningPlan::build(&cfg, 16, &[], 1024, 1024, pixel_frames).unwrap();
            let config = plan.radial_attn_config(64).unwrap();
            let frame_tokens = plan.video_frame_tokens().unwrap();
            assert_eq!(config.num_frames, plan.target_latent_shape.frames);
            assert_eq!(config.frame_tokens, frame_tokens);
            assert_eq!(config.block_size, 64);

            let schedule = plan.plan_radial_block_schedule(64).unwrap();
            assert_eq!(schedule.num_frames, plan.target_latent_shape.frames);
            assert_eq!(schedule.frame_tokens, frame_tokens);
            assert_eq!(
                schedule.total_tokens,
                plan.target_latent_shape.frames * frame_tokens
            );
            assert_eq!(schedule.num_blocks, schedule.total_tokens.div_ceil(64));
            assert_eq!(schedule.total_blocks, schedule.num_blocks.pow(2));
            let summed: usize = schedule
                .query_active_ranges
                .iter()
                .map(|spans| spans.iter().map(|s| s.end - s.start).sum::<usize>())
                .sum();
            assert_eq!(summed, schedule.active_blocks);
            assert!(
                (schedule.density - schedule.active_blocks as f64 / schedule.total_blocks as f64)
                    .abs()
                    < 1e-12
            );
            assert_ne!(schedule.active_blocks, 0);
        }
        let pixel_plan = cfg
            .plan_radial_block_schedule_for_video(1024, 1024, 64, 64)
            .unwrap();
        assert_eq!(pixel_plan.num_frames, 16); // (64 - 1) / 4 + 1
        assert_eq!(pixel_plan.frame_tokens, 1024);
    }

    #[test]
    fn manifest_inspects_synthetic_gguf_and_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let diff_path = tmp
            .path()
            .join("diffusion_models/MiniMax-H3-Image-Pruned-Q4_K_M.gguf");
        let clip_path = tmp
            .path()
            .join("text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf");
        let vae_path = tmp.path().join("vae/minimax_h3_image_vae_fp16.safetensors");
        std::fs::create_dir_all(diff_path.parent().unwrap()).unwrap();
        std::fs::create_dir_all(clip_path.parent().unwrap()).unwrap();
        std::fs::create_dir_all(vae_path.parent().unwrap()).unwrap();

        let mut gw = GgufWriter::new();
        gw.add_kv(
            "general.architecture",
            GgufValue::String("minimax-h3".into()),
        );
        gw.add_tensor("blocks.0.attn.weight", vec![4], GgmlType::F32, &[0u8; 16]);
        gw.write_to(&diff_path).unwrap();

        let mut cw = GgufWriter::new();
        cw.add_kv("general.architecture", GgufValue::String("qwen3vl".into()));
        cw.add_tensor("model.norm.weight", vec![4], GgmlType::F32, &[0u8; 16]);
        cw.write_to(&clip_path).unwrap();

        let header = br#"{"__metadata__":{"format":"pt"},"decoder.weight":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut vf = File::create(&vae_path).unwrap();
        vf.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        vf.write_all(header).unwrap();
        vf.write_all(&[0u8; 4]).unwrap();

        let report =
            MiniMaxH3WeightManifest::inspect_dir(tmp.path(), MiniMaxH3Variant::Image33B).unwrap();
        assert!(report.complete);
        assert_eq!(report.files.len(), 3);
        assert_eq!(report.files[0].architecture.as_deref(), Some("minimax-h3"));
        assert_eq!(report.files[0].tensor_count, Some(1));
        assert_eq!(report.files[2].tensor_count, Some(1));
    }

    #[test]
    fn host_reference_denoiser_moves_latent_toward_conditioning() {
        let cfg = MiniMaxH3DitConfig::image_33b();
        let denoiser = MiniMaxH3HostReferenceDenoiser::new(cfg);
        let shape = LatentShape {
            batch: 1,
            channels: 2,
            frames: 1,
            height: 2,
            width: 2,
        };
        let init = vec![1.0f32; 8];
        let cond = vec![0.0f32; 8];
        let sched = RectifiedFlowSchedule::new(6, 1.0).unwrap();
        let out = denoiser.denoise(&init, shape, &cond, &sched).unwrap();
        let init_err: f32 = init.iter().map(|v| v.abs()).sum();
        let out_err: f32 = out.iter().map(|v| v.abs()).sum();
        assert!(
            out_err < init_err,
            "expected error decrease: {out_err} < {init_err}"
        );
    }

    #[test]
    fn inspects_real_staged_media_root() {
        let Ok(root) = std::env::var("DUBU_REAL_MEDIA_ROOT") else {
            return;
        };
        let path = Path::new(&root);
        let img = MiniMaxH3WeightManifest::inspect_dir(path, MiniMaxH3Variant::Image33B).unwrap();
        assert!(img.complete, "image checkpoints incomplete: {img:?}");
        assert_eq!(img.files[0].detected_blocks, Some(50));
        let sigmas = img.files[0]
            .pdd_sigmas
            .as_ref()
            .expect("expected pdd_sigmas in GGUF config KV");
        assert_eq!(sigmas.len(), 7);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert!((sigmas[6] - 0.0).abs() < 1e-6);

        let vid =
            MiniMaxH3WeightManifest::inspect_dir(path, MiniMaxH3Variant::VideoFl2va33B).unwrap();
        assert!(vid.complete, "video checkpoints incomplete: {vid:?}");
        assert_eq!(vid.files[0].detected_blocks, Some(50));
    }
}
