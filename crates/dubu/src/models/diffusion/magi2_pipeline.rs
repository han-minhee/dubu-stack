//! Unified MAGI-2 Audio-Video Decode Pipeline (`MAGI-2-TurboVAED` + `EAR_VAE-44k`).
//!
//! Combines chunked video latent decoding (`48`-ch `4×16×16` -> `[B, 3, T_out, H*16, W*16]`)
//! and stereo 44.1 kHz audio latent decoding (`64`-ch `1024×` -> `[B, 2, A * 1024]`)
//! with per-modality timing telemetry and automatic GPU/CPU backend selection.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::kernels::Device;
use crate::models::diffusion::magi2_earvae::{
    EAR_VAE_SAMPLE_RATE, EarVaeConfig, EarVaeDecoder, GpuEarVaeDecoder,
};
use crate::models::diffusion::magi2_turbovae::{
    GpuMagi2TurboVaed, GpuTurboVaedPrecision, Magi2TurboVaed, Magi2TurboVaedConfig,
};

/// Synchronized video + audio latent inputs for unified MAGI-2 decoding.
#[derive(Debug, Clone)]
pub struct Magi2AvLatents {
    /// Video latents `[v_batch, v_channels, v_frames, v_h, v_w]`.
    pub video: Vec<f32>,
    pub v_batch: usize,
    pub v_frames: usize,
    pub v_h: usize,
    pub v_w: usize,
    /// Audio latents `[a_batch, a_frames, a_latent_dim]`.
    pub audio: Vec<f32>,
    pub a_batch: usize,
    pub a_frames: usize,
}

/// Measured wall-clock breakdown for one unified AV decode call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Magi2AvTimings {
    pub video_decode_ms: f64,
    pub audio_decode_ms: f64,
    pub total_ms: f64,
    pub video_frames: usize,
    pub audio_samples_per_ch: usize,
    pub sample_rate: u32,
}

/// Synchronized decoded video frames + stereo audio waveform.
#[derive(Debug, Clone)]
pub struct Magi2AvOutput {
    /// Decoded video `[B, 3, T_out, H_out, W_out]`.
    pub video: Vec<f32>,
    pub v_shape: [usize; 5],
    /// Decoded audio `[B, io_channels, S_out]`.
    pub audio: Vec<f32>,
    pub a_shape: [usize; 3],
    pub timings: Magi2AvTimings,
}

enum VideoBackend {
    Cpu(Magi2TurboVaed),
    Gpu(GpuMagi2TurboVaed),
}

enum AudioBackend {
    Cpu(EarVaeDecoder),
    Gpu(GpuEarVaeDecoder),
}

/// Unified MAGI-2 audio-video decoder owning both TurboVAED and EAR_VAE.
pub struct Magi2AvDecoder {
    video: VideoBackend,
    audio: AudioBackend,
    pub video_precision: GpuTurboVaedPrecision,
}

impl Magi2AvDecoder {
    /// Construct a CPU-only reference AV decoder.
    pub fn from_cpu(video: Magi2TurboVaed, audio: EarVaeDecoder) -> Self {
        Self {
            video: VideoBackend::Cpu(video),
            audio: AudioBackend::Cpu(audio),
            video_precision: GpuTurboVaedPrecision::F32,
        }
    }

    /// Upload both decoders onto `dev` (`F16Packed` enables direct implicit-GEMM
    /// FP16 WMMA for TurboVAED on RDNA HIP).
    pub fn from_host_gpu(
        dev: Arc<Device>,
        video: &Magi2TurboVaed,
        audio: &EarVaeDecoder,
        video_precision: GpuTurboVaedPrecision,
    ) -> Self {
        let gpu_v =
            GpuMagi2TurboVaed::from_host_with_precision(dev.clone(), video, video_precision);
        let gpu_a = GpuEarVaeDecoder::from_host(dev, audio);
        Self {
            video: VideoBackend::Gpu(gpu_v),
            audio: AudioBackend::Gpu(gpu_a),
            video_precision,
        }
    }

    /// Load real checkpoints from local directories (`turbovae_dir`: `config.json` +
    /// `model.safetensors`; `earvae_dir`: `model_config.json` + `ear_vae_44k.pyt` +
    /// optional `audio_latent_stats.safetensors`).
    pub fn load_gpu_from_dirs(
        dev: Arc<Device>,
        turbovae_dir: &Path,
        earvae_dir: &Path,
        video_precision: GpuTurboVaedPrecision,
    ) -> Result<(Self, f64)> {
        let t0 = Instant::now();
        let v_cfg_str = std::fs::read_to_string(turbovae_dir.join("config.json"))?;
        let v_cfg = Magi2TurboVaedConfig::from_json_str(&v_cfg_str)?;
        let v_cpu =
            Magi2TurboVaed::load_safetensors(&turbovae_dir.join("model.safetensors"), v_cfg)?;

        let a_cfg_str = std::fs::read_to_string(earvae_dir.join("model_config.json"))?;
        let a_cfg = EarVaeConfig::from_model_config_json(&a_cfg_str)?;
        let stats_path = earvae_dir.join("audio_latent_stats.safetensors");
        let stats_opt = stats_path.exists().then_some(stats_path.as_path());
        let a_cpu = EarVaeDecoder::load_pyt(&earvae_dir.join("ear_vae_44k.pyt"), stats_opt, a_cfg)?;

        let dec = Self::from_host_gpu(dev, &v_cpu, &a_cpu, video_precision);
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((dec, load_ms))
    }

    /// Decode synchronized video and audio latents and return both tensors plus timings.
    pub fn decode(&self, latents: &Magi2AvLatents) -> Result<Magi2AvOutput> {
        let t_total = Instant::now();

        let t_v = Instant::now();
        let (video, v_c, v_t, v_h, v_w) = match &self.video {
            VideoBackend::Cpu(m) => m.decode_cpu(
                &latents.video,
                latents.v_batch,
                latents.v_frames,
                latents.v_h,
                latents.v_w,
            )?,
            VideoBackend::Gpu(m) => m.decode_gpu(
                &latents.video,
                latents.v_batch,
                latents.v_frames,
                latents.v_h,
                latents.v_w,
            )?,
        };
        let video_decode_ms = t_v.elapsed().as_secs_f64() * 1e3;

        let t_a = Instant::now();
        let (audio, io_ch, hop) = match &self.audio {
            AudioBackend::Cpu(m) => (
                m.decode_cpu(&latents.audio, latents.a_batch, latents.a_frames)?,
                m.config.io_channels,
                m.config.hop_size(),
            ),
            AudioBackend::Gpu(m) => (
                m.decode_gpu(&latents.audio, latents.a_batch, latents.a_frames)?,
                m.config.io_channels,
                m.config.hop_size(),
            ),
        };
        let audio_decode_ms = t_a.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        let samples_per_ch = latents.a_frames * hop;

        ensure!(
            video.len() == latents.v_batch * v_c * v_t * v_h * v_w,
            "decoded video buffer len mismatch"
        );
        ensure!(
            audio.len() == latents.a_batch * io_ch * samples_per_ch,
            "decoded audio buffer len mismatch"
        );

        Ok(Magi2AvOutput {
            video,
            v_shape: [latents.v_batch, v_c, v_t, v_h, v_w],
            audio,
            a_shape: [latents.a_batch, io_ch, samples_per_ch],
            timings: Magi2AvTimings {
                video_decode_ms,
                audio_decode_ms,
                total_ms,
                video_frames: v_t,
                audio_samples_per_ch: samples_per_ch,
                sample_rate: EAR_VAE_SAMPLE_RATE,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;

    #[test]
    fn av_pipeline_synthetic_cpu_vs_gpu_parity() {
        let v_cfg = Magi2TurboVaedConfig::tiny_for_test();
        let a_cfg = EarVaeConfig::tiny_for_test();
        let v_cpu = Magi2TurboVaed::synthetic_for_test(v_cfg.clone(), 0xA11CE).unwrap();
        let a_cpu = EarVaeDecoder::synthetic_for_test(a_cfg.clone(), 0xB0B).unwrap();

        let lat = Magi2AvLatents {
            video: (0..v_cfg.latent_channels * 2 * 2 * 2)
                .map(|i| ((i as f32) * 0.11).sin() * 0.4)
                .collect(),
            v_batch: 1,
            v_frames: 2,
            v_h: 2,
            v_w: 2,
            audio: (0..4 * a_cfg.latent_dim)
                .map(|i| ((i as f32) * 0.17).cos() * 0.4)
                .collect(),
            a_batch: 1,
            a_frames: 4,
        };

        let cpu_pipe = Magi2AvDecoder::from_cpu(v_cpu.clone(), a_cpu.clone());
        let cpu_out = cpu_pipe.decode(&lat).unwrap();
        assert_eq!(cpu_out.v_shape, [1, 3, v_cfg.output_frames(2), 16, 16]);
        assert_eq!(cpu_out.a_shape, [1, 2, 4 * a_cfg.hop_size()]);
        assert!(cpu_out.video.iter().all(|v| v.is_finite()));
        assert!(cpu_out.audio.iter().all(|v| v.is_finite()));

        let Some(dev) = try_test_device() else {
            return;
        };
        let gpu_pipe =
            Magi2AvDecoder::from_host_gpu(dev, &v_cpu, &a_cpu, GpuTurboVaedPrecision::F32);
        let gpu_out = gpu_pipe.decode(&lat).unwrap();
        assert_eq!(gpu_out.v_shape, cpu_out.v_shape);
        assert_eq!(gpu_out.a_shape, cpu_out.a_shape);
        let v_diff = cpu_out
            .video
            .iter()
            .zip(&gpu_out.video)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let a_diff = cpu_out
            .audio
            .iter()
            .zip(&gpu_out.audio)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            v_diff < 1e-4 && a_diff < 1e-4,
            "AV pipeline parity mismatch: video={v_diff} audio={a_diff}"
        );
        eprintln!(
            "MAGI-2 AV pipeline synthetic CPU-vs-GPU: video_diff={v_diff:.3e} audio_diff={a_diff:.3e}"
        );
    }

    #[test]
    fn av_pipeline_live_checkpoints_gpu_decode_when_staged() {
        let (Ok(v_dir), Ok(a_dir)) = (
            std::env::var("DUBU_MAGI2_TURBOVAE_DIR"),
            std::env::var("DUBU_MAGI2_EARVAE_DIR"),
        ) else {
            return;
        };
        let Some(dev) = try_test_device() else {
            return;
        };
        let (pipe, load_ms) = Magi2AvDecoder::load_gpu_from_dirs(
            dev,
            Path::new(&v_dir),
            Path::new(&a_dir),
            GpuTurboVaedPrecision::F16Packed,
        )
        .unwrap();

        let lat = Magi2AvLatents {
            video: (0..48 * 2 * 16 * 16)
                .map(|i| ((i as f32) * 0.019).sin() * 0.5)
                .collect(),
            v_batch: 1,
            v_frames: 2,
            v_h: 16,
            v_w: 16,
            audio: (0..8 * 64)
                .map(|i| ((i as f32) * 0.09).sin() * 0.4)
                .collect(),
            a_batch: 1,
            a_frames: 8,
        };

        // Warmup + timed unified AV decode
        let _ = pipe.decode(&lat).unwrap();
        let out = pipe.decode(&lat).unwrap();
        assert_eq!(out.v_shape, [1, 3, 5, 256, 256]);
        assert_eq!(out.a_shape, [1, 2, 8192]);
        assert!(out.video.iter().all(|v| v.is_finite()));
        assert!(out.audio.iter().all(|v| v.is_finite()));
        let v_min = out.video.iter().copied().fold(f32::INFINITY, f32::min);
        let v_max = out.video.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let a_min = out.audio.iter().copied().fold(f32::INFINITY, f32::min);
        let a_max = out.audio.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(v_max > v_min, "AV pipeline video degenerate");
        assert!(a_max > a_min, "AV pipeline audio degenerate");
        eprintln!(
            "MAGI-2 AV pipeline LIVE: load={load_ms:.1}ms video={:.1}ms ({:?}) audio={:.1}ms ({:?}, {} Hz) total={:.1}ms v=[{v_min:.4},{v_max:.4}] a=[{a_min:.4},{a_max:.4}]",
            out.timings.video_decode_ms,
            out.v_shape,
            out.timings.audio_decode_ms,
            out.a_shape,
            out.timings.sample_rate,
            out.timings.total_ms,
        );
    }
}
