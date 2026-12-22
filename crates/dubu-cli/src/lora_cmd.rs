use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use dubu_bench::micro::{
    LoraBenchRequest, SynthLoraRequest, generate_synthetic_lora, run_lora_bench,
};
use dubu_engine::{LoraDtype, LoraExecMode, LoraLoadSpec};
use dubu_kernels::{BackendPreference, Device};

use crate::parse_kv_dtype;

#[derive(Args, Clone, Debug, Default)]
pub(crate) struct LoraCliArgs {
    /// LoRA adapter specs (`path`, `name=path`, or `name=path@scale`)
    #[arg(long = "lora", help_heading = "LoRA Adapters")]
    pub lora: Vec<String>,
    /// LoRA execution mode: auto, naive, scale-folded, fused, packed, bgmv, moe-fused, merged-q8, merged-bf16
    #[arg(long, default_value = "auto", help_heading = "LoRA Adapters")]
    pub lora_mode: String,
    /// Optional LoRA runtime storage override dtype: f16, bf16, f32
    #[arg(long, help_heading = "LoRA Adapters")]
    pub lora_dtype: Option<String>,
}

impl LoraCliArgs {
    pub fn parse_specs(&self) -> Result<Vec<LoraLoadSpec>> {
        let mode: LoraExecMode = self.lora_mode.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
        let dtype: Option<LoraDtype> = match self.lora_dtype.as_deref() {
            Some(s) => Some(s.parse().map_err(|e| anyhow::anyhow!("{e}"))?),
            None => None,
        };
        let mut out = Vec::with_capacity(self.lora.len());
        for raw in &self.lora {
            let (name, rest) = if let Some((n, r)) = raw.split_once('=') {
                anyhow::ensure!(!n.is_empty(), "empty LoRA adapter name in '{raw}'");
                (Some(n.to_owned()), r)
            } else {
                (None, raw.as_str())
            };
            let (path_str, scale) = if let Some((p, sc)) = rest.rsplit_once('@')
                && let Ok(parsed_scale) = sc.parse::<f32>()
            {
                (p, parsed_scale)
            } else {
                (rest, 1.0f32)
            };
            out.push(LoraLoadSpec {
                path: PathBuf::from(path_str),
                name,
                scale,
                mode,
                dtype,
            });
        }
        Ok(out)
    }
}

#[derive(Subcommand)]
pub(crate) enum LoraAction {
    /// Generate a deterministic synthetic LoRA GGUF or PEFT safetensors adapter matching a base GGUF
    GenSynthetic {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(short = 'o', long)]
        output: PathBuf,
        #[arg(long, default_value_t = 16)]
        rank: usize,
        #[arg(long, default_value_t = 32.0)]
        alpha: f32,
        #[arg(long, default_value = "attn-dn")]
        preset: String,
        #[arg(long, default_value = "f16")]
        dtype: String,
        #[arg(long, default_value_t = 0.01)]
        scale: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "gguf")]
        format: String,
    },
    /// Sweep LoRA execution modes on a loaded model
    Bench {
        #[arg(short = 'm', long)]
        model: PathBuf,
        #[arg(long)]
        lora: PathBuf,
        #[arg(
            long,
            default_value = "naive,scale-folded,fused,packed,bgmv,moe-fused,merged-q8,merged-bf16"
        )]
        modes: String,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value = "q8")]
        kv_dtype: String,
        #[arg(long)]
        lora_dtype: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long, default_value_t = false)]
        check_drift: bool,
        #[arg(long, default_value = "auto")]
        ssd_offload: String,
    },
}

pub(crate) fn run_lora_command(action: LoraAction, backend: &str) -> Result<()> {
    match action {
        LoraAction::GenSynthetic {
            model,
            output,
            rank,
            alpha,
            preset,
            dtype,
            scale,
            seed,
            format,
        } => generate_synthetic_lora(&SynthLoraRequest {
            model,
            output,
            rank,
            alpha,
            preset,
            dtype,
            scale,
            seed,
            format,
        }),
        LoraAction::Bench {
            model,
            lora,
            modes,
            ctx,
            kv_dtype,
            lora_dtype,
            scale,
            check_drift,
            ssd_offload,
        } => {
            let pref = BackendPreference::parse(backend)?;
            let dev = Device::init(pref).context("failed to initialize CubeCL UMA device")?;
            let kv_dt = parse_kv_dtype(&kv_dtype)?;
            run_lora_bench(
                dev,
                &LoraBenchRequest {
                    model,
                    lora,
                    modes,
                    ctx,
                    kv_dtype: kv_dt,
                    lora_dtype,
                    scale,
                    check_drift,
                    ssd_offload,
                },
            )
        }
    }
}
