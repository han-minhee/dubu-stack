use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use dubu_core::{SsdOffloadConfig, SsdOffloadMode, UmaMemoryBudget};
use dubu_engine::{
    Engine, EngineConfig, GenerateParams, LoraDtype, LoraExecMode, LoraLoadSpec, LoraTargetPreset,
};
use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_kv::KvDType;
use dubu_models::{LoadOptions, generate_synthetic_lora_gguf, generate_synthetic_lora_peft};

#[derive(Args, Clone, Debug, Default)]
pub(crate) struct LoraCliArgs {
    /// LoRA adapter specs (`path`, `name=path`, or `name=path@scale`)
    #[arg(long = "lora")]
    pub lora: Vec<String>,
    /// LoRA execution mode: auto, naive, scale-folded, fused, packed, bgmv, moe-fused, merged-q8, merged-bf16
    #[arg(long, default_value = "auto")]
    pub lora_mode: String,
    /// Optional LoRA runtime storage override dtype: f16, bf16, f32
    #[arg(long)]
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
        /// Target preset: attn, attn-dn, attn-dn-shared, full-moe
        #[arg(long, default_value = "attn-dn")]
        preset: String,
        /// Weight dtype: f16, bf16, f32
        #[arg(long, default_value = "f16")]
        dtype: String,
        /// Standard deviation bound for synthetic LoRA A/B initialization
        #[arg(long, default_value_t = 0.01)]
        scale: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Output format: gguf or peft
        #[arg(long, default_value = "gguf")]
        format: String,
    },
    /// Sweep LoRA execution modes on a loaded model (throughput, VRAM, merge overhead, logit drift)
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
        #[arg(long, default_value = "q8_0")]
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

fn parse_kv_dtype_str(s: &str) -> Result<KvDType> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" => Ok(KvDType::F16),
        "q8" | "q8_0" => Ok(KvDType::Q8_0),
        "q4h" | "q4_h" => Ok(KvDType::Q4H),
        "k4v3h" | "k4_v3_h" => Ok(KvDType::K4V3H),
        "k4v2h" | "k4_v2_h" => Ok(KvDType::K4V2H),
        other => anyhow::bail!("unsupported kv-dtype '{other}'"),
    }
}

fn default_max_batch_for(dev: &UmaDevice) -> usize {
    if dev.profile.is_high_throughput_gpu() {
        1536
    } else if UmaMemoryBudget::detect_system_ram() <= 24 * 1024 * 1024 * 1024 {
        64
    } else {
        128
    }
}

fn eval_last_logits(engine: &Engine, tokens: &[u32]) -> Result<Vec<f32>> {
    let mut all = Vec::new();
    let eval_start = tokens.len().saturating_sub(2);
    engine.eval_chunk_logits(tokens, eval_start, |_pos, _target, logits| {
        all.extend_from_slice(logits);
    })?;
    Ok(all)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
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
        } => {
            let preset_parsed: LoraTargetPreset =
                preset.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
            let dtype_parsed: LoraDtype = dtype.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
            let (tensors, elems) = match format.to_ascii_lowercase().as_str() {
                "gguf" => generate_synthetic_lora_gguf(
                    Some(&model),
                    None,
                    &output,
                    rank,
                    alpha,
                    dtype_parsed,
                    preset_parsed,
                    scale,
                    seed,
                    None,
                )?,
                "peft" | "safetensors" => generate_synthetic_lora_peft(
                    Some(&model),
                    None,
                    &output,
                    rank,
                    alpha,
                    dtype_parsed,
                    preset_parsed,
                    scale,
                    seed,
                    None,
                )?,
                other => anyhow::bail!("unsupported format '{other}' (expected gguf or peft)"),
            };
            println!(
                "Generated synthetic {format} LoRA at {} (rank={}, alpha={}, preset={:?}, dtype={:?}, tensors={}, elems={})",
                output.display(),
                rank,
                alpha,
                preset_parsed,
                dtype_parsed,
                tensors,
                elems
            );
            Ok(())
        }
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
            let dev = UmaDevice::init(pref).context("failed to initialize CubeCL UMA device")?;
            let is_amd_uma = dev.profile.is_high_throughput_gpu();
            let kv_dt = parse_kv_dtype_str(&kv_dtype)?;
            let ssd_cfg = SsdOffloadConfig {
                mode: SsdOffloadMode::parse(&ssd_offload)?,
                ..SsdOffloadConfig::default()
            };
            let parsed_dtype: Option<LoraDtype> = match lora_dtype.as_deref() {
                Some(s) => Some(s.parse().map_err(|e| anyhow::anyhow!("{e}"))?),
                None => None,
            };
            let mut mode_list: Vec<LoraExecMode> = Vec::new();
            for m in modes.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                mode_list.push(m.parse().map_err(|e| anyhow::anyhow!("{e}"))?);
            }
            anyhow::ensure!(!mode_list.is_empty(), "empty --modes list");

            let max_batch = default_max_batch_for(&dev);
            let t_load = Instant::now();
            let mut engine = Engine::load(
                dev,
                &model,
                EngineConfig {
                    load_options: LoadOptions {
                        repack_soa: true,
                        use_cache: true,
                        ssd_offload: ssd_cfg,
                        ..LoadOptions::default()
                    },
                    max_context_len: ctx,
                    kv_dtype: kv_dt,
                    max_batch,
                    loras: Vec::new(),
                    ..EngineConfig::default()
                },
            )?;
            let base_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let vocab = engine.tokenizer.vocab_size().max(1);

            println!(
                "=== LoRA Benchmark Sweep (model={}, lora={}, base_load={:.1} ms, kv={:?}) ===",
                model.display(),
                lora.display(),
                base_load_ms,
                kv_dt
            );

            // Warmup kernel pipelines
            let warmup_ids: Vec<u32> = (0..64).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
            let _ = engine.generate_tokens(
                &warmup_ids,
                &GenerateParams {
                    max_tokens: 2,
                    temperature: 0.0,
                    stop_tokens: vec![],
                    ..GenerateParams::default()
                },
                None,
            )?;

            let cases: &[(usize, usize)] = if is_amd_uma {
                &[(64, 32), (128, 64), (512, 64)]
            } else {
                &[(64, 32), (128, 64)]
            };
            let run_suite = |eng: &Engine| -> Result<(f64, f64, f64, f64, f64)> {
                let mut pp64 = 0.0;
                let mut pp128 = 0.0;
                let mut pp512 = 0.0;
                let mut tg32 = 0.0;
                let mut tg64 = 0.0;
                for (idx, &(pp, tg)) in cases.iter().enumerate() {
                    let prompt_ids: Vec<u32> = (0..pp)
                        .map(|i| ((i * (7 + idx * 4) + idx * 1009 + 1) % vocab) as u32)
                        .collect();
                    let (_out, st) = eng.generate_tokens_isolated(
                        &prompt_ids,
                        &GenerateParams {
                            max_tokens: tg,
                            temperature: 0.0,
                            stop_tokens: vec![],
                            ..GenerateParams::default()
                        },
                        None,
                    )?;
                    match pp {
                        64 => {
                            pp64 = st.prefill_tok_s;
                            tg32 = st.decode_tok_s;
                        }
                        128 => {
                            pp128 = st.prefill_tok_s;
                            tg64 = st.decode_tok_s;
                        }
                        512 => {
                            pp512 = st.prefill_tok_s;
                            tg64 = st.decode_tok_s;
                        }
                        _ => {}
                    }
                }
                Ok((pp64, pp128, pp512, tg32, tg64))
            };

            let drift_tokens: Vec<u32> = (0..10).map(|i| ((i * 13 + 7) % vocab) as u32).collect();
            let base_logits = if check_drift {
                Some(eval_last_logits(&engine, &drift_tokens)?)
            } else {
                None
            };
            let (b_pp64, b_pp128, b_pp512, b_tg32, b_tg64) = run_suite(&engine)?;
            println!(
                "{:<14} | load/sw {:>8} | vram {:>8} | pp64 {:>7.2} | pp128 {:>7.2} | pp512 {:>7.2} | tg32 {:>6.2} | tg64 {:>6.2} | drift_naive {:>10} | drift_base {:>10}",
                "base", "0.0ms", "0.0MB", b_pp64, b_pp128, b_pp512, b_tg32, b_tg64, "n/a", "0.00e0"
            );

            let t_ad = Instant::now();
            let first_mode = mode_list[0];
            let adapter_name = engine.load_lora_mut(
                &lora,
                Some("bench".into()),
                scale,
                first_mode,
                parsed_dtype,
            )?;
            let first_load_ms = t_ad.elapsed().as_secs_f64() * 1000.0;

            let mut naive_logits = if check_drift {
                engine
                    .set_active_lora_mut(Some(adapter_name.clone()), Some(LoraExecMode::Naive))?;
                Some(eval_last_logits(&engine, &drift_tokens)?)
            } else {
                None
            };

            for (idx, &mode) in mode_list.iter().enumerate() {
                let t_sw = Instant::now();
                engine.set_active_lora_mut(Some(adapter_name.clone()), Some(mode))?;
                let switch_ms = if idx == 0 {
                    first_load_ms
                } else {
                    t_sw.elapsed().as_secs_f64() * 1000.0
                };
                let vram_mb = engine
                    .list_loras()
                    .into_iter()
                    .find(|i| i.name == adapter_name)
                    .map_or(0.0, |i| i.total_bytes as f64 / (1024.0 * 1024.0));
                let (pp64, pp128, pp512, tg32, tg64) = run_suite(&engine)?;
                let (d_naive, d_base) = if check_drift {
                    let cur = eval_last_logits(&engine, &drift_tokens)?;
                    if mode == LoraExecMode::Naive && naive_logits.is_none() {
                        naive_logits = Some(cur.clone());
                    }
                    let dn = naive_logits.as_ref().map_or(0.0, |n| max_abs_diff(&cur, n));
                    let db = base_logits.as_ref().map_or(0.0, |b| max_abs_diff(&cur, b));
                    (format!("{dn:.2e}"), format!("{db:.2e}"))
                } else {
                    ("n/a".into(), "n/a".into())
                };
                println!(
                    "{:<14} | load/sw {:>7.1}ms | vram {:>6.2}MB | pp64 {:>7.2} | pp128 {:>7.2} | pp512 {:>7.2} | tg32 {:>6.2} | tg64 {:>6.2} | drift_naive {:>10} | drift_base {:>10}",
                    mode.as_str(),
                    switch_ms,
                    vram_mb,
                    pp64,
                    pp128,
                    pp512,
                    tg32,
                    tg64,
                    d_naive,
                    d_base
                );
            }
            Ok(())
        }
    }
}
