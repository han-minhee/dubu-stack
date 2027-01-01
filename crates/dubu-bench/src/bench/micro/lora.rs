use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use dubu_core::core::{MemoryBudget, SsdOffloadConfig, SsdOffloadMode};
use dubu_engine::engine::{
    Engine, EngineConfig, GenerateParams, LoraDtype, LoraExecMode, LoraTargetPreset,
};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::KvDType;
use dubu_models::models::{
    LoadOptions, generate_synthetic_lora_gguf, generate_synthetic_lora_peft,
};

#[derive(Debug, Clone)]
pub struct SynthLoraRequest {
    pub model: PathBuf,
    pub output: PathBuf,
    pub rank: usize,
    pub alpha: f32,
    pub preset: String,
    pub dtype: String,
    pub scale: f32,
    pub seed: u64,
    pub format: String,
}

#[derive(Debug, Clone)]
pub struct LoraBenchRequest {
    pub model: PathBuf,
    pub lora: PathBuf,
    pub modes: String,
    pub ctx: usize,
    pub kv_dtype: KvDType,
    pub lora_dtype: Option<String>,
    pub scale: f32,
    pub check_drift: bool,
    pub ssd_offload: String,
}

pub fn generate_synthetic_lora(req: &SynthLoraRequest) -> Result<()> {
    let preset_parsed: LoraTargetPreset = req.preset.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
    let dtype_parsed: LoraDtype = req.dtype.parse().map_err(|e| anyhow::anyhow!("{e}"))?;
    let (tensors, elems) = match req.format.to_ascii_lowercase().as_str() {
        "gguf" => generate_synthetic_lora_gguf(
            Some(&req.model),
            None,
            &req.output,
            req.rank,
            req.alpha,
            dtype_parsed,
            preset_parsed,
            req.scale,
            req.seed,
            None,
        )?,
        "peft" | "safetensors" => generate_synthetic_lora_peft(
            Some(&req.model),
            None,
            &req.output,
            req.rank,
            req.alpha,
            dtype_parsed,
            preset_parsed,
            req.scale,
            req.seed,
            None,
        )?,
        other => bail!("unsupported format '{other}' (expected gguf or peft)"),
    };
    println!(
        "Generated synthetic {} LoRA at {} (rank={}, alpha={}, preset={:?}, dtype={:?}, tensors={}, elems={})",
        req.format,
        req.output.display(),
        req.rank,
        req.alpha,
        preset_parsed,
        dtype_parsed,
        tensors,
        elems
    );
    Ok(())
}

fn default_max_batch_for(dev: &Device) -> usize {
    if dev.profile.is_high_throughput_gpu() {
        1536
    } else if MemoryBudget::detect_system_ram() <= 24 * 1024 * 1024 * 1024 {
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

pub fn run_lora_bench(dev: Device, req: &LoraBenchRequest) -> Result<()> {
    let is_amd_uma = dev.profile.is_high_throughput_gpu();
    let ssd_cfg = SsdOffloadConfig {
        mode: SsdOffloadMode::parse(&req.ssd_offload)?,
        ..SsdOffloadConfig::default()
    };
    let parsed_dtype: Option<LoraDtype> = match req.lora_dtype.as_deref() {
        Some(s) => Some(s.parse().map_err(|e| anyhow::anyhow!("{e}"))?),
        None => None,
    };
    let mut mode_list: Vec<LoraExecMode> = Vec::new();
    for m in req
        .modes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        mode_list.push(m.parse().map_err(|e| anyhow::anyhow!("{e}"))?);
    }
    ensure!(!mode_list.is_empty(), "empty --modes list");

    let max_batch = default_max_batch_for(&dev);
    let t_load = Instant::now();
    let mut engine = Engine::load(
        dev,
        &req.model,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                ssd_offload: ssd_cfg,
                ..LoadOptions::default()
            },
            max_context_len: req.ctx,
            kv_dtype: req.kv_dtype,
            max_batch,
            loras: Vec::new(),
            ..EngineConfig::default()
        },
    )?;
    let base_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let vocab = engine.tokenizer.vocab_size().max(1);

    println!(
        "=== LoRA Benchmark Sweep (model={}, lora={}, base_load={:.1} ms, kv={:?}) ===",
        req.model.display(),
        req.lora.display(),
        base_load_ms,
        req.kv_dtype
    );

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
    let base_logits = if req.check_drift {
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
        &req.lora,
        Some("bench".into()),
        req.scale,
        first_mode,
        parsed_dtype,
    )?;
    let first_load_ms = t_ad.elapsed().as_secs_f64() * 1000.0;

    let mut naive_logits = if req.check_drift {
        engine.set_active_lora_mut(Some(adapter_name.clone()), Some(LoraExecMode::Naive))?;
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
        let (d_naive, d_base) = if req.check_drift {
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
