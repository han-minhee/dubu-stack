use std::path::PathBuf;

use dubu_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
use dubu_kernels::{BackendPreference, UmaDevice};
use dubu_kv::{KvDType, PagedKvCache};

use super::deepseek41::CpuDeepSeekV41Model;
use super::gemma4::CpuGemma4Model;
use super::hy4_flash::CpuHy4FlashModel;
use super::inkling2::CpuInkling2Model;
use super::minimax_m3::CpuMiniMaxM3Model;
use super::qwen4::CpuQwen4Model;
use crate::config::{ModelArch, ModelConfig};
use crate::model::TransformerModel;
use crate::scratch::ExecutionScratch;
use crate::weights::LoadOptions;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32(scale)).collect()
    }

    fn norm_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| 0.8 + 0.4 * ((self.next_u32() as f32) / (u32::MAX as f32)))
            .collect()
    }
}

struct TempGguf(PathBuf);

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Owned GGUF builder that stores backing byte buffers and writes them through `GgufWriter`.
struct GgufBuilder {
    kvs: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn add_str(&mut self, k: &str, v: &str) {
        self.kvs
            .push((k.to_owned(), GgufValue::String(v.to_owned())));
    }

    fn add_u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_owned(), GgufValue::U32(v)));
    }

    fn add_f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_owned(), GgufValue::F32(v)));
    }

    fn add_bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.to_owned(), GgufValue::Bool(v)));
    }

    fn add_u32_array(&mut self, k: &str, v: &[u32]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::U32).collect()),
        ));
    }

    fn add_i32_array(&mut self, k: &str, v: &[i32]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::I32).collect()),
        ));
    }

    fn add_u64_array(&mut self, k: &str, v: &[u64]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::U64).collect()),
        ));
    }

    fn add_bool_array(&mut self, k: &str, v: &[bool]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::Bool).collect()),
        ));
    }

    fn add_f32_array(&mut self, k: &str, v: &[f32]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::F32).collect()),
        ));
    }

    fn add_vec(&mut self, name: &str, v: &[f32]) {
        self.tensors
            .push((name.to_owned(), vec![v.len()], GgmlType::F32, f32_bytes(v)));
    }

    fn add_mat(&mut self, name: &str, cols: usize, rows: usize, rng: &mut Rng, scale: f32) {
        let data = rng.vec(rows * cols, scale);
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows],
            GgmlType::F32,
            f32_bytes(&data),
        ));
    }

    fn add_3d(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        slices: usize,
        rng: &mut Rng,
        scale: f32,
    ) {
        let data = rng.vec(slices * rows * cols, scale);
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::F32,
            f32_bytes(&data),
        ));
    }

    fn add_mat_q8(&mut self, name: &str, cols: usize, rows: usize, rng: &mut Rng, scale: f32) {
        let mut raw = Vec::new();
        for _ in 0..rows {
            let row = rng.vec(cols, scale);
            raw.extend_from_slice(&dubu_core::quantize_q8_0_row(&row).unwrap());
        }
        self.tensors
            .push((name.to_owned(), vec![cols, rows], GgmlType::Q8_0, raw));
    }

    fn add_3d_q8(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        slices: usize,
        rng: &mut Rng,
        scale: f32,
    ) {
        let mut raw = Vec::new();
        for _ in 0..slices * rows {
            let row = rng.vec(cols, scale);
            raw.extend_from_slice(&dubu_core::quantize_q8_0_row(&row).unwrap());
        }
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::Q8_0,
            raw,
        ));
    }

    fn add_3d_mxfp4(&mut self, name: &str, cols: usize, rows: usize, slices: usize, rng: &mut Rng) {
        assert!(cols.is_multiple_of(32));
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(slices * rows * blocks_per_row * 17);
        for _ in 0..slices * rows * blocks_per_row {
            let e = 123u8 + ((rng.next_u32() % 5) as u8);
            raw.push(e);
            for _ in 0..16 {
                raw.push((rng.next_u32() & 0xFF) as u8);
            }
        }
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::MXFP4,
            raw,
        ));
    }

    fn open(&self, tag: &str) -> (TempGguf, GgufFile) {
        let mut w = GgufWriter::new();
        for (k, v) in &self.kvs {
            w.add_kv(k, v.clone());
        }
        for (name, dims, dt, bytes) in &self.tensors {
            w.add_tensor(name, dims.clone(), *dt, bytes);
        }
        let path = std::env::temp_dir().join(format!(
            "uma_frontier_test_{tag}_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).expect("write temp synthetic gguf");
        let gguf = GgufFile::open(&path).expect("open temp synthetic gguf");
        (TempGguf(path), gguf)
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn assert_logits_close(tag: &str, gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{tag}: logit length mismatch");
    let mut max_diff = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        assert!(g.is_finite(), "{tag}: GPU logit[{i}] is non-finite ({g})");
        assert!(c.is_finite(), "{tag}: CPU logit[{i}] is non-finite ({c})");
        let d = (g - c).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    assert!(
        max_diff < tol,
        "{tag}: max_abs_diff={max_diff:.6} >= {tol:.6} at idx {max_idx} (gpu={}, cpu={})",
        gpu[max_idx],
        cpu[max_idx]
    );
    assert_eq!(
        argmax(gpu),
        argmax(cpu),
        "{tag}: argmax mismatch (gpu={}, cpu={}, max_diff={max_diff:.6})",
        argmax(gpu),
        argmax(cpu)
    );
}

fn gpu_device() -> UmaDevice {
    UmaDevice::init(BackendPreference::Auto).expect("GPU device required for frontier parity tests")
}

fn build_synthetic_qwen4_hybrid_gguf(tag: &str) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(4001);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let rot_dim = 8usize;
    let hc = 2usize;
    let hc_rank = 4usize;
    let dk = 8usize;
    let dv = 8usize;
    let nkh = 2usize;
    let nvh = 2usize;
    let d_conv = 3usize;
    let conv_ch = dk * nkh * 2 + dv * nvh;
    let val_dim = dv * nvh;
    let idx_h = 2usize;
    let idx_d = 8usize;
    let kpool = 2usize;
    let n_experts = 4usize;
    let n_used = 2usize;
    let e_inter = 12usize;
    let s_inter = 8usize;
    let p_heads = 2usize;
    let p_dim = 8usize;
    let p_vocab = 16usize;
    let ple_kern = 2usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", n_layers as u32);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_experts as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.dsv4.hc_mult", hc as u32);
    w.add_u32("qwen4exp.full_attention_interval", 2);
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.kpool", kpool as u32);
    w.add_u32("qwen4exp.attention.indexer.top_k", 4);
    w.add_u32_array("qwen4exp.ple.layers", &[0]);
    w.add_u32("qwen4exp.ple.ngram_size", 2);
    w.add_u32("qwen4exp.ple.n_heads", p_heads as u32);
    w.add_u32("qwen4exp.ple.heads_per_ngram", p_heads as u32);
    w.add_u64_array("qwen4exp.ple.layer_multipliers", &[131, 257]);
    w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[8, 8]);
    w.add_u64_array("qwen4exp.ple.head_offsets", &[0, 8]);
    w.add_u32("qwen4exp.ple.eos_token_id", 0);
    w.add_u32("qwen4exp.ple.conv_kernel", ple_kern as u32);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("per_layer_tok_embd.weight", p_dim, p_vocab, &mut rng, 0.2);
    w.add_vec("hc_head_norm.weight", &rng.norm_vec(h));
    w.add_mat("hc_head_down.weight", hc * h, hc_rank, &mut rng, 0.2);
    w.add_mat("hc_head_up.weight", hc_rank, hc, &mut rng, 0.2);

    let add_hc = |w: &mut GgufBuilder, pfx: &str, rng: &mut Rng| {
        w.add_vec(&format!("{pfx}_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("{pfx}_down.weight"), hc * h, hc_rank, rng, 0.2);
        w.add_mat(&format!("{pfx}_up.weight"), hc_rank, hc, rng, 0.2);
        w.add_mat(&format!("{pfx}_inject.weight"), hc * h, hc, rng, 0.15);
    };
    let add_qsa = |w: &mut GgufBuilder, l: usize, rng: &mut Rng| {
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, 2 * nh * hd, rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_k.weight"), h, nkv * hd, rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_v.weight"), h, nkv * hd, rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_output.weight"), nh * hd, h, rng, 0.2);
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        w.add_mat(
            &format!("blk.{l}.attn_indexer_q.weight"),
            h,
            idx_h * idx_d,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_indexer_k.weight"),
            h,
            idx_d,
            rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_indexer_q_norm.weight"),
            &rng.norm_vec(idx_d),
        );
        w.add_vec(
            &format!("blk.{l}.attn_indexer_k_norm.weight"),
            &rng.norm_vec(idx_d),
        );
    };
    let add_moe = |w: &mut GgufBuilder, l: usize, rng: &mut Rng| {
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
            rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_experts,
            rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            h,
            1,
            rng,
            0.2,
        );
    };

    // Layer 0: Gated DeltaNet + PLE
    add_hc(&mut w, "blk.0.hc_attn", &mut rng);
    add_hc(&mut w, "blk.0.hc_ffn", &mut rng);
    w.add_mat("blk.0.attn_qkv.weight", h, conv_ch, &mut rng, 0.2);
    w.add_mat("blk.0.attn_gate.weight", h, val_dim, &mut rng, 0.2);
    w.add_mat("blk.0.ssm_beta.weight", h, nvh, &mut rng, 0.2);
    w.add_mat("blk.0.ssm_alpha.weight", h, nvh, &mut rng, 0.2);
    w.add_vec("blk.0.ssm_dt.bias", &rng.vec(nvh, 0.2));
    w.add_vec("blk.0.ssm_a", &rng.norm_vec(nvh));
    w.add_vec("blk.0.ssm_conv1d.weight", &rng.vec(d_conv * conv_ch, 0.15));
    w.add_vec("blk.0.ssm_norm.weight", &rng.norm_vec(dv));
    w.add_mat("blk.0.ssm_out.weight", val_dim, h, &mut rng, 0.2);
    w.add_mat(
        "blk.0.ple_key.weight",
        p_heads * p_dim,
        hc * h,
        &mut rng,
        0.15,
    );
    w.add_mat("blk.0.ple_value.weight", p_heads * p_dim, h, &mut rng, 0.15);
    w.add_vec("blk.0.ple_norm_key.weight", &rng.norm_vec(h));
    w.add_vec("blk.0.ple_norm_query.weight", &rng.norm_vec(h));
    w.add_vec("blk.0.ple_norm_conv.weight", &rng.norm_vec(h));
    w.add_vec("blk.0.ple_conv1d.weight", &rng.vec(ple_kern * hc * h, 0.15));
    add_moe(&mut w, 0, &mut rng);

    // Layer 1: QSA
    add_hc(&mut w, "blk.1.hc_attn", &mut rng);
    add_hc(&mut w, "blk.1.hc_ffn", &mut rng);
    add_qsa(&mut w, 1, &mut rng);
    add_moe(&mut w, 1, &mut rng);

    // Layer 2: Embedded MTP head
    w.add_vec("blk.2.nextn.enorm.weight", &rng.norm_vec(h));
    w.add_vec("blk.2.nextn.hnorm.weight", &rng.norm_vec(h));
    w.add_mat("blk.2.nextn.eh_proj.weight", 2 * h, h, &mut rng, 0.2);
    add_hc(&mut w, "blk.2.hc_attn", &mut rng);
    add_qsa(&mut w, 2, &mut rng);
    add_hc(&mut w, "blk.2.hc_ffn", &mut rng);
    add_moe(&mut w, 2, &mut rng);

    w.open(tag)
}

#[test]
fn synthetic_qwen4_hybrid_deltanet_qsa_hc_ple_moe_mtp_parity() {
    let (_guard, gguf) = build_synthetic_qwen4_hybrid_gguf("qwen4");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Qwen4);

    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    // Prefill 3 tokens + verify MTP head
    let prompt = [1u32, 2, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&prompt, None);
    assert_logits_close("qwen4 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    let next_tok = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(next_tok, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&prompt, Some(next_tok));
    assert_logits_close("qwen4 mtp", &gpu_mtp, &cpu_mtp.unwrap(), 5e-2);

    // Wave 3 zero-alloc GPU MTP token parity & verify_last_k parity
    {
        let mut kv_v = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut seq_v = kv_v.new_sequence(&dev);
        let mut scratch_v = ExecutionScratch::new(&dev, &cfg, 8);
        let ids_v = gpu
            .forward_verify_last_k(&prompt, &mut kv_v, &mut seq_v, 0, &mut scratch_v)
            .unwrap();
        assert_eq!(ids_v.len(), prompt.len());
        assert_eq!(
            ids_v[prompt.len() - 1],
            next_tok,
            "qwen4 verify_last_k final argmax mismatch"
        );
        gpu.copy_qwen4_hc_stream_to_mtp(&scratch_v, prompt.len() - 1);
        let draft0 = gpu
            .forward_mtp_token_gpu(next_tok, &mut kv_v, &mut seq_v, 0, &mut scratch_v)
            .unwrap();
        assert_eq!(
            draft0,
            argmax(&gpu_mtp) as u32,
            "qwen4 zero-alloc mtp token mismatch"
        );
    }

    // Next-token decode parity on a fresh sequence: prefill [1, 2, 3] then step [4]
    let mut seq2 = kv.new_sequence(&dev);
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq2, 0, &mut scratch)
        .unwrap();
    gpu.forward_logits_gpu(&[4u32], &mut kv, &mut seq2, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_dec, _) = cpu.forward_with_mtp(&[1, 2, 3, 4], None);
    assert_logits_close("qwen4 decode", &gpu_dec, &cpu_dec, 5e-2);

    // SSD-offloaded PLE + async prefetch parity
    let gpu_ssd = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: dubu_core::SsdOffloadConfig {
                mode: dubu_core::SsdOffloadMode::ForceSsd,
                dram_cache_bytes: 128,
                io_threads: 2,
                ..dubu_core::SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();
    assert!(gpu_ssd.weights.ssd_offload_bytes() > 0);
    let mut seq3 = kv.new_sequence(&dev);
    gpu_ssd
        .forward_logits_gpu(&prompt, &mut kv, &mut seq3, 0, &mut scratch)
        .unwrap();
    gpu_ssd
        .forward_logits_gpu(&[4u32], &mut kv, &mut seq3, prompt.len(), &mut scratch)
        .unwrap();
    let ssd_dec = gpu_ssd.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    assert_logits_close("qwen4 ssd decode", &ssd_dec, &cpu_dec, 5e-2);
    assert!(gpu_ssd.weights.ssd_offload_stats().unwrap().ssd_reads > 0);
}

#[test]
fn synthetic_qwen4_real_layout_q8_0_moe_parity() {
    let n_trunk = 2usize;
    let total_blocks = 3usize; // 2 trunk + 1 MTP (`blk.2.nextn.*`)
    let h = 128usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let d_conv = 4usize;
    let nkh = 2usize;
    let nvh = 4usize;
    let dk = 128usize;
    let dv = 128usize;
    let conv_ch = nkh * dk * 2 + nvh * dv;
    let val_dim = nvh * dv;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let e_inter = 64usize;
    let s_inter = 64usize;
    let vocab = 64usize;
    let ple_vocab = 24usize;
    let ple_dim = 32usize;
    let ple_ngram = 3usize;
    let ple_hpn = 2usize;
    let p_heads = (ple_ngram - 1) * ple_hpn;
    let ple_kern = 4usize;

    let mut rng = Rng::new(0x9E4A_B10Cu64);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", total_blocks as u32);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_exp as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.hyper_connection.count", hc as u32);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    w.add_u32_array("qwen4exp.attention.recurrent_layers", &[1, 0, 0]);
    w.add_u32_array(
        "qwen4exp.attention.compress_ratios",
        &[0, kpool as u32, kpool as u32],
    );
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.top_k", 8);
    w.add_u32_array("qwen4exp.ple.layers", &[1]);
    w.add_u32("qwen4exp.ple.ngram_size", ple_ngram as u32);
    w.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpn as u32);
    w.add_u64_array("qwen4exp.ple.layer_multipliers", &[13, 97, 193]);
    w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[6, 6, 6, 6]);
    w.add_u64_array("qwen4exp.ple.head_offsets", &[0, 6, 12, 18]);
    w.add_u32("qwen4exp.ple.eos_token_id", 2);
    w.add_u32("qwen4exp.ple.image_token_id", 5);
    w.add_u32("qwen4exp.ple.conv_kernel", ple_kern as u32);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.2);
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.2);
    w.add_vec("output_hc_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8("output_hc_down.weight", hc * h, hc_lr, &mut rng, 0.15);
    w.add_mat_q8("output_hc_up.weight", hc_lr, hc * h, &mut rng, 0.15);
    w.add_mat_q8(
        "per_layer_token_embd.weight",
        ple_dim,
        ple_vocab,
        &mut rng,
        0.2,
    );
    w.add_vec("per_layer_token_embd.scale", &[0.75]);

    let add_real_hc = |wb: &mut GgufBuilder, prefix: &str, r: &mut Rng| {
        wb.add_vec(&format!("{prefix}_norm.weight"), &r.norm_vec(hc * h));
        wb.add_mat_q8(
            &format!("{prefix}_down_inject.weight"),
            hc * h,
            hc_lr + hc,
            r,
            0.15,
        );
        wb.add_mat_q8(&format!("{prefix}_up.weight"), hc_lr, hc * h, r, 0.15);
    };

    let add_real_moe = |wb: &mut GgufBuilder, l: usize, r: &mut Rng| {
        wb.add_mat(&format!("blk.{l}.ffn_gate_inp.weight"), h, n_exp, r, 0.25);
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_exp,
            r,
            0.2,
        );
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            r,
            0.2,
        );
        wb.add_mat_q8(&format!("blk.{l}.ffn_up_shexp.weight"), h, s_inter, r, 0.2);
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            r,
            0.2,
        );
        wb.add_vec(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            &r.vec(h, 0.15),
        );
    };

    // Layer 0: Gated DeltaNet with merged attn_qkv_gate & ssm_beta_alpha, nkh != nvh, dk=128
    add_real_hc(&mut w, "blk.0.hc_attn", &mut rng);
    w.add_mat_q8(
        "blk.0.attn_qkv_gate.weight",
        h,
        conv_ch + val_dim,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.0.ssm_beta_alpha.weight", h, 2 * nvh, &mut rng, 0.15);
    w.add_vec("blk.0.ssm_dt.bias", &rng.vec(nvh, 0.1));
    let mut sa = rng.vec(nvh, 0.05);
    for x in &mut sa {
        *x = -x.abs() - 0.02;
    }
    w.add_vec("blk.0.ssm_a", &sa);
    w.add_vec("blk.0.ssm_conv1d.weight", &rng.vec(conv_ch * d_conv, 0.15));
    w.add_vec("blk.0.ssm_norm.weight", &rng.norm_vec(dv));
    w.add_mat_q8("blk.0.ssm_out.weight", val_dim, h, &mut rng, 0.15);
    add_real_hc(&mut w, "blk.0.hc_ffn", &mut rng);
    add_real_moe(&mut w, 0, &mut rng);

    // Layer 1: QSA + PLE
    add_real_hc(&mut w, "blk.1.hc_attn", &mut rng);
    w.add_mat_q8("blk.1.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.1.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.1.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.1.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.1.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.1.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.1.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    w.add_mat_q8(
        "blk.1.ple_key.weight",
        p_heads * ple_dim,
        hc * h,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.1.ple_value.weight",
        p_heads * ple_dim,
        h,
        &mut rng,
        0.15,
    );
    w.add_vec("blk.1.ple_norm_key.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_query.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_conv.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_conv1d.weight", &rng.vec(ple_kern * hc * h, 0.1));
    add_real_hc(&mut w, "blk.1.hc_ffn", &mut rng);
    add_real_moe(&mut w, 1, &mut rng);

    // Layer 2: NextN MTP inside block_count
    w.add_mat_q8("blk.2.nextn.eh_proj.weight", 2 * h, h, &mut rng, 0.15);
    w.add_vec("blk.2.nextn.enorm.weight", &rng.norm_vec(h));
    w.add_vec("blk.2.nextn.hnorm.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.2.nextn.hc_head_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8(
        "blk.2.nextn.hc_head_down.weight",
        hc * h,
        hc_lr,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.2.nextn.hc_head_up.weight",
        hc_lr,
        hc * h,
        &mut rng,
        0.15,
    );
    add_real_hc(&mut w, "blk.2.nextn.hc_attn", &mut rng);
    w.add_mat_q8("blk.2.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.2.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.2.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.2.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.2.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.2.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.2.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    add_real_hc(&mut w, "blk.2.nextn.hc_ffn", &mut rng);
    add_real_moe(&mut w, 2, &mut rng);

    let (_guard, gguf) = w.open("qwen4_real");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Qwen4);
    assert_eq!(cfg.n_layers, n_trunk);
    assert!(cfg.frontier.qwen4.has_mtp);

    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 24);

    // 1. Short dense prefill (total_len = 6 <= top_k = 8) + decode + MTP
    let mut seq = kv.new_sequence(&dev);
    let short_prompt = [1u32, 4, 7, 2, 11, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&short_prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&short_prompt, None);
    assert_logits_close("qwen4_real short prefill", &gpu_prefill, &cpu_prefill, 1e-1);

    let nt = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(nt, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&short_prompt, Some(nt));
    assert_logits_close("qwen4_real mtp", &gpu_mtp, &cpu_mtp.unwrap(), 1e-1);

    // 2. Bucket-sorted prefill (batch = 20 > top_k = 8 AND > 16) + subsequent decode step
    let mut seq2 = kv.new_sequence(&dev);
    let long_prompt: Vec<u32> = (0..20).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
    gpu.forward_logits_gpu(&long_prompt, &mut kv, &mut seq2, 0, &mut scratch)
        .unwrap();
    let gpu_long = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_long, _) = cpu.forward_with_mtp(&long_prompt, None);
    assert_logits_close("qwen4_real grouped batch=20", &gpu_long, &cpu_long, 1.5e-1);

    gpu.forward_logits_gpu(&[9u32], &mut kv, &mut seq2, long_prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let mut full = long_prompt;
    full.push(9u32);
    let (cpu_dec, _) = cpu.forward_with_mtp(&full, None);
    assert_logits_close(
        "qwen4_real decode after batch=20",
        &gpu_dec,
        &cpu_dec,
        1.5e-1,
    );
}

#[test]
fn synthetic_gemma4_swa_shared_kv_ple_moe_softcap_parity() {
    assert_eq!(
        ModelArch::from_gguf_arch("gemma4", false).unwrap(),
        ModelArch::Gemma4
    );
    assert_eq!(
        ModelArch::from_gguf_arch("gemini4", false).unwrap(),
        ModelArch::Gemma4
    );

    let mut rng = Rng::new(4002);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 4usize;
    let nh = 2usize;
    let nkv_swa = 2usize;
    let nkv_glob = 1usize;
    let hd_swa = 16usize;
    let hd_glob = 32usize;
    let rot_glob = 16usize;
    let ple_dim = 8usize;
    let dense_inter = 12usize;
    let e_inter = 8usize;
    let n_experts = 4usize;

    let mut w = GgufBuilder::new();
    // Explicitly test the "gemini4" alias with "gemini4.*" metadata keys.
    w.add_str("general.architecture", "gemini4");
    w.add_u32("gemini4.block_count", n_layers as u32);
    w.add_u32("gemini4.embedding_length", h as u32);
    w.add_u32("gemini4.feed_forward_length", dense_inter as u32);
    w.add_u32("gemini4.expert_feed_forward_length", e_inter as u32);
    w.add_u32("gemini4.expert_count", n_experts as u32);
    w.add_u32("gemini4.expert_used_count", 2);
    w.add_u32("gemini4.attention.head_count", nh as u32);
    w.add_u32("gemini4.attention.head_count_kv", nkv_swa as u32);
    w.add_u32("gemini4.attention.head_count_kv_global", nkv_glob as u32);
    w.add_u32("gemini4.attention.key_length", hd_glob as u32);
    w.add_u32("gemini4.attention.key_length_swa", hd_swa as u32);
    w.add_u32("gemini4.rope.dimension_count", rot_glob as u32);
    w.add_f32("gemini4.rope.freq_base", 1_000_000.0);
    w.add_f32("gemini4.rope.freq_base_swa", 10_000.0);
    w.add_f32("gemini4.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("gemini4.attention.scale", 1.0);
    w.add_f32("gemini4.final_logit_softcapping", 30.0);
    w.add_bool_array(
        "gemini4.attention.sliding_window_pattern",
        &[true, false, true, false],
    );
    w.add_u32("gemini4.attention.sliding_window", 4);
    w.add_u32("gemini4.attention.shared_kv_layers", 1);
    w.add_u32("gemini4.embedding_length_per_layer", ple_dim as u32);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("rope_freqs.weight", &vec![1.0f32; rot_glob / 2]);
    w.add_mat(
        "per_layer_tok_embd.weight",
        n_layers * ple_dim,
        vocab,
        &mut rng,
        0.2,
    );
    w.add_mat(
        "per_layer_model_proj.weight",
        h,
        n_layers * ple_dim,
        &mut rng,
        0.2,
    );
    w.add_vec("per_layer_proj_norm.weight", &rng.norm_vec(ple_dim));

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        let hd = if is_swa { hd_swa } else { hd_glob };
        let nkv = if is_swa { nkv_swa } else { nkv_glob };
        let has_kv_write = l < n_layers - 1;

        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
        if has_kv_write {
            w.add_mat(
                &format!("blk.{l}.attn_k.weight"),
                h,
                nkv * hd,
                &mut rng,
                0.2,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
                &mut rng,
                0.2,
            );
            w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        }
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_post_norm.weight"), &rng.norm_vec(h));

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            dense_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up.weight"),
            h,
            dense_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down.weight"),
            dense_inter,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_post_norm.weight"), &rng.norm_vec(h));

        // Parallel Dense + MoE branch with dedicated pre/post/router norms
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_pre_norm_2.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.ffn_post_norm_1.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.ffn_post_norm_2.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.ffn_gate_inp_s.weight"), &rng.norm_vec(h));

        w.add_mat(
            &format!("blk.{l}.per_layer_inp_gate.weight"),
            h,
            ple_dim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.per_layer_proj.weight"),
            ple_dim,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.per_layer_post_norm.weight"),
            &rng.norm_vec(h),
        );
        w.add_vec(&format!("blk.{l}.out_scale.weight"), &[0.9]);
    }

    let (_guard, gguf) = w.open("gemma4");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Gemma4);

    let cpu = CpuGemma4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [2u32, 5, 1];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("gemma4/gemini4 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[7u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[2, 5, 1, 7]);
    assert_logits_close("gemma4/gemini4 decode", &gpu_dec, &cpu_dec, 5e-2);
    kv.free_sequence(&mut seq);

    // Wave 3: batched multi-slot Gemma4 decode (`B = 3` varying lengths) & verify_last_k parity
    {
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let p0 = [2u32, 5];
        let p1 = [1u32, 7, 3];
        let p2 = [6u32, 2, 4, 8];
        gpu.forward_logits_gpu(&p0, &mut kv, &mut s0, 0, &mut scratch)
            .unwrap();
        gpu.forward_logits_gpu(&p1, &mut kv, &mut s1, 0, &mut scratch)
            .unwrap();
        gpu.forward_logits_gpu(&p2, &mut kv, &mut s2, 0, &mut scratch)
            .unwrap();
        let next_toks = [1u32, 4, 0];
        let mut slot_refs = [&mut s0, &mut s1, &mut s2];
        let got = gpu
            .forward_decode_batch_gpu(&next_toks, &mut kv, &mut slot_refs, &mut scratch)
            .unwrap();
        let exp0 = argmax(&cpu.forward(&[2, 5, 1])) as u32;
        let exp1 = argmax(&cpu.forward(&[1, 7, 3, 4])) as u32;
        let exp2 = argmax(&cpu.forward(&[6, 2, 4, 8, 0])) as u32;
        assert_eq!(
            got,
            vec![exp0, exp1, exp2],
            "gemma4 batched decode mismatch"
        );
        kv.free_sequence(&mut s0);
        kv.free_sequence(&mut s1);
        kv.free_sequence(&mut s2);

        let mut sv = kv.new_sequence(&dev);
        let vtoks = [2u32, 5, 1, 7];
        let vgot = gpu
            .forward_verify_last_k(&vtoks, &mut kv, &mut sv, 0, &mut scratch)
            .unwrap();
        assert_eq!(vgot[3], argmax(&cpu_dec) as u32);
        kv.free_sequence(&mut sv);
    }

    // SSD-offloaded PLE + overlapped model_proj parity
    let gpu_ssd = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: dubu_core::SsdOffloadConfig {
                mode: dubu_core::SsdOffloadMode::ForceSsd,
                dram_cache_bytes: 256,
                io_threads: 2,
                ..dubu_core::SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();
    assert!(gpu_ssd.weights.ssd_offload_bytes() > 0);
    let mut seq_ssd = kv.new_sequence(&dev);
    gpu_ssd
        .forward_logits_gpu(&prompt, &mut kv, &mut seq_ssd, 0, &mut scratch)
        .unwrap();
    let ssd_prefill = gpu_ssd.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    assert_logits_close("gemma4 ssd prefill", &ssd_prefill, &cpu_prefill, 5e-2);
    assert!(gpu_ssd.weights.ssd_offload_stats().unwrap().ssd_reads > 0);
}

fn build_synthetic_deepseek41_gguf(
    engram_layer: usize,
    engram_tensor_name: &str,
    tag: &str,
) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(4003);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let hc = 2usize;
    let nh = 2usize;
    let hd = 24usize; // 16 nope + 8 rope
    let rot_dim = 8usize;
    let q_rank = 12usize;
    let ng = 2usize;
    let o_rank = 6usize;
    let idim = 8usize;
    let n_ih = 2usize;
    let n_experts = 4usize;
    let e_inter = 8usize;
    let s_inter = 8usize;
    let p_heads = 2usize;
    let p_dim = 8usize;
    let p_vocab = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", n_layers as u32);
    w.add_u32("deepseek41.embedding_length", h as u32);
    w.add_u32("deepseek41.feed_forward_length", e_inter as u32);
    w.add_u32("deepseek41.expert_feed_forward_length", e_inter as u32);
    w.add_u32(
        "deepseek41.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    w.add_u32("deepseek41.expert_count", n_experts as u32);
    w.add_u32("deepseek41.expert_used_count", 2);
    w.add_u32("deepseek41.attention.head_count", nh as u32);
    w.add_u32("deepseek41.attention.head_count_kv", 1);
    w.add_u32("deepseek41.attention.key_length", hd as u32);
    w.add_u32("deepseek41.attention.kv_lora_rank", hd as u32);
    w.add_u32("deepseek41.attention.q_lora_rank", q_rank as u32);
    w.add_u32("deepseek41.attention.o_groups", ng as u32);
    w.add_u32("deepseek41.attention.o_group_rank", o_rank as u32);
    w.add_u32("deepseek41.attention.sliding_window", 4);
    w.add_u32("deepseek41.rope.dimension_count", rot_dim as u32);
    w.add_f32("deepseek41.rope.freq_base", 10_000.0);
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("deepseek41.dsv4.hc_mult", hc as u32);
    w.add_u32("deepseek41.dsv4.hc_sinkhorn_iters", 4);
    w.add_u32("deepseek41.attention.indexer.head_count", n_ih as u32);
    w.add_u32("deepseek41.attention.indexer.key_length", idim as u32);
    w.add_u32("deepseek41.attention.indexer.top_k", 2);
    w.add_u32_array("deepseek41.attention.indexer.kpool", &[2]);
    w.add_i32_array("deepseek41.attention.kv_source_layers", &[-1, 0]);
    w.add_i32_array("deepseek41.attention.indexer.source_layers", &[-1, 0]);
    w.add_u32_array("deepseek41.ple.layers", &[engram_layer as u32]);
    w.add_i32_array(
        "deepseek41.engram.token_map",
        &(0..vocab as i32).collect::<Vec<_>>(),
    );
    w.add_u32("deepseek41.ple.ngram_size", 2);
    w.add_u32("deepseek41.ple.n_heads", p_heads as u32);
    w.add_u32("deepseek41.ple.heads_per_ngram", p_heads as u32);
    w.add_u64_array("deepseek41.ple.layer_multipliers", &[131, 257]);
    w.add_u64_array("deepseek41.ple.head_vocab_sizes", &[8, 8]);
    w.add_u64_array("deepseek41.ple.head_offsets", &[0, 8]);
    w.add_u32("deepseek41.ple.eos_token_id", 0);
    w.add_u32("deepseek41.ple.conv_kernel", 2);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_mat(engram_tensor_name, p_dim, p_vocab, &mut rng, 0.2);

    let mhc_out = (2 + hc) * hc;
    for l in 0..n_layers {
        for pfx in [format!("blk.{l}.hc_attn"), format!("blk.{l}.hc_ffn")] {
            w.add_mat(&format!("{pfx}_fn.weight"), hc * h, mhc_out, &mut rng, 0.15);
            w.add_vec(&format!("{pfx}_base.weight"), &rng.vec(mhc_out, 0.15));
            w.add_vec(&format!("{pfx}_scale.weight"), &[0.2, 0.2, 0.2]);
        }
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.attn_sinks.weight"), &rng.vec(nh, 0.1));
        w.add_mat(
            &format!("blk.{l}.attn_q_a.weight"),
            h,
            q_rank,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_q_a_norm.weight"),
            &rng.norm_vec(q_rank),
        );
        w.add_mat(
            &format!("blk.{l}.attn_q_b.weight"),
            q_rank,
            nh * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(&format!("blk.{l}.attn_kv.weight"), h, hd, &mut rng, 0.2);
        w.add_vec(&format!("blk.{l}.attn_kv_norm.weight"), &rng.norm_vec(hd));
        w.add_3d(
            &format!("blk.{l}.attn_out_a.weight"),
            (nh / ng) * hd,
            o_rank,
            ng,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_out_b.weight"),
            ng * o_rank,
            h,
            &mut rng,
            0.2,
        );

        if l == 0 {
            w.add_mat("blk.0.attn_comp_wkv.weight", h, hd, &mut rng, 0.2);
            w.add_vec("blk.0.attn_comp_norm.weight", &rng.norm_vec(hd));
            w.add_mat("blk.0.attn_comp_wgate.weight", h, 4, &mut rng, 0.2);
            w.add_mat("blk.0.indexer_attn_k.weight", hd, idim, &mut rng, 0.2);
            w.add_vec("blk.0.indexer_k_norm.weight", &rng.norm_vec(idim));
        }
        if l == engram_layer {
            w.add_mat(
                &format!("blk.{l}.engram_kv.weight"),
                p_heads * p_dim,
                (hc + 1) * h,
                &mut rng,
                0.15,
            );
            w.add_vec(
                &format!("blk.{l}.engram_gate.weight"),
                &rng.norm_vec(hc * h),
            );
        }
        w.add_mat(
            &format!("blk.{l}.indexer_attn_q_b.weight"),
            q_rank,
            n_ih * idim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.indexer_proj.weight"),
            h,
            n_ih,
            &mut rng,
            0.2,
        );

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &rng.vec(n_experts, 0.1),
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            &mut rng,
            0.2,
        );
    }

    w.open(tag)
}

#[test]
fn synthetic_deepseek41_mhc_csa2_mla_engram_moe_parity() {
    let (_guard, gguf) =
        build_synthetic_deepseek41_gguf(0, "per_layer_tok_embd.weight", "deepseek41");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::DeepSeekV41);

    let cpu = CpuDeepSeekV41Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    // Prefill 4 tokens so CSA2 compression produces 2 compressed blocks, then decode step.
    let prompt = [1u32, 3, 5, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("deepseek41 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[6u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[1, 3, 5, 2, 6]);
    assert_logits_close("deepseek41 decode", &gpu_dec, &cpu_dec, 5e-2);
}

#[test]
fn synthetic_deepseek41_engram_ssd_offload_and_prefetch_parity() {
    use dubu_core::{SsdOffloadConfig, SsdOffloadMode};

    let (_guard, gguf) =
        build_synthetic_deepseek41_gguf(1, "per_layer_token_embd.weight", "deepseek41_ssd");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuDeepSeekV41Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();

    let resident = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: SsdOffloadConfig {
                mode: SsdOffloadMode::Resident,
                ..SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let offloaded = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: SsdOffloadConfig {
                mode: SsdOffloadMode::ForceSsd,
                dram_cache_bytes: 128, // 4 slots x 32 B -> forces evictions across 16 rows
                io_threads: 2,
                ..SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();

    assert!(offloaded.weights.total_gpu_bytes < resident.weights.total_gpu_bytes);
    assert!(offloaded.weights.ssd_offload_bytes() > 0);
    assert!(offloaded.weights.host_resident_bytes() < offloaded.weights.ssd_offload_bytes());

    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 3, 5, 2];
    offloaded
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = offloaded.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("deepseek41 ssd prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    offloaded
        .forward_logits_gpu(&[6u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = offloaded.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[1, 3, 5, 2, 6]);
    assert_logits_close("deepseek41 ssd decode", &gpu_dec, &cpu_dec, 5e-2);

    let st = offloaded.weights.ssd_offload_stats().unwrap();
    assert!(st.ssd_reads > 0);
    assert!(st.prefetch_calls >= 2);
}

#[test]
fn synthetic_inkling2_loop_attnres_relpos_shortconv_situ_moe_parity() {
    let mut rng = Rng::new(4004);
    let h = 16usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 3usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 3usize;
    let n_experts = 4usize;
    let e_inter = 8usize;
    let loop_rank = 6usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", n_layers as u32);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_count", n_experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_u32("inkling2_loop.attention.head_count", nh as u32);
    w.add_u32("inkling2_loop.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2_loop.attention.key_length", hd as u32);
    w.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2_loop.sliding_window_pattern", &[true, false, true]);
    w.add_u32("inkling2_loop.attention.sliding_window", 4);
    w.add_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2_loop.attention_residual.block_size", 2);
    w.add_u32("inkling2_loop.shortconv.l_cache", k_conv as u32);
    w.add_u32("inkling2_loop.loop.start", 1);
    w.add_u32("inkling2_loop.loop.end", 2);
    w.add_u32("inkling2_loop.loop.count", 2);
    w.add_u32("inkling2_loop.vocab_size", vocab_unpadded as u32);
    w.add_f32("inkling2_loop.final_logit_softcapping", 25.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.25);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.25);
    w.add_vec("tok_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.2),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );

        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
            if l > 0 {
                w.add_vec(&format!("blk.{l}.attn_res_query.weight"), &rng.vec(h, 0.2));
            }
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.2,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.2,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.2),
            );
        }

        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.2));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        // Exercise merged 3D `ffn_gate_up_exps.weight` path
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.2,
        );
    }

    // Loop controller weights for core layer `il = 1`
    w.add_vec("blk.1.loop_msg_query.weight", &rng.vec(4 * h, 0.2));
    for nm in ["q", "k", "v", "ffn"] {
        w.add_mat(
            &format!("blk.1.loop_{nm}_ctrl_down.weight"),
            2 * h,
            loop_rank,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.1.loop_{nm}_ctrl_gain.weight"),
            loop_rank,
            h,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.1.loop_{nm}_ctrl_forget.weight"),
            loop_rank,
            h,
            &mut rng,
            0.2,
        );
    }

    let (_guard, mut gguf) = w.open("inkling2_loop");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Inkling2Loop);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);

    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    CpuInkling2Model::from_gguf(&gguf, cfg).unwrap();

    // The Mini export uses the padded vocabulary size alongside its valid token count.
    let norm = gguf.tensors.remove("tok_norm.weight").unwrap();
    gguf.tensors.insert("token_embd_norm.weight".into(), norm);
    let kv = &mut gguf.metadata.kv;
    kv.remove("inkling2_loop.attention_residual.block_size");
    kv.insert(
        "inkling2_loop.attn_res.block_size".into(),
        dubu_gguf::GgufValue::U32(2),
    );
    kv.insert(
        "inkling2_loop.vocab_size".into(),
        dubu_gguf::GgufValue::U32(emb_rows as u32),
    );
    kv.insert(
        "inkling2_loop.vocab_size_unpadded".into(),
        dubu_gguf::GgufValue::U32(vocab_unpadded as u32),
    );
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);
    let cpu = CpuInkling2Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 4, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let logits = gpu.read_logits(&scratch).unwrap();
    assert!(
        logits[vocab_unpadded..emb_rows]
            .iter()
            .all(|&x| x == -1.0e30)
    );
    let gpu_prefill = logits[..vocab_unpadded].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("inkling2_loop prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_dec = cpu.forward(&[1, 4, 2, 5]);
    assert_logits_close("inkling2_loop decode", &gpu_dec, &cpu_dec, 5e-2);
}

#[test]
fn inkling2_single_node_q8_gguf_loads_packed_moe_and_matches_cpu() {
    let mut rng = Rng::new(4042);
    let h = 64usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 3usize;
    let n_experts = 4usize;
    let e_inter = 32usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", n_layers as u32);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_count", n_experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_u32("inkling2_loop.attention.head_count", nh as u32);
    w.add_u32("inkling2_loop.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2_loop.attention.key_length", hd as u32);
    w.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2_loop.sliding_window_pattern", &[true, false]);
    w.add_u32("inkling2_loop.attention.sliding_window", 4);
    w.add_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2_loop.attention_residual.block_size", 2);
    w.add_u32("inkling2_loop.shortconv.l_cache", k_conv as u32);
    w.add_u32("inkling2_loop.vocab_size", emb_rows as u32);
    w.add_u32("inkling2_loop.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2_loop.final_logit_softcapping", 25.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.2);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.2);
    w.add_vec("token_embd_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l == 0;
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.15,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.15),
            );
        }
        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.15));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d_q8(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d_q8(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.15,
        );
    }

    let (_guard, gguf) = w.open("inkling2_q8_single");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuInkling2Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();

    let crate::ModelWeightsVariant::Inkling2(ref iw) = gpu.weights.variant else {
        panic!("expected Inkling2 weights");
    };
    for (l, layer) in iw.layers.iter().enumerate() {
        assert!(
            matches!(
                layer.ffn,
                crate::arch::inkling2::Inkling2FfnWeights::PackedMoe {
                    gate: super::PackedMoeProj::Q8_0SoA { .. },
                    up: super::PackedMoeProj::Q8_0SoA { .. },
                    down: super::PackedMoeProj::Q8_0SoA { .. },
                    ..
                }
            ),
            "layer {l} expected Q8_0SoA PackedMoe fast path"
        );
    }

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 4, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close(
        "inkling2 q8 PackedMoe prefill",
        &gpu_prefill,
        &cpu_prefill,
        2e-2,
    );

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_dec = cpu.forward(&[1, 4, 2, 5]);
    assert_logits_close("inkling2 q8 PackedMoe decode", &gpu_dec, &cpu_dec, 2e-2);

    let n_layers = iw.layers.len();
    let k_used = cfg.n_experts_used;
    let tok_bytes = iw.tok_norm.as_ref().map_or(0, |b| b.byte_len()) as u64;
    let base_bytes = iw.gpu_bytes(k_used, 1, 0, n_layers);
    let one_exp_bytes = iw.gpu_bytes(1, 1, 0, n_layers);
    assert!(
        one_exp_bytes < base_bytes,
        "expected active gpu_bytes with 1 expert ({one_exp_bytes}) < {k_used} experts ({base_bytes})"
    );
    let two_pass_bytes = iw.gpu_bytes(k_used, 2, 0, n_layers);
    let ctrl_bytes: u64 = iw.loop_ctrls.iter().map(|c| c.gpu_bytes()).sum();
    assert_eq!(
        two_pass_bytes,
        base_bytes * 2 + ctrl_bytes - tok_bytes,
        "expected 2-pass gpu_bytes to count loop_ctrls once and core layers twice without duplicating tok_norm"
    );
}

#[test]
fn synthetic_minimax_m3_msa_partial_rope_swiglu_oai_moe_parity() {
    let mut rng = Rng::new(4005);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let rot_dim = 8usize;
    let idim = 8usize;
    let bsize = 2usize;
    let dense_inter = 12usize;
    let e_inter = 8usize;
    let s_inter = 8usize;
    let n_experts = 4usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", n_layers as u32);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.expert_count", n_experts as u32);
    w.add_u32("minimax-m3.expert_used_count", 2);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    w.add_u32("minimax-m3.attention.indexer.top_k", 1);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        if l == 1 {
            w.add_mat("blk.1.index_q_proj.weight", h, nkv * idim, &mut rng, 0.2);
            w.add_mat("blk.1.index_k_proj.weight", h, idim, &mut rng, 0.2);
            w.add_vec("blk.1.index_q_norm.weight", &rng.norm_vec(idim));
            w.add_vec("blk.1.index_k_norm.weight", &rng.norm_vec(idim));
        }

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        if l == 0 {
            w.add_mat("blk.0.ffn_gate.weight", h, dense_inter, &mut rng, 0.2);
            w.add_mat("blk.0.ffn_up.weight", h, dense_inter, &mut rng, 0.2);
            w.add_mat("blk.0.ffn_down.weight", dense_inter, h, &mut rng, 0.2);
        } else {
            w.add_mat("blk.1.ffn_gate_inp.weight", h, n_experts, &mut rng, 0.2);
            w.add_vec("blk.1.exp_probs_b.bias", &rng.vec(n_experts, 0.1));
            w.add_3d(
                "blk.1.ffn_gate_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.2,
            );
            w.add_3d(
                "blk.1.ffn_up_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.2,
            );
            w.add_3d(
                "blk.1.ffn_down_exps.weight",
                e_inter,
                h,
                n_experts,
                &mut rng,
                0.2,
            );
            w.add_mat("blk.1.ffn_gate_shexp.weight", h, s_inter, &mut rng, 0.2);
            w.add_mat("blk.1.ffn_up_shexp.weight", h, s_inter, &mut rng, 0.2);
            w.add_mat("blk.1.ffn_down_shexp.weight", s_inter, h, &mut rng, 0.2);
        }
    }

    let (_guard, gguf) = w.open("minimax_m3");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::MiniMaxM3);

    let cpu = CpuMiniMaxM3Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    // 4 tokens -> 2 MSA blocks of size 2; then 1 decode step.
    let prompt = [1u32, 3, 2, 4];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("minimax-m3 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[1, 3, 2, 4, 5]);
    assert_logits_close("minimax-m3 decode", &gpu_dec, &cpu_dec, 5e-2);
}

#[test]
fn synthetic_minimax_m3_q4h_indexer_dense_and_sparse_parity() {
    let mut rng = Rng::new(4006);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let idim = 64usize;
    let bsize = 4usize;
    let dense_inter = 64usize;
    let e_inter = 64usize;
    let s_inter = 64usize;
    let n_experts = 4usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", n_layers as u32);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.expert_count", n_experts as u32);
    w.add_u32("minimax-m3.expert_used_count", 2);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    w.add_u32("minimax-m3.attention.indexer.head_count", nkv as u32);
    w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    w.add_u32("minimax-m3.attention.indexer.top_k", 1);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        if l == 1 {
            w.add_mat("blk.1.indexer.q_proj.weight", h, nkv * idim, &mut rng, 0.15);
            w.add_mat("blk.1.indexer.k_proj.weight", h, idim, &mut rng, 0.15);
            w.add_vec("blk.1.indexer.q_norm.weight", &rng.norm_vec(idim));
            w.add_vec("blk.1.indexer.k_norm.weight", &rng.norm_vec(idim));
        }

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        if l == 0 {
            w.add_mat("blk.0.ffn_gate.weight", h, dense_inter, &mut rng, 0.15);
            w.add_mat("blk.0.ffn_up.weight", h, dense_inter, &mut rng, 0.15);
            w.add_mat("blk.0.ffn_down.weight", dense_inter, h, &mut rng, 0.15);
        } else {
            w.add_mat("blk.1.ffn_gate_inp.weight", h, n_experts, &mut rng, 0.2);
            w.add_vec("blk.1.exp_probs_b.bias", &rng.vec(n_experts, 0.05));
            w.add_3d(
                "blk.1.ffn_gate_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.15,
            );
            w.add_3d(
                "blk.1.ffn_up_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.15,
            );
            w.add_3d(
                "blk.1.ffn_down_exps.weight",
                e_inter,
                h,
                n_experts,
                &mut rng,
                0.15,
            );
            w.add_mat("blk.1.ffn_gate_shexp.weight", h, s_inter, &mut rng, 0.15);
            w.add_mat("blk.1.ffn_up_shexp.weight", h, s_inter, &mut rng, 0.15);
            w.add_mat("blk.1.ffn_down_shexp.weight", s_inter, h, &mut rng, 0.15);
        }
    }

    let (_guard, gguf) = w.open("minimax_m3_q4h");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuMiniMaxM3Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();

    for kv_dt in [KvDType::F16, KvDType::Q4H] {
        let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, kv_dt).unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut seq = kv.new_sequence(&dev);
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

        // Dense shortcut: total_tokens = 3 <= top_k * bsize = 4
        let p0 = [1u32, 3, 2];
        gpu.forward_logits_gpu(&p0, &mut kv, &mut seq, 0, &mut scratch)
            .unwrap();
        let gpu_dense = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_dense = cpu.forward(&p0);

        // Sparse MSA path: total_tokens = 6 > top_k * bsize = 4, then decode step 7
        gpu.forward_logits_gpu(&[4u32, 5, 6], &mut kv, &mut seq, 3, &mut scratch)
            .unwrap();
        let gpu_sparse = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_sparse = cpu.forward(&[1, 3, 2, 4, 5, 6]);

        gpu.forward_logits_gpu(&[7u32], &mut kv, &mut seq, 6, &mut scratch)
            .unwrap();
        let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_dec = cpu.forward(&[1, 3, 2, 4, 5, 6, 7]);

        if kv_dt == KvDType::F16 {
            assert_logits_close("minimax-m3 F16 dense", &gpu_dense, &cpu_dense, 5e-2);
            assert_logits_close("minimax-m3 F16 sparse", &gpu_sparse, &cpu_sparse, 5e-2);
            assert_logits_close("minimax-m3 F16 decode", &gpu_dec, &cpu_dec, 5e-2);
        } else {
            for (tag, g, c) in [
                ("Q4H dense", &gpu_dense, &cpu_dense),
                ("Q4H sparse", &gpu_sparse, &cpu_sparse),
                ("Q4H decode", &gpu_dec, &cpu_dec),
            ] {
                let dot: f32 = g.iter().zip(c.iter()).map(|(a, b)| a * b).sum();
                let ng: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
                let nc: f32 = c.iter().map(|v| v * v).sum::<f32>().sqrt();
                let cos = dot / (ng * nc).max(1e-6);
                let max_d = g
                    .iter()
                    .zip(c.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("{tag}: cos={cos:.5}, max_abs_diff={max_d:.5}");
                assert!(cos > 0.985, "{tag} cosine similarity too low: {cos}");
                assert!(max_d < 0.85, "{tag} max_abs_diff too high: {max_d}");
            }
        }
    }

    // Regression test: Q4H MSA prefix-cache reuse + multi-token batch prefill tail
    // (ensures `seq.gpu_table` prefix slots are synced before `msa_score_blocks_q4h_kernel`).
    {
        let kv_cfg = cfg
            .kv_cache_config(&dev.profile, 128, KvDType::Q4H)
            .unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 32);
        let cold: Vec<u32> = (0..20)
            .map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32)
            .collect();
        let mut seq_cold = kv.new_sequence(&dev);
        kv.prepare_for_tokens(&dev, &mut seq_cold, &cold).unwrap();
        gpu.forward_logits_gpu(&cold, &mut kv, &mut seq_cold, 0, &mut scratch)
            .unwrap();
        kv.commit_prefix_blocks(&mut seq_cold, &cold);
        kv.free_sequence(&mut seq_cold);

        let mut warm = cold[..16].to_vec();
        warm.extend_from_slice(&[5u32, 6, 7, 1]);
        let mut seq_warm = kv.new_sequence(&dev);
        let reused = kv.prepare_for_tokens(&dev, &mut seq_warm, &warm).unwrap();
        assert_eq!(reused, 16);
        gpu.forward_logits_gpu(
            &warm[reused..],
            &mut kv,
            &mut seq_warm,
            reused,
            &mut scratch,
        )
        .unwrap();
        let gpu_warm = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        kv.free_sequence(&mut seq_warm);

        // Compare against uncached GPU full-prompt run (identical Q4H quantization path).
        let mut seq_nocache = kv.new_sequence(&dev);
        kv.ensure_capacity(&dev, &mut seq_nocache, warm.len())
            .unwrap();
        gpu.forward_logits_gpu(&warm, &mut kv, &mut seq_nocache, 0, &mut scratch)
            .unwrap();
        let gpu_nocache = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        assert_logits_close(
            "Q4H prefix reuse vs uncached",
            &gpu_warm,
            &gpu_nocache,
            1e-3,
        );
        kv.free_sequence(&mut seq_nocache);
    }
}

#[test]
fn synthetic_minimax_m3_uma_shard_tp2_inproc_parity() {
    use dubu_core::{DType, DubuShardWriter, quantize_u3_sliced_with_imatrix, quantize_uprog24};
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use half::bf16;
    use std::sync::Arc;

    let mut rng = Rng::new(4007);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let idim = 64usize;
    let bsize = 4usize;
    let dense_inter = 128usize;
    let e_inter = 128usize;
    let s_inter = 128usize;
    let n_experts = 4usize;

    // Build ModelConfig via GgufBuilder metadata so config mirrors real MiniMax M3.1-Flash fields.
    let mut cfg_w = GgufBuilder::new();
    cfg_w.add_str("general.architecture", "minimax-m3");
    cfg_w.add_u32("minimax-m3.block_count", n_layers as u32);
    cfg_w.add_u32("minimax-m3.embedding_length", h as u32);
    cfg_w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    cfg_w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    cfg_w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    cfg_w.add_u32("minimax-m3.leading_dense_block_count", 1);
    cfg_w.add_u32("minimax-m3.expert_count", n_experts as u32);
    cfg_w.add_u32("minimax-m3.expert_used_count", 2);
    cfg_w.add_u32("minimax-m3.attention.head_count", nh as u32);
    cfg_w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.key_length", hd as u32);
    cfg_w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    cfg_w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    cfg_w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    cfg_w.add_u32("minimax-m3.attention.indexer.head_count", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    cfg_w.add_u32("minimax-m3.attention.indexer.top_k", 1);
    cfg_w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_mat("output.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_vec("output_norm.weight", &vec![1.0f32; h]);
    let (_cfg_guard, cfg_gguf) = cfg_w.open("minimax_m3_shard_cfg");
    let cfg = ModelConfig::from_gguf(&cfg_gguf).unwrap();
    let meta_json = serde_json::json!({ "config": cfg });

    let slice_cols = |w: &[f32], rows: usize, total_cols: usize, c0: usize, c_len: usize| {
        let mut out = Vec::with_capacity(rows * c_len);
        for r in 0..rows {
            out.extend_from_slice(&w[r * total_cols + c0..r * total_cols + c0 + c_len]);
        }
        out
    };
    let add_encoded = |writer: &mut DubuShardWriter,
                       name: &str,
                       rows: usize,
                       cols: usize,
                       w: &[f32],
                       dt: DType,
                       axis: Option<u8>| {
        match dt {
            DType::U_PROG24 => {
                let rep = quantize_uprog24(w, rows, cols).unwrap();
                writer
                    .add_tensor(
                        name,
                        dt,
                        vec![rows, cols],
                        rep.padded_rows,
                        axis,
                        &[
                            ("plane_hi", bytemuck::cast_slice(&rep.plane_hi)),
                            ("plane_lo", bytemuck::cast_slice(&rep.plane_lo)),
                            ("scales", bytemuck::cast_slice(&rep.scales)),
                        ],
                    )
                    .unwrap();
            }
            DType::BF16 => {
                let mut bytes = Vec::with_capacity(w.len() * 2);
                for &v in w {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                writer
                    .add_tensor(name, dt, vec![rows, cols], rows, axis, &[("data", &bytes)])
                    .unwrap();
            }
            DType::F32 => {
                writer
                    .add_tensor(
                        name,
                        dt,
                        vec![rows, cols],
                        rows,
                        axis,
                        &[("data", bytemuck::cast_slice(w))],
                    )
                    .unwrap();
            }
            other => panic!("unexpected test dtype {other:?}"),
        }
    };

    let write_2d = |writers: &mut [DubuShardWriter],
                    name: &str,
                    rows: usize,
                    cols: usize,
                    w: &[f32],
                    dt: DType,
                    axis: Option<u8>| {
        let tp = writers.len();
        for (rank, wr) in writers.iter_mut().enumerate() {
            match axis {
                None => add_encoded(wr, name, rows, cols, w, dt, None),
                Some(0) => {
                    let sr = rows / tp;
                    let r0 = rank * sr;
                    add_encoded(
                        wr,
                        name,
                        sr,
                        cols,
                        &w[r0 * cols..(r0 + sr) * cols],
                        dt,
                        Some(0),
                    );
                }
                Some(1) => {
                    let sc = cols / tp;
                    let c0 = rank * sc;
                    let sub = slice_cols(w, rows, cols, c0, sc);
                    add_encoded(wr, name, rows, sc, &sub, dt, Some(1));
                }
                _ => unreachable!(),
            }
        }
    };
    let write_1d = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
        for wr in writers.iter_mut() {
            wr.add_tensor(
                name,
                DType::F32,
                vec![v.len()],
                v.len(),
                None,
                &[("data", bytemuck::cast_slice(v))],
            )
            .unwrap();
        }
    };

    let token_embd = rng.vec(vocab * h, 0.25);
    let output_w = rng.vec(vocab * h, 0.25);
    let output_norm = rng.norm_vec(h);

    let pid = std::process::id();
    let p_tp1 = std::env::temp_dir().join(format!("uma_m3_tp1_{pid}.dubu-shard"));
    let p_r0 = std::env::temp_dir().join(format!("uma_m3_r0_{pid}.dubu-shard"));
    let p_r1 = std::env::temp_dir().join(format!("uma_m3_r1_{pid}.dubu-shard"));

    let mut tp1_w = vec![
        DubuShardWriter::create(
            &p_tp1,
            "minimax-m3",
            0,
            1,
            "tp",
            "m31-maxctx",
            meta_json.clone(),
        )
        .unwrap(),
    ];
    let mut tp2_w = vec![
        DubuShardWriter::create(
            &p_r0,
            "minimax-m3",
            0,
            2,
            "tp",
            "m31-maxctx",
            meta_json.clone(),
        )
        .unwrap(),
        DubuShardWriter::create(
            &p_r1,
            "minimax-m3",
            1,
            2,
            "tp",
            "m31-maxctx",
            meta_json.clone(),
        )
        .unwrap(),
    ];

    for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
        write_2d(
            writers,
            "token_embd.weight",
            vocab,
            h,
            &token_embd,
            DType::BF16,
            Some(0),
        );
        write_2d(
            writers,
            "output.weight",
            vocab,
            h,
            &output_w,
            DType::U_PROG24,
            Some(0),
        );
        write_1d(writers, "output_norm.weight", &output_norm);
    }

    for l in 0..n_layers {
        let an = rng.norm_vec(h);
        let fnm = rng.norm_vec(h);
        let qn = rng.norm_vec(hd);
        let kn = rng.norm_vec(hd);
        let wq = rng.vec(nh * hd * h, 0.12);
        let wk = rng.vec(nkv * hd * h, 0.12);
        let wv = rng.vec(nkv * hd * h, 0.12);
        let wo = rng.vec(h * nh * hd, 0.12);
        for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
            write_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an);
            write_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm);
            write_1d(writers, &format!("blk.{l}.attn_q_norm.weight"), &qn);
            write_1d(writers, &format!("blk.{l}.attn_k_norm.weight"), &kn);
            write_2d(
                writers,
                &format!("blk.{l}.attn_q.weight"),
                nh * hd,
                h,
                &wq,
                DType::U_PROG24,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_k.weight"),
                nkv * hd,
                h,
                &wk,
                DType::U_PROG24,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_v.weight"),
                nkv * hd,
                h,
                &wv,
                DType::U_PROG24,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_output.weight"),
                h,
                nh * hd,
                &wo,
                DType::U_PROG24,
                Some(1),
            );
        }
        if l == 1 {
            let iqp = rng.vec(nkv * idim * h, 0.15);
            let ikp = rng.vec(idim * h, 0.15);
            let iqn = rng.norm_vec(idim);
            let ikn = rng.norm_vec(idim);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.indexer.q_proj.weight",
                    nkv * idim,
                    h,
                    &iqp,
                    DType::BF16,
                    None,
                );
                write_2d(
                    writers,
                    "blk.1.indexer.k_proj.weight",
                    idim,
                    h,
                    &ikp,
                    DType::BF16,
                    None,
                );
                write_1d(writers, "blk.1.indexer.q_norm.weight", &iqn);
                write_1d(writers, "blk.1.indexer.k_norm.weight", &ikn);
            }
        }
        if l == 0 {
            let fg = rng.vec(dense_inter * h, 0.12);
            let fu = rng.vec(dense_inter * h, 0.12);
            let fd = rng.vec(h * dense_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.0.ffn_gate.weight",
                    dense_inter,
                    h,
                    &fg,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_up.weight",
                    dense_inter,
                    h,
                    &fu,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_down.weight",
                    h,
                    dense_inter,
                    &fd,
                    DType::U_PROG24,
                    Some(1),
                );
            }
        } else {
            let router = rng.vec(n_experts * h, 0.2);
            let bias = rng.vec(n_experts, 0.05);
            let sg = rng.vec(s_inter * h, 0.12);
            let su = rng.vec(s_inter * h, 0.12);
            let sd = rng.vec(h * s_inter, 0.12);
            let ge = rng.vec(n_experts * e_inter * h, 0.12);
            let ue = rng.vec(n_experts * e_inter * h, 0.12);
            let de = rng.vec(n_experts * h * e_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.ffn_gate_inp.weight",
                    n_experts,
                    h,
                    &router,
                    DType::F32,
                    None,
                );
                write_1d(writers, "blk.1.exp_probs_b.bias", &bias);
                write_2d(
                    writers,
                    "blk.1.ffn_gate_shexp.weight",
                    s_inter,
                    h,
                    &sg,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_up_shexp.weight",
                    s_inter,
                    h,
                    &su,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_down_shexp.weight",
                    h,
                    s_inter,
                    &sd,
                    DType::U_PROG24,
                    Some(1),
                );

                let tp = writers.len();
                for (tname, erows, ecols, data, axis) in [
                    ("blk.1.ffn_gate_exps.weight", e_inter, h, &ge, 0u8),
                    ("blk.1.ffn_up_exps.weight", e_inter, h, &ue, 0u8),
                    ("blk.1.ffn_down_exps.weight", h, e_inter, &de, 1u8),
                ] {
                    for (rank, wr) in writers.iter_mut().enumerate() {
                        let mut all_b2 = Vec::new();
                        let mut all_b1 = Vec::new();
                        let mut all_sc = Vec::new();
                        let (sr, sc) = if axis == 0 {
                            (erows / tp, ecols)
                        } else {
                            (erows, ecols / tp)
                        };
                        let mut padded = 0;
                        for e in 0..n_experts {
                            let eslice = &data[e * erows * ecols..(e + 1) * erows * ecols];
                            let sub = if axis == 0 {
                                let r0 = rank * sr;
                                eslice[r0 * sc..(r0 + sr) * sc].to_vec()
                            } else {
                                let c0 = rank * sc;
                                slice_cols(eslice, sr, ecols, c0, sc)
                            };
                            let rep = quantize_u3_sliced_with_imatrix(&sub, sr, sc, None).unwrap();
                            padded = rep.padded_rows;
                            all_b2.extend_from_slice(&rep.plane_b2);
                            all_b1.extend_from_slice(&rep.plane_b1);
                            all_sc.extend_from_slice(&rep.scales);
                        }
                        wr.add_tensor(
                            tname,
                            DType::U3_SLICED,
                            vec![n_experts, sr, sc],
                            padded,
                            Some(axis),
                            &[
                                ("plane_b2", bytemuck::cast_slice(&all_b2)),
                                ("plane_b1", bytemuck::cast_slice(&all_b1)),
                                ("scales", bytemuck::cast_slice(&all_sc)),
                            ],
                        )
                        .unwrap();
                    }
                }
            }
        }
    }

    for wr in tp1_w.into_iter().chain(tp2_w) {
        wr.finish().unwrap();
    }

    let dev = gpu_device();
    let s1 = dubu_core::DubuShardFile::open(&p_tp1).unwrap();
    let m1 = TransformerModel::from_uma_shard_dist(dev.clone(), &s1, &LoadOptions::default(), None)
        .unwrap();
    let kv_cfg1 = m1
        .config
        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q4H, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, kv_cfg1).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &m1.config, 8);
    m1.forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv1, &mut seq1, 0, &mut scr1)
        .unwrap();
    m1.forward_logits_gpu(&[6], &mut kv1, &mut seq1, 5, &mut scr1)
        .unwrap();
    let tp1_logits = m1.read_logits(&scr1).unwrap()[..vocab].to_vec();
    let tp1_top = m1.argmax_next_token(&scr1).unwrap();

    for wire in [WireDType::F32, WireDType::Bf16] {
        let comms = create_inproc_world(2, wire);
        let paths = [&p_r0, &p_r1];
        let results: Vec<(Vec<f32>, u32)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn CommBackend> = comms[r].clone();
                    let shard_path = paths[r];
                    let dev_r = dev.clone();
                    s.spawn(move || {
                        let sh = dubu_core::DubuShardFile::open(shard_path).unwrap();
                        let model = TransformerModel::from_uma_shard_dist(
                            dev_r.clone(),
                            &sh,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let kv_cfg = model
                            .config
                            .kv_cache_config_dist(
                                &dev_r.profile,
                                32,
                                KvDType::Q4H,
                                model.dist.as_ref(),
                            )
                            .unwrap();
                        let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                        let mut seq = kv.new_sequence(&dev_r);
                        let mut scr = ExecutionScratch::new(&dev_r, &model.config, 8);
                        model
                            .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let _ = model.argmax_next_token(&scr).unwrap();
                        model
                            .forward_logits_gpu(&[6], &mut kv, &mut seq, 5, &mut scr)
                            .unwrap();
                        let logits = model.read_logits(&scr).unwrap();
                        let top = model.argmax_next_token(&scr).unwrap();
                        (logits, top)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        // Rank 0 and Rank 1 must produce identical logits and identical greedy token ID.
        assert_logits_close("tp2 r0 vs r1", &results[0].0, &results[1].0, 1e-4);
        assert_eq!(results[0].1, results[1].1);

        // Compare TP=2 vs TP=1 (cosine similarity / top-1 sanity; slightly different quantization noise due to split cols).
        let dot: f32 = tp1_logits
            .iter()
            .zip(results[0].0.iter())
            .map(|(a, b)| a * b)
            .sum();
        let n1: f32 = tp1_logits.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n2: f32 = results[0].0.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos = dot / (n1 * n2).max(1e-6);
        assert!(
            cos > 0.90,
            "TP=2 {wire:?} vs TP=1 cosine similarity too low: {cos} (tp1_top={tp1_top}, tp2_top={})",
            results[0].1
        );
    }

    let _ = std::fs::remove_file(&p_tp1);
    let _ = std::fs::remove_file(&p_r0);
    let _ = std::fs::remove_file(&p_r1);
}

#[test]
fn synthetic_minimax_m3_uma_shard_heterogeneous_moe_parity() {
    use dubu_core::{DType, DubuShardWriter, quantize_u3_sliced_with_imatrix, quantize_uprog24};
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use half::bf16;
    use std::sync::Arc;

    let mut rng = Rng::new(4008);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let idim = 64usize;
    let bsize = 4usize;
    let dense_inter = 128usize;
    let e_inter = 128usize;
    let s_inter = 128usize;
    let n_experts = 4usize;

    let mut cfg_w = GgufBuilder::new();
    cfg_w.add_str("general.architecture", "minimax-m3");
    cfg_w.add_u32("minimax-m3.block_count", n_layers as u32);
    cfg_w.add_u32("minimax-m3.embedding_length", h as u32);
    cfg_w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    cfg_w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    cfg_w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    cfg_w.add_u32("minimax-m3.leading_dense_block_count", 1);
    cfg_w.add_u32("minimax-m3.expert_count", n_experts as u32);
    cfg_w.add_u32("minimax-m3.expert_used_count", 2);
    cfg_w.add_u32("minimax-m3.attention.head_count", nh as u32);
    cfg_w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.key_length", hd as u32);
    cfg_w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    cfg_w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    cfg_w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    cfg_w.add_u32("minimax-m3.attention.indexer.head_count", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    cfg_w.add_u32("minimax-m3.attention.indexer.top_k", 1);
    cfg_w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_mat("output.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_vec("output_norm.weight", &vec![1.0f32; h]);
    let (_cfg_guard, cfg_gguf) = cfg_w.open("minimax_m3_het_cfg");
    let cfg = ModelConfig::from_gguf(&cfg_gguf).unwrap();
    let meta_json = serde_json::json!({ "config": cfg });

    let slice_cols = |w: &[f32], rows: usize, total_cols: usize, c0: usize, c_len: usize| {
        let mut out = Vec::with_capacity(rows * c_len);
        for r in 0..rows {
            out.extend_from_slice(&w[r * total_cols + c0..r * total_cols + c0 + c_len]);
        }
        out
    };
    let add_encoded = |writer: &mut DubuShardWriter,
                       name: &str,
                       rows: usize,
                       cols: usize,
                       w: &[f32],
                       dt: DType,
                       axis: Option<u8>| match dt {
        DType::U_PROG24 => {
            let rep = quantize_uprog24(w, rows, cols).unwrap();
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rep.padded_rows,
                    axis,
                    &[
                        ("plane_hi", bytemuck::cast_slice(&rep.plane_hi)),
                        ("plane_lo", bytemuck::cast_slice(&rep.plane_lo)),
                        ("scales", bytemuck::cast_slice(&rep.scales)),
                    ],
                )
                .unwrap();
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(w.len() * 2);
            for &v in w {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            writer
                .add_tensor(name, dt, vec![rows, cols], rows, axis, &[("data", &bytes)])
                .unwrap();
        }
        DType::F32 => {
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rows,
                    axis,
                    &[("data", bytemuck::cast_slice(w))],
                )
                .unwrap();
        }
        other => panic!("unexpected test dtype {other:?}"),
    };
    let write_2d = |writers: &mut [DubuShardWriter],
                    name: &str,
                    rows: usize,
                    cols: usize,
                    w: &[f32],
                    dt: DType,
                    axis: Option<u8>| {
        let tp = writers.len();
        for (rank, wr) in writers.iter_mut().enumerate() {
            match axis {
                None => add_encoded(wr, name, rows, cols, w, dt, None),
                Some(0) => {
                    let sr = rows / tp;
                    let r0 = rank * sr;
                    add_encoded(
                        wr,
                        name,
                        sr,
                        cols,
                        &w[r0 * cols..(r0 + sr) * cols],
                        dt,
                        Some(0),
                    );
                }
                Some(1) => {
                    let sc = cols / tp;
                    let c0 = rank * sc;
                    add_encoded(
                        wr,
                        name,
                        rows,
                        sc,
                        &slice_cols(w, rows, cols, c0, sc),
                        dt,
                        Some(1),
                    );
                }
                _ => unreachable!(),
            }
        }
    };
    let write_1d = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
        for wr in writers.iter_mut() {
            wr.add_tensor(
                name,
                DType::F32,
                vec![v.len()],
                v.len(),
                None,
                &[("data", bytemuck::cast_slice(v))],
            )
            .unwrap();
        }
    };

    let pid = std::process::id();
    let p_tp1 = std::env::temp_dir().join(format!("uma_m3_het_tp1_{pid}.dubu-shard"));
    let p_r0 = std::env::temp_dir().join(format!("uma_m3_het_r0_{pid}.dubu-shard"));
    let p_r1 = std::env::temp_dir().join(format!("uma_m3_het_r1_{pid}.dubu-shard"));
    let mut tp1_w = vec![
        DubuShardWriter::create(
            &p_tp1,
            "minimax-m3",
            0,
            1,
            "tp",
            "m31-quality-2node",
            meta_json.clone(),
        )
        .unwrap(),
    ];
    let mut tp2_w = vec![
        DubuShardWriter::create(
            &p_r0,
            "minimax-m3",
            0,
            2,
            "tp",
            "m31-quality-2node",
            meta_json.clone(),
        )
        .unwrap(),
        DubuShardWriter::create(
            &p_r1,
            "minimax-m3",
            1,
            2,
            "tp",
            "m31-quality-2node",
            meta_json,
        )
        .unwrap(),
    ];

    let token_embd = rng.vec(vocab * h, 0.25);
    let output_w = rng.vec(vocab * h, 0.25);
    let output_norm = rng.norm_vec(h);
    for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
        write_2d(
            writers,
            "token_embd.weight",
            vocab,
            h,
            &token_embd,
            DType::BF16,
            Some(0),
        );
        write_2d(
            writers,
            "output.weight",
            vocab,
            h,
            &output_w,
            DType::U_PROG24,
            Some(0),
        );
        write_1d(writers, "output_norm.weight", &output_norm);
    }
    for l in 0..n_layers {
        let an = rng.norm_vec(h);
        let fnm = rng.norm_vec(h);
        let qn = rng.norm_vec(hd);
        let kn = rng.norm_vec(hd);
        let wq = rng.vec(nh * hd * h, 0.12);
        let wk = rng.vec(nkv * hd * h, 0.12);
        let wv = rng.vec(nkv * hd * h, 0.12);
        let wo = rng.vec(h * nh * hd, 0.12);
        for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
            write_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an);
            write_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm);
            write_1d(writers, &format!("blk.{l}.attn_q_norm.weight"), &qn);
            write_1d(writers, &format!("blk.{l}.attn_k_norm.weight"), &kn);
            write_2d(
                writers,
                &format!("blk.{l}.attn_q.weight"),
                nh * hd,
                h,
                &wq,
                DType::U_PROG24,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_k.weight"),
                nkv * hd,
                h,
                &wk,
                DType::U_PROG24,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_v.weight"),
                nkv * hd,
                h,
                &wv,
                DType::U_PROG24,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_output.weight"),
                h,
                nh * hd,
                &wo,
                DType::U_PROG24,
                Some(1),
            );
        }
        if l == 1 {
            let iqp = rng.vec(nkv * idim * h, 0.15);
            let ikp = rng.vec(idim * h, 0.15);
            let iqn = rng.norm_vec(idim);
            let ikn = rng.norm_vec(idim);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.indexer.q_proj.weight",
                    nkv * idim,
                    h,
                    &iqp,
                    DType::BF16,
                    None,
                );
                write_2d(
                    writers,
                    "blk.1.indexer.k_proj.weight",
                    idim,
                    h,
                    &ikp,
                    DType::BF16,
                    None,
                );
                write_1d(writers, "blk.1.indexer.q_norm.weight", &iqn);
                write_1d(writers, "blk.1.indexer.k_norm.weight", &ikn);
            }
        }
        if l == 0 {
            let fg = rng.vec(dense_inter * h, 0.12);
            let fu = rng.vec(dense_inter * h, 0.12);
            let fd = rng.vec(h * dense_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.0.ffn_gate.weight",
                    dense_inter,
                    h,
                    &fg,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_up.weight",
                    dense_inter,
                    h,
                    &fu,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_down.weight",
                    h,
                    dense_inter,
                    &fd,
                    DType::U_PROG24,
                    Some(1),
                );
            }
        } else {
            let router = rng.vec(n_experts * h, 0.2);
            let bias = rng.vec(n_experts, 0.05);
            let sg = rng.vec(s_inter * h, 0.12);
            let su = rng.vec(s_inter * h, 0.12);
            let sd = rng.vec(h * s_inter, 0.12);
            let ge = rng.vec(n_experts * e_inter * h, 0.12);
            let ue = rng.vec(n_experts * e_inter * h, 0.12);
            let de = rng.vec(n_experts * h * e_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.ffn_gate_inp.weight",
                    n_experts,
                    h,
                    &router,
                    DType::F32,
                    None,
                );
                write_1d(writers, "blk.1.exp_probs_b.bias", &bias);
                write_2d(
                    writers,
                    "blk.1.ffn_gate_shexp.weight",
                    s_inter,
                    h,
                    &sg,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_up_shexp.weight",
                    s_inter,
                    h,
                    &su,
                    DType::U_PROG24,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_down_shexp.weight",
                    h,
                    s_inter,
                    &sd,
                    DType::U_PROG24,
                    Some(1),
                );

                // Heterogeneous MoE: U3_SLICED for gate_exps + up_exps, U_PROG24 for down_exps
                let tp = writers.len();
                for (tname, erows, ecols, data, axis, is_down) in [
                    ("blk.1.ffn_gate_exps.weight", e_inter, h, &ge, 0u8, false),
                    ("blk.1.ffn_up_exps.weight", e_inter, h, &ue, 0u8, false),
                    ("blk.1.ffn_down_exps.weight", h, e_inter, &de, 1u8, true),
                ] {
                    for (rank, wr) in writers.iter_mut().enumerate() {
                        let (sr, sc) = if axis == 0 {
                            (erows / tp, ecols)
                        } else {
                            (erows, ecols / tp)
                        };
                        let mut p0 = Vec::new();
                        let mut p1 = Vec::new();
                        let mut p2 = Vec::new();
                        let mut padded = 0;
                        for e in 0..n_experts {
                            let eslice = &data[e * erows * ecols..(e + 1) * erows * ecols];
                            let sub = if axis == 0 {
                                let r0 = rank * sr;
                                eslice[r0 * sc..(r0 + sr) * sc].to_vec()
                            } else {
                                let c0 = rank * sc;
                                slice_cols(eslice, sr, ecols, c0, sc)
                            };
                            if is_down {
                                let rep = quantize_uprog24(&sub, sr, sc).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_hi));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_lo));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            } else {
                                let rep =
                                    quantize_u3_sliced_with_imatrix(&sub, sr, sc, None).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_b2));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_b1));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                        }
                        if is_down {
                            wr.add_tensor(
                                tname,
                                DType::U_PROG24,
                                vec![n_experts, sr, sc],
                                padded,
                                Some(axis),
                                &[("plane_hi", &p0), ("plane_lo", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        } else {
                            wr.add_tensor(
                                tname,
                                DType::U3_SLICED,
                                vec![n_experts, sr, sc],
                                padded,
                                Some(axis),
                                &[("plane_b2", &p0), ("plane_b1", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        }
                    }
                }
            }
        }
    }
    for wr in tp1_w.into_iter().chain(tp2_w) {
        wr.finish().unwrap();
    }

    let dev = gpu_device();
    let s1 = dubu_core::DubuShardFile::open(&p_tp1).unwrap();
    let m1 = TransformerModel::from_uma_shard_dist(dev.clone(), &s1, &LoadOptions::default(), None)
        .unwrap();
    let kv_cfg1 = m1
        .config
        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q4H, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, kv_cfg1).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &m1.config, 8);
    m1.forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv1, &mut seq1, 0, &mut scr1)
        .unwrap();
    m1.forward_logits_gpu(&[6], &mut kv1, &mut seq1, 5, &mut scr1)
        .unwrap();
    let tp1_logits = m1.read_logits(&scr1).unwrap()[..vocab].to_vec();

    let comms = create_inproc_world(2, WireDType::Bf16);
    let paths = [&p_r0, &p_r1];
    let results: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let shard_path = paths[r];
                let dev_r = dev.clone();
                s.spawn(move || {
                    let sh = dubu_core::DubuShardFile::open(shard_path).unwrap();
                    let model = TransformerModel::from_uma_shard_dist(
                        dev_r.clone(),
                        &sh,
                        &LoadOptions::default(),
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::Q4H, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 8);
                    model
                        .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    model
                        .forward_logits_gpu(&[6], &mut kv, &mut seq, 5, &mut scr)
                        .unwrap();
                    model.read_logits(&scr).unwrap()[..vocab].to_vec()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_logits_close("het tp2 r0 vs r1", &results[0], &results[1], 1e-4);
    let dot: f32 = tp1_logits
        .iter()
        .zip(results[0].iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = tp1_logits.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n2: f32 = results[0].iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (n1 * n2).max(1e-6);
    assert!(cos > 0.90, "heterogeneous TP=2 vs TP=1 cos too low: {cos}");

    let _ = std::fs::remove_file(&p_tp1);
    let _ = std::fs::remove_file(&p_r0);
    let _ = std::fs::remove_file(&p_r1);
}

#[test]
fn synthetic_qwen4_uma_shard_uprog24_q8_ple_parity() {
    use crate::arch::{cpu_load_3d_slices, cpu_load_matrix};
    use crate::weights::read_f32_vector;
    use dubu_core::{
        DType, DubuShardWriter, quantize_q8_0_row, quantize_uprog24, repack_q8_0_multi_bytes,
    };

    let n_trunk = 2usize;
    let total_blocks = 3usize;
    let h = 128usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let d_conv = 4usize;
    let nkh = 2usize;
    let nvh = 4usize;
    let dk = 128usize;
    let dv = 128usize;
    let conv_ch = nkh * dk * 2 + nvh * dv;
    let val_dim = nvh * dv;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let e_inter = 64usize;
    let s_inter = 64usize;
    let vocab = 64usize;
    let ple_vocab = 24usize;
    let ple_dim = 32usize;
    let ple_ngram = 3usize;
    let ple_hpn = 2usize;
    let p_heads = (ple_ngram - 1) * ple_hpn;
    let ple_kern = 4usize;

    let mut rng = Rng::new(0x9E4A_B10Cu64);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", total_blocks as u32);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_exp as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.hyper_connection.count", hc as u32);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    w.add_u32_array("qwen4exp.attention.recurrent_layers", &[1, 0, 0]);
    w.add_u32_array(
        "qwen4exp.attention.compress_ratios",
        &[0, kpool as u32, kpool as u32],
    );
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.top_k", 8);
    w.add_u32_array("qwen4exp.ple.layers", &[1]);
    w.add_u32("qwen4exp.ple.ngram_size", ple_ngram as u32);
    w.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpn as u32);
    w.add_u64_array("qwen4exp.ple.layer_multipliers", &[13, 97, 193]);
    w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[6, 6, 6, 6]);
    w.add_u64_array("qwen4exp.ple.head_offsets", &[0, 6, 12, 18]);
    w.add_u32("qwen4exp.ple.eos_token_id", 2);
    w.add_u32("qwen4exp.ple.image_token_id", 5);
    w.add_u32("qwen4exp.ple.conv_kernel", ple_kern as u32);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.2);
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.2);
    w.add_vec("output_hc_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8("output_hc_down.weight", hc * h, hc_lr, &mut rng, 0.15);
    w.add_mat_q8("output_hc_up.weight", hc_lr, hc * h, &mut rng, 0.15);
    w.add_mat_q8(
        "per_layer_token_embd.weight",
        ple_dim,
        ple_vocab,
        &mut rng,
        0.2,
    );
    w.add_vec("per_layer_token_embd.scale", &[0.75]);

    let add_real_hc = |wb: &mut GgufBuilder, prefix: &str, r: &mut Rng| {
        wb.add_vec(&format!("{prefix}_norm.weight"), &r.norm_vec(hc * h));
        wb.add_mat_q8(
            &format!("{prefix}_down_inject.weight"),
            hc * h,
            hc_lr + hc,
            r,
            0.15,
        );
        wb.add_mat_q8(&format!("{prefix}_up.weight"), hc_lr, hc * h, r, 0.15);
    };
    let add_real_moe = |wb: &mut GgufBuilder, l: usize, r: &mut Rng| {
        wb.add_mat(&format!("blk.{l}.ffn_gate_inp.weight"), h, n_exp, r, 0.25);
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_exp,
            r,
            0.2,
        );
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            r,
            0.2,
        );
        wb.add_mat_q8(&format!("blk.{l}.ffn_up_shexp.weight"), h, s_inter, r, 0.2);
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            r,
            0.2,
        );
        wb.add_vec(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            &r.vec(h, 0.15),
        );
    };

    add_real_hc(&mut w, "blk.0.hc_attn", &mut rng);
    w.add_mat_q8(
        "blk.0.attn_qkv_gate.weight",
        h,
        conv_ch + val_dim,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.0.ssm_beta_alpha.weight", h, 2 * nvh, &mut rng, 0.15);
    w.add_vec("blk.0.ssm_dt.bias", &rng.vec(nvh, 0.1));
    let mut sa = rng.vec(nvh, 0.05);
    for x in &mut sa {
        *x = -x.abs() - 0.02;
    }
    w.add_vec("blk.0.ssm_a", &sa);
    w.add_vec("blk.0.ssm_conv1d.weight", &rng.vec(conv_ch * d_conv, 0.15));
    w.add_vec("blk.0.ssm_norm.weight", &rng.norm_vec(dv));
    w.add_mat_q8("blk.0.ssm_out.weight", val_dim, h, &mut rng, 0.15);
    add_real_hc(&mut w, "blk.0.hc_ffn", &mut rng);
    add_real_moe(&mut w, 0, &mut rng);

    add_real_hc(&mut w, "blk.1.hc_attn", &mut rng);
    w.add_mat_q8("blk.1.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.1.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.1.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.1.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.1.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.1.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.1.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    w.add_mat_q8(
        "blk.1.ple_key.weight",
        p_heads * ple_dim,
        hc * h,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.1.ple_value.weight",
        p_heads * ple_dim,
        h,
        &mut rng,
        0.15,
    );
    w.add_vec("blk.1.ple_norm_key.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_query.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_conv.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_conv1d.weight", &rng.vec(ple_kern * hc * h, 0.1));
    add_real_hc(&mut w, "blk.1.hc_ffn", &mut rng);
    add_real_moe(&mut w, 1, &mut rng);

    w.add_mat_q8("blk.2.nextn.eh_proj.weight", 2 * h, h, &mut rng, 0.15);
    w.add_vec("blk.2.nextn.enorm.weight", &rng.norm_vec(h));
    w.add_vec("blk.2.nextn.hnorm.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.2.nextn.hc_head_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8(
        "blk.2.nextn.hc_head_down.weight",
        hc * h,
        hc_lr,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.2.nextn.hc_head_up.weight",
        hc_lr,
        hc * h,
        &mut rng,
        0.15,
    );
    add_real_hc(&mut w, "blk.2.nextn.hc_attn", &mut rng);
    w.add_mat_q8("blk.2.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.2.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.2.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.2.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.2.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.2.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.2.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    add_real_hc(&mut w, "blk.2.nextn.hc_ffn", &mut rng);
    add_real_moe(&mut w, 2, &mut rng);

    let (_guard, gguf) = w.open("qwen4_shard_src");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();

    let shard_path = std::env::temp_dir().join(format!(
        "uma_qwen4_uprog24_{}.dubu-shard",
        std::process::id()
    ));
    {
        let meta_json = serde_json::json!({ "config": cfg });
        let mut sw = DubuShardWriter::create(
            &shard_path,
            "qwen4",
            0,
            1,
            "tp",
            "qwen4-uprog24-hq",
            meta_json,
        )
        .unwrap();
        for (name, info) in &gguf.tensors {
            if info.dims.len() == 1 {
                let v = read_f32_vector(&gguf, name).unwrap();
                sw.add_tensor(
                    name,
                    DType::F32,
                    vec![v.len()],
                    v.len(),
                    None,
                    &[("data", bytemuck::cast_slice(&v))],
                )
                .unwrap();
            } else if info.dims.len() == 2 {
                let (rows, cols) = info.matrix_shape().unwrap();
                let mat = cpu_load_matrix(&gguf, name).unwrap();
                if cols.is_multiple_of(32) {
                    let mut raw_q8 = Vec::new();
                    for r in 0..rows {
                        raw_q8.extend_from_slice(
                            &quantize_q8_0_row(&mat[r * cols..(r + 1) * cols]).unwrap(),
                        );
                    }
                    let rep = repack_q8_0_multi_bytes(&[(&raw_q8, rows)], cols, false).unwrap();
                    sw.add_tensor(
                        name,
                        DType::Q8_0,
                        vec![rows, cols],
                        rows,
                        None,
                        &[
                            ("qs", bytemuck::cast_slice(&rep.qs)),
                            ("scales", bytemuck::cast_slice(&rep.scales)),
                        ],
                    )
                    .unwrap();
                } else {
                    sw.add_tensor(
                        name,
                        DType::F32,
                        vec![rows, cols],
                        rows,
                        None,
                        &[("data", bytemuck::cast_slice(&mat))],
                    )
                    .unwrap();
                }
            } else if info.dims.len() == 3 {
                let (n_e, sr, sc) = info.shape_3d().unwrap();
                let slices = cpu_load_3d_slices(&gguf, name).unwrap();
                let mut phi = Vec::new();
                let mut plo = Vec::new();
                let mut psc = Vec::new();
                let mut padded = 0;
                for s in &slices {
                    let rep = quantize_uprog24(s, sr, sc).unwrap();
                    padded = rep.padded_rows;
                    phi.extend_from_slice(&rep.plane_hi);
                    plo.extend_from_slice(&rep.plane_lo);
                    psc.extend_from_slice(&rep.scales);
                }
                sw.add_tensor(
                    name,
                    DType::U_PROG24,
                    vec![n_e, sr, sc],
                    padded,
                    None,
                    &[
                        ("plane_hi", bytemuck::cast_slice(&phi)),
                        ("plane_lo", bytemuck::cast_slice(&plo)),
                        ("scales", bytemuck::cast_slice(&psc)),
                    ],
                )
                .unwrap();
            }
        }
        sw.finish().unwrap();
    }

    let dev = gpu_device();
    let shard = dubu_core::DubuShardFile::open(&shard_path).unwrap();
    let gpu =
        TransformerModel::from_uma_shard_dist(dev.clone(), &shard, &LoadOptions::default(), None)
            .unwrap();
    assert_eq!(gpu.config.n_layers, n_trunk);
    let kv_cfg = gpu
        .config
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut scratch = ExecutionScratch::new(&dev, &gpu.config, 24);

    let mut seq = kv.new_sequence(&dev);
    let short_prompt = [1u32, 4, 7, 2, 11, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&short_prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&short_prompt, None);
    let dot: f32 = gpu_prefill
        .iter()
        .zip(cpu_prefill.iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = gpu_prefill.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n2: f32 = cpu_prefill.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (n1 * n2).max(1e-6);
    assert!(cos > 0.96, "qwen4 shard uprog24 prefill cos={cos}");

    let nt = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(nt, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&short_prompt, Some(nt));
    let cpu_mtp_v = cpu_mtp.unwrap();
    let dot_m: f32 = gpu_mtp
        .iter()
        .zip(cpu_mtp_v.iter())
        .map(|(a, b)| a * b)
        .sum();
    let m1: f32 = gpu_mtp.iter().map(|v| v * v).sum::<f32>().sqrt();
    let m2: f32 = cpu_mtp_v.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos_m = dot_m / (m1 * m2).max(1e-6);
    assert!(cos_m > 0.96, "qwen4 shard uprog24 mtp cos={cos_m}");
    kv.free_sequence(&mut seq);

    // Regression: batch = 3..=4 speculative verify + verify_ckpts rollback must match sequential decode.
    for verify_batch in [3usize, 4usize] {
        let verify_seq: Vec<u32> = (0..verify_batch)
            .map(|i| ((nt as usize + i * 5) % vocab) as u32)
            .collect();
        let mut seq_ref = kv.new_sequence(&dev);
        let mut seq_ver = kv.new_sequence(&dev);
        let mut seq_chk = kv.new_sequence(&dev);
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_ref, 0, &mut scratch, false)
            .unwrap();
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_ver, 0, &mut scratch, false)
            .unwrap();
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_chk, 0, &mut scratch, false)
            .unwrap();

        let mut seq_toks = Vec::with_capacity(verify_batch);
        let mut seq_logits = Vec::with_capacity(verify_batch * vocab);
        for (i, &tok) in verify_seq.iter().enumerate() {
            gpu.forward_tokens_gpu(
                &[tok],
                &mut kv,
                &mut seq_ref,
                short_prompt.len() + i,
                &mut scratch,
                true,
            )
            .unwrap();
            let l = dev.read_f32(&scratch.logits).unwrap();
            seq_toks.push(argmax(&l) as u32);
            seq_logits.extend_from_slice(&l);
        }

        let mut ckpts: Vec<dubu_kv::RecurrentStateSnapshot> =
            (0..verify_batch - 1).map(|_| Default::default()).collect();
        let got_ver_toks = gpu
            .forward_verify_last_k_with_ckpts(
                &verify_seq,
                &mut kv,
                &mut seq_ver,
                short_prompt.len(),
                &mut scratch,
                Some(&mut ckpts),
            )
            .unwrap();
        let ver_logits = dev.read_f32(&scratch.verify_logits).unwrap();
        let mad_v: f32 = ver_logits[..verify_batch * vocab]
            .iter()
            .zip(seq_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mad_v < 0.1,
            "qwen4 verify batch={verify_batch} logit mad={mad_v}"
        );
        assert_eq!(
            got_ver_toks, seq_toks,
            "qwen4 verify batch={verify_batch} argmax mismatch"
        );

        // Rollback after accepting 1 draft token (kept verify_seq[0..=1]) and decode bonus token 17.
        seq_ver.restore_recurrent_states(&dev, &ckpts[1]);
        kv.rollback(&mut seq_ver, short_prompt.len() + 2);
        gpu.forward_tokens_gpu(
            &[17u32],
            &mut kv,
            &mut seq_ver,
            short_prompt.len() + 2,
            &mut scratch,
            true,
        )
        .unwrap();
        let resumed_logits = dev.read_f32(&scratch.logits).unwrap();

        for (i, &tok) in [verify_seq[0], verify_seq[1], 17u32].iter().enumerate() {
            gpu.forward_tokens_gpu(
                &[tok],
                &mut kv,
                &mut seq_chk,
                short_prompt.len() + i,
                &mut scratch,
                true,
            )
            .unwrap();
        }
        let chk_logits = dev.read_f32(&scratch.logits).unwrap();
        let mad_r: f32 = resumed_logits
            .iter()
            .zip(chk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mad_r < 0.05 && argmax(&resumed_logits) == argmax(&chk_logits),
            "qwen4 verify rollback resume mismatch batch={verify_batch} mad={mad_r}"
        );
        kv.free_sequence(&mut seq_ref);
        kv.free_sequence(&mut seq_ver);
        kv.free_sequence(&mut seq_chk);
    }

    let _ = std::fs::remove_file(&shard_path);
}

fn make_raw_3d(
    dt: dubu_core::DType,
    n_exp: usize,
    name: &str,
    rows: usize,
    cols: usize,
    seed: u8,
    b: &mut GgufBuilder,
) -> Vec<f32> {
    use dubu_core::{DType, dequantize_row};
    let row_b = dt.row_bytes(cols).unwrap();
    let total_rows = n_exp * rows;
    let mut raw = vec![0u8; total_rows * row_b];
    let mut f32_all = vec![0.0f32; total_rows * cols];
    let bs = dt.block_bytes();
    let nb = cols / dt.block_size();
    for r in 0..total_rows {
        for blk in 0..nb {
            let off = r * row_b + blk * bs;
            for k in 0..bs {
                raw[off + k] = ((r as u8).wrapping_mul(11)
                    ^ (blk as u8).wrapping_mul(7)
                    ^ (k as u8).wrapping_mul(5)
                    ^ seed)
                    | 0x01;
            }
            let s_bits =
                half::f16::from_f32(0.002 + (((r + blk) % 5) as f32) * 0.0005).to_le_bytes();
            match dt {
                DType::Q6_K => {
                    raw[off + 208] = s_bits[0];
                    raw[off + 209] = s_bits[1];
                }
                DType::Q4_K | DType::Q5_K | DType::Q5_1 => {
                    raw[off] = s_bits[0];
                    raw[off + 1] = s_bits[1];
                    raw[off + 2] = s_bits[0];
                    raw[off + 3] = s_bits[1];
                }
                DType::IQ3_XXS | DType::IQ4_NL | DType::Q8_0 => {
                    raw[off..off + 2].copy_from_slice(&s_bits)
                }
                _ => {}
            }
        }
        dequantize_row(
            dt,
            &raw[r * row_b..(r + 1) * row_b],
            &mut f32_all[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    b.tensors.push((
        name.to_owned(),
        vec![cols, rows, n_exp],
        GgmlType::from_dtype(dt).unwrap(),
        raw,
    ));
    f32_all
}

#[test]
fn inkling_packed_router_and_experts_match_cpu() {
    use dubu_core::DType;
    let (h, width, experts) = (256, 96, 4);
    let mut rng = Rng::new(1212);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", 2);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.attention.head_count", 4);
    w.add_u32("inkling2_loop.expert_feed_forward_length", width as u32);
    w.add_u32("inkling2_loop.expert_count", experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_f32("inkling2_loop.expert_weights_scale", 8.);
    w.add_mat("token_embd.weight", h, 32, &mut rng, 0.1);
    for (l, dt) in [DType::Q5_1, DType::Q8_0].into_iter().enumerate() {
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            experts,
            &mut rng,
            0.25,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &[0.2, -0.1, 0.1, 0.05],
        );
        make_raw_3d(
            DType::Q5_K,
            experts,
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            2 * width,
            h,
            11,
            &mut w,
        );
        make_raw_3d(
            dt,
            experts,
            &format!("blk.{l}.ffn_down_exps.weight"),
            h,
            width,
            37,
            &mut w,
        );
    }
    let (_guard, gguf) = w.open("inkling_packed");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 3);
    for l in 0..2 {
        let gpu =
            super::load_frontier_ffn_weights(&dev, &gguf, l, &cfg, &LoadOptions::default(), &mut 0)
                .unwrap();
        assert!(matches!(
            gpu,
            super::FrontierFfnWeights::InklingPacked { .. }
        ));
        let cpu = super::cpu_load_frontier_ffn(&gguf, l, &cfg).unwrap();
        for batch in [1, 3] {
            let input = rng.vec(batch * h, 0.125);
            let expected = super::cpu_forward_ffn(&cfg, &cpu, &input, None, batch);
            let x = dev.create_f32(&input);
            let out = dev.empty_f32(batch * h);
            super::gpu_forward_ffn(&dev, &cfg, &gpu, &x, None, &out, batch, &mut scratch).unwrap();
            let got = dev.read_f32(&out).unwrap();
            for (a, b) in got.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 0.002 + 0.001 * b.abs(),
                    "layer {l} batch {batch} got {a} expected {b}"
                );
            }
        }
    }
}

#[test]
fn qwen4_mixed_moe_and_ggml_raw_parity() {
    use dubu_core::DType;
    check_qwen4_mixed_moe(DType::Q5_K, DType::Q6_K, 2, "qwen4_mixed_moe");
}

#[test]
fn flash_next_grouped_iq_moe_parity() {
    use dubu_core::DType;
    check_qwen4_mixed_moe(DType::IQ3_XXS, DType::IQ4_NL, 11, "flash_next_iq");
}

fn check_qwen4_mixed_moe(
    gate_dt: dubu_core::DType,
    down_dt: dubu_core::DType,
    batch: usize,
    tag: &str,
) {
    use super::qwen4::{Qwen4FfnWeights, gpu_run_qwen4_ffn_into_scratch};
    use super::{PackedMoeProj, copy_slice, load_matrix, load_packed_moe_proj};
    use dubu_core::{cpu_matvec_f32, quantize_uprog24};

    let h = 256usize;
    let d_ff = 256usize;
    let n_exp = 4usize;
    let k_used = 2usize;

    let mut rng = Rng::new(0x51E4_0042u64);
    let mut wb = GgufBuilder::new();
    wb.add_str("general.architecture", "qwen4exp");
    wb.add_u32("qwen4exp.block_count", 1);
    wb.add_u32("qwen4exp.embedding_length", h as u32);
    wb.add_u32("qwen4exp.feed_forward_length", d_ff as u32);
    wb.add_u32("qwen4exp.expert_feed_forward_length", d_ff as u32);
    wb.add_u32("qwen4exp.expert_count", n_exp as u32);
    wb.add_u32("qwen4exp.expert_used_count", k_used as u32);
    wb.add_u32("qwen4exp.attention.head_count", 4);
    wb.add_u32("qwen4exp.attention.head_count_kv", 2);
    wb.add_u32("qwen4exp.attention.key_length", 64);

    wb.add_mat_q8("token_embd.weight", h, 32, &mut rng, 0.1);
    wb.add_mat("blk.0.ffn_gate_inp.weight", h, n_exp, &mut rng, 0.2);
    wb.add_3d_q8("blk.0.ffn_down_exps.weight", d_ff, h, n_exp, &mut rng, 0.05);
    let gate_f32 = make_raw_3d(
        gate_dt,
        n_exp,
        "blk.1.ffn_gate_exps.weight",
        d_ff,
        h,
        13,
        &mut wb,
    );
    let up_f32 = make_raw_3d(
        gate_dt,
        n_exp,
        "blk.1.ffn_up_exps.weight",
        d_ff,
        h,
        29,
        &mut wb,
    );
    let down_f32 = make_raw_3d(
        down_dt,
        n_exp,
        "blk.1.ffn_down_exps.weight",
        h,
        d_ff,
        41,
        &mut wb,
    );

    let (_guard, gguf) = wb.open(tag);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let scratch = ExecutionScratch::new(&dev, &cfg, batch);

    let x_host = rng.vec(batch * h, 0.35);
    let x_gpu = dev.create_f32(&x_host);
    copy_slice(&dev, &x_gpu, &scratch.q4_cur, 0, 0, batch * h);

    let mut bytes_out = 0u64;
    let router = load_matrix(
        &dev,
        &gguf,
        "blk.0.ffn_gate_inp.weight",
        &LoadOptions::default(),
        &mut bytes_out,
    )
    .unwrap();

    // Case 1: U_PROG24 gate/up + Q8_0SoA down
    let gu_f32: Vec<f32> = rng.vec(n_exp * d_ff * h, 0.15);
    let uu_f32: Vec<f32> = rng.vec(n_exp * d_ff * h, 0.15);
    let pack_uprog = |src: &[f32]| -> PackedMoeProj {
        let mut phi = Vec::new();
        let mut plo = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_uprog24(&src[e * d_ff * h..(e + 1) * d_ff * h], d_ff, h).unwrap();
            padded = rep.padded_rows;
            phi.extend_from_slice(&rep.plane_hi);
            plo.extend_from_slice(&rep.plane_lo);
            psc.extend_from_slice(&rep.scales);
        }
        PackedMoeProj::UProg24 {
            plane_hi: dev.create_u32(&phi),
            plane_lo: dev.create_u32(&plo),
            scales: dev.create_u32(&psc),
            n_experts: n_exp,
            rows_per_expert: d_ff,
            cols: h,
            padded_rows: padded,
        }
    };
    let down_q8_proj = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_down",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    assert!(matches!(down_q8_proj, PackedMoeProj::Q8_0SoA { .. }));
    let down_q8_f32 = {
        let slices = super::cpu_load_3d_slices(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        slices.concat()
    };

    let ffn_uprog_q8 = Qwen4FfnWeights {
        router,
        gate_exps: pack_uprog(&gu_f32),
        up_exps: pack_uprog(&uu_f32),
        down_exps: down_q8_proj,
        shared: None,
        router_has_shared_gate: false,
    };
    gpu_run_qwen4_ffn_into_scratch(
        &dev,
        &cfg,
        &ffn_uprog_q8,
        batch,
        false,
        false,
        None,
        &scratch,
        0,
        None,
    );
    let top_idx = dev.read_u32(&scratch.q4_moe_top_idx).unwrap();
    let top_w = dev.read_f32(&scratch.q4_moe_top_w).unwrap();
    let got_mixed = dev.read_f32(&scratch.q4_block_out).unwrap();

    let cpu_moe_ref = |gf: &[f32], uf: &[f32], df: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let xr = &x_host[t * h..(t + 1) * h];
            for s in 0..k_used {
                let w = top_w[t * k_used + s];
                if w == 0.0 {
                    continue;
                }
                let e = top_idx[t * k_used + s] as usize;
                let gv = cpu_matvec_f32(&gf[e * d_ff * h..(e + 1) * d_ff * h], xr, d_ff, h, 1);
                let uv = cpu_matvec_f32(&uf[e * d_ff * h..(e + 1) * d_ff * h], xr, d_ff, h, 1);
                let act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let dv = cpu_matvec_f32(&df[e * h * d_ff..(e + 1) * h * d_ff], &act, h, d_ff, 1);
                for r in 0..h {
                    out[t * h + r] += w * dv[r];
                }
            }
        }
        out
    };
    let ref_mixed = cpu_moe_ref(&gu_f32, &uu_f32, &down_q8_f32);
    let dot1: f32 = got_mixed[..batch * h]
        .iter()
        .zip(ref_mixed.iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = got_mixed[..batch * h]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let n2: f32 = ref_mixed.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos1 = dot1 / (n1 * n2).max(1e-6);
    assert!(cos1 > 0.96, "uprog24+q8_0_soa mixed MoE cos={cos1}");

    // Case 2: Mixed raw projections loaded directly from GGUF
    let ggml_gate = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_gate",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    let ggml_up = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_up",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    let ggml_down = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_down",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    assert!(matches!(
        ggml_gate,
        PackedMoeProj::GgmlRaw {
            dtype,
            ..
        } if dtype == gate_dt
    ));
    assert!(matches!(
        ggml_down,
        PackedMoeProj::GgmlRaw {
            dtype,
            ..
        } if dtype == down_dt
    ));
    let router2 = load_matrix(
        &dev,
        &gguf,
        "blk.0.ffn_gate_inp.weight",
        &LoadOptions::default(),
        &mut bytes_out,
    )
    .unwrap();
    let ffn_ggml = Qwen4FfnWeights {
        router: router2,
        gate_exps: ggml_gate,
        up_exps: ggml_up,
        down_exps: ggml_down,
        shared: None,
        router_has_shared_gate: false,
    };
    gpu_run_qwen4_ffn_into_scratch(
        &dev, &cfg, &ffn_ggml, batch, false, false, None, &scratch, 0, None,
    );
    let got_ggml = dev.read_f32(&scratch.q4_block_out).unwrap();
    let ref_ggml = cpu_moe_ref(&gate_f32, &up_f32, &down_f32);
    let mad = got_ggml[..batch * h]
        .iter()
        .zip(ref_ggml.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        mad < 5e-2,
        "qwen4 ggml_raw {gate_dt:?}+{down_dt:?} MoE mad={mad}"
    );
}

#[test]
fn synthetic_qwen4_batched_decode_and_multi_lora_parity() {
    use crate::lora::{
        LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
        generate_synthetic_lora_gguf,
    };

    let (guard, gguf) = build_synthetic_qwen4_hybrid_gguf("qwen4_batch_lora");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(gpu.supports_decode_batch());

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let prompts: [Vec<u32>; 4] = [
        vec![1, 2, 3],
        vec![4, 5, 6, 7, 8],
        vec![9, 10],
        vec![11, 12, 13, 14, 15, 16, 17],
    ];
    let step1 = [18u32, 19, 20, 21];
    let step2 = [22u32, 23, 1, 2];
    let vocab = cfg.vocab_size;

    // 1. Base B=4 batched decode parity across 2 steps vs 4 independent B=1 decodes.
    let mut base_ref_s1 = Vec::new();
    let mut base_ref_s2 = Vec::new();
    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        for b in 0..4 {
            let mut seq = kv.new_sequence(&dev);
            gpu.forward_logits_gpu(&prompts[b], &mut kv, &mut seq, 0, &mut scratch)
                .unwrap();
            gpu.forward_logits_gpu(
                &[step1[b]],
                &mut kv,
                &mut seq,
                prompts[b].len(),
                &mut scratch,
            )
            .unwrap();
            base_ref_s1.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
            gpu.forward_logits_gpu(
                &[step2[b]],
                &mut kv,
                &mut seq,
                prompts[b].len() + 1,
                &mut scratch,
            )
            .unwrap();
            base_ref_s2.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
        }
    }

    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let mut s3 = kv.new_sequence(&dev);
        {
            let seqs_mut = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (b, seq) in seqs_mut.into_iter().enumerate() {
                gpu.forward_logits_gpu(&prompts[b], &mut kv, seq, 0, &mut scratch)
                    .unwrap();
            }
        }

        let mut seqs_ref = [&mut s0, &mut s1, &mut s2, &mut s3];
        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step1,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            None,
        )
        .unwrap();
        let got_s1 = gpu.read_batch_logits(&scratch, 4).unwrap();
        let argmax_s1 = gpu.argmax_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got_s1[b * vocab..(b + 1) * vocab];
            assert_logits_close(
                &format!("qwen4_b4_base_s1_slot{b}"),
                row,
                &base_ref_s1[b],
                1e-3,
            );
            assert_eq!(argmax_s1[b] as usize, argmax(&base_ref_s1[b]));
        }

        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step2,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            None,
        )
        .unwrap();
        let got_s2 = gpu.read_batch_logits(&scratch, 4).unwrap();
        let argmax_s2 = gpu.argmax_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got_s2[b * vocab..(b + 1) * vocab];
            assert_logits_close(
                &format!("qwen4_b4_base_s2_slot{b}"),
                row,
                &base_ref_s2[b],
                1e-3,
            );
            assert_eq!(argmax_s2[b] as usize, argmax(&base_ref_s2[b]));
        }
    }

    // 2. Heterogeneous MultiLoraBgmv parity across B=4 mixed lengths & adapters.
    let pid = std::process::id();
    let lora_a_path = std::env::temp_dir().join(format!("uma_qwen4_batch_lora_a_{pid}.gguf"));
    let lora_b_path = std::env::temp_dir().join(format!("uma_qwen4_batch_lora_b_{pid}.gguf"));
    generate_synthetic_lora_gguf(
        Some(&guard.0),
        Some(&gpu.config),
        &lora_a_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::AttnDnShared,
        0.25,
        11,
        None,
    )
    .unwrap();
    generate_synthetic_lora_gguf(
        Some(&guard.0),
        Some(&gpu.config),
        &lora_b_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::Attn,
        0.25,
        22,
        None,
    )
    .unwrap();

    let adapter_a = LoraAdapter::from_gguf(
        &dev,
        &lora_a_path,
        "a".into(),
        1.0,
        LoraExecMode::FusedWave32,
        Some(LoraDtype::Bf16),
    )
    .unwrap();
    let adapter_b = LoraAdapter::from_gguf(
        &dev,
        &lora_b_path,
        "b".into(),
        1.0,
        LoraExecMode::FusedWave32,
        Some(LoraDtype::Bf16),
    )
    .unwrap();
    let mut reg = LoraRegistry::new();
    reg.insert(&dev, adapter_a).unwrap();
    reg.insert(&dev, adapter_b).unwrap();

    let slot_names: [Option<String>; 4] =
        [None, Some("a".into()), Some("b".into()), Some("a".into())];
    let mut lora_ref = Vec::new();
    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        for b in 0..4 {
            let mut seq = kv.new_sequence(&dev);
            let ctx = slot_names[b]
                .as_deref()
                .and_then(|n| reg.get(n))
                .map(LoraRuntimeContext::Single);
            gpu.forward_tokens_gpu_with_lora(
                &prompts[b],
                &mut kv,
                &mut seq,
                0,
                &mut scratch,
                true,
                ctx,
            )
            .unwrap();
            gpu.forward_tokens_gpu_with_lora(
                &[step1[b]],
                &mut kv,
                &mut seq,
                prompts[b].len(),
                &mut scratch,
                true,
                ctx,
            )
            .unwrap();
            lora_ref.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
        }
    }

    let delta_vs_base: f32 = lora_ref[1]
        .iter()
        .zip(base_ref_s1[1].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        delta_vs_base > 1e-3,
        "expected synthetic LoRA to measurably alter logits, got max_diff={delta_vs_base}"
    );

    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let mut s3 = kv.new_sequence(&dev);
        {
            let seqs_mut = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (b, seq) in seqs_mut.into_iter().enumerate() {
                let ctx = slot_names[b]
                    .as_deref()
                    .and_then(|n| reg.get(n))
                    .map(LoraRuntimeContext::Single);
                gpu.forward_tokens_gpu_with_lora(
                    &prompts[b],
                    &mut kv,
                    seq,
                    0,
                    &mut scratch,
                    true,
                    ctx,
                )
                .unwrap();
            }
        }
        let mut seqs_ref = [&mut s0, &mut s1, &mut s2, &mut s3];
        let ctx = LoraRuntimeContext::BatchBgmv {
            registry: &reg,
            slot_adapters: &slot_names,
        };
        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step1,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            Some(ctx),
        )
        .unwrap();
        let got = gpu.read_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got[b * vocab..(b + 1) * vocab];
            assert_logits_close(&format!("qwen4_b4_bgmv_slot{b}"), row, &lora_ref[b], 1e-3);
        }
    }

    let _ = std::fs::remove_file(lora_a_path);
    let _ = std::fs::remove_file(lora_b_path);
}

#[test]
fn synthetic_gemma4_dense_tp2_and_batched_decode_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use std::sync::Arc;

    let mut rng = Rng::new(4099);
    let h = 32usize;
    let vocab = 32usize;
    let n_layers = 4usize;
    let nh = 4usize;
    let nkv_swa = 2usize;
    let nkv_glob = 2usize;
    let hd_swa = 16usize;
    let hd_glob = 32usize;
    let rot_glob = 16usize;
    let dense_inter = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "gemma4");
    w.add_u32("gemma4.block_count", n_layers as u32);
    w.add_u32("gemma4.embedding_length", h as u32);
    w.add_u32("gemma4.feed_forward_length", dense_inter as u32);
    w.add_u32("gemma4.attention.head_count", nh as u32);
    w.add_u32("gemma4.attention.head_count_kv", nkv_swa as u32);
    w.add_u32("gemma4.attention.head_count_kv_global", nkv_glob as u32);
    w.add_u32("gemma4.attention.key_length", hd_glob as u32);
    w.add_u32("gemma4.attention.key_length_swa", hd_swa as u32);
    w.add_u32("gemma4.rope.dimension_count", rot_glob as u32);
    w.add_f32("gemma4.rope.freq_base", 1_000_000.0);
    w.add_f32("gemma4.rope.freq_base_swa", 10_000.0);
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("gemma4.attention.scale", 1.0);
    w.add_f32("gemma4.final_logit_softcapping", 30.0);
    w.add_bool_array(
        "gemma4.attention.sliding_window_pattern",
        &[true, false, true, false],
    );
    w.add_u32("gemma4.attention.sliding_window", 4);
    w.add_u32("gemma4.attention.shared_kv_layers", 0);

    // Tied embeddings (no separate output.weight), matching Gemma-4-31B-it.
    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("rope_freqs.weight", &vec![1.0f32; rot_glob / 2]);

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        let hd = if is_swa { hd_swa } else { hd_glob };
        let nkv = if is_swa { nkv_swa } else { nkv_glob };
        let has_v = is_swa; // tie_k_v=true on global attention layers

        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        if has_v {
            w.add_mat(
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
                &mut rng,
                0.15,
            );
        }
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_vec(&format!("blk.{l}.attn_post_norm.weight"), &rng.norm_vec(h));

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            dense_inter,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up.weight"),
            h,
            dense_inter,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down.weight"),
            dense_inter,
            h,
            &mut rng,
            0.15,
        );
        w.add_vec(&format!("blk.{l}.ffn_post_norm.weight"), &rng.norm_vec(h));
    }

    let (_guard, gguf) = w.open("gemma4_dense_tp2");
    let dev = gpu_device();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(gpu.supports_decode_batch());

    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let prompt = [2u32, 5, 1, 7];
    let step_tok = [3u32];
    let verify_toks = [4u32, 6, 8];

    // 1. Single-node reference logits, verify_last_k, and sequential vs batched decode
    let mut kv_ref = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq_ref = kv_ref.new_sequence(&dev);
    let mut scratch_ref = ExecutionScratch::new(&dev, &cfg, 8);
    gpu.forward_logits_gpu(&prompt, &mut kv_ref, &mut seq_ref, 0, &mut scratch_ref)
        .unwrap();
    let ref_prefill = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();

    gpu.forward_logits_gpu(
        &step_tok,
        &mut kv_ref,
        &mut seq_ref,
        prompt.len(),
        &mut scratch_ref,
    )
    .unwrap();
    let ref_dec = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();

    let ref_verify = gpu
        .forward_verify_last_k(
            &verify_toks,
            &mut kv_ref,
            &mut seq_ref,
            prompt.len() + 1,
            &mut scratch_ref,
        )
        .unwrap();

    // Sequential 2-slot reference vs batched decode (batch = 2)
    let p_a = [2u32, 5];
    let p_b = [1u32, 7, 3];
    let n_ab = [4u32, 6];
    let mut seq_a_ref = kv_ref.new_sequence(&dev);
    let mut seq_b_ref = kv_ref.new_sequence(&dev);
    gpu.forward_logits_gpu(&p_a, &mut kv_ref, &mut seq_a_ref, 0, &mut scratch_ref)
        .unwrap();
    gpu.forward_logits_gpu(
        &[n_ab[0]],
        &mut kv_ref,
        &mut seq_a_ref,
        p_a.len(),
        &mut scratch_ref,
    )
    .unwrap();
    let ref_slot0 = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();
    gpu.forward_logits_gpu(&p_b, &mut kv_ref, &mut seq_b_ref, 0, &mut scratch_ref)
        .unwrap();
    gpu.forward_logits_gpu(
        &[n_ab[1]],
        &mut kv_ref,
        &mut seq_b_ref,
        p_b.len(),
        &mut scratch_ref,
    )
    .unwrap();
    let ref_slot1 = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();

    let mut seq_a = kv_ref.new_sequence(&dev);
    let mut seq_b = kv_ref.new_sequence(&dev);
    gpu.forward_logits_gpu(&p_a, &mut kv_ref, &mut seq_a, 0, &mut scratch_ref)
        .unwrap();
    gpu.forward_logits_gpu(&p_b, &mut kv_ref, &mut seq_b, 0, &mut scratch_ref)
        .unwrap();
    let mut slots = [&mut seq_a, &mut seq_b];
    let batch_ids = gpu
        .forward_decode_batch_gpu(&n_ab, &mut kv_ref, &mut slots, &mut scratch_ref)
        .unwrap();
    let batch_logits = gpu.read_batch_logits(&scratch_ref, 2).unwrap();
    assert_logits_close(
        "gemma4 batch slot0",
        &batch_logits[..vocab],
        &ref_slot0,
        1e-2,
    );
    assert_logits_close(
        "gemma4 batch slot1",
        &batch_logits[vocab..2 * vocab],
        &ref_slot1,
        1e-2,
    );
    assert_eq!(
        batch_ids,
        vec![argmax(&ref_slot0) as u32, argmax(&ref_slot1) as u32]
    );

    // 2. TP=2 inproc parity (prefill, decode, verify_last_k, supports_decode_batch == false)
    let comms = create_inproc_world(2, WireDType::F32);
    let tp_results = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let dev_r = dev.clone();
                let gguf_r = &gguf;
                s.spawn(move || {
                    let model = TransformerModel::from_gguf_dist(
                        dev_r.clone(),
                        gguf_r,
                        &LoadOptions::default(),
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let batch_flag = model.supports_decode_batch();
                    let kv_cfg_r = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::F16, model.dist.as_ref())
                        .unwrap();
                    let mut kv_r = PagedKvCache::new(&dev_r, kv_cfg_r).unwrap();
                    let mut seq_r = kv_r.new_sequence(&dev_r);
                    let mut scr_r = ExecutionScratch::new(&dev_r, &model.config, 8);
                    model
                        .forward_logits_gpu(&prompt, &mut kv_r, &mut seq_r, 0, &mut scr_r)
                        .unwrap();
                    let pre = model.read_logits(&scr_r).unwrap()[..vocab].to_vec();
                    model
                        .forward_logits_gpu(
                            &step_tok,
                            &mut kv_r,
                            &mut seq_r,
                            prompt.len(),
                            &mut scr_r,
                        )
                        .unwrap();
                    let dec = model.read_logits(&scr_r).unwrap()[..vocab].to_vec();
                    let ver = model
                        .forward_verify_last_k(
                            &verify_toks,
                            &mut kv_r,
                            &mut seq_r,
                            prompt.len() + 1,
                            &mut scr_r,
                        )
                        .unwrap();
                    (pre, dec, ver, batch_flag)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    for (rank, (pre, dec, ver, batch_flag)) in tp_results.iter().enumerate() {
        assert!(
            !batch_flag,
            "rank {rank}: TP Gemma4 must report supports_decode_batch() == false"
        );
        assert_logits_close(
            &format!("gemma4 tp2 rank{rank} prefill"),
            pre,
            &ref_prefill,
            1e-2,
        );
        assert_logits_close(
            &format!("gemma4 tp2 rank{rank} decode"),
            dec,
            &ref_dec,
            1e-2,
        );
        assert_eq!(argmax(pre), argmax(&ref_prefill));
        assert_eq!(argmax(dec), argmax(&ref_dec));
        assert_eq!(ver, &ref_verify);
    }
}

fn build_synthetic_hy4_flash_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 3usize;
    let head_counts = [4u32, 8, 4, 4];
    let swa_pattern = [false, true, false, false];
    let idx_types = [true, false, true];
    let q_lora = 64usize;
    let kv_lora = 64usize;
    let rdim = 32usize;
    let key_mla = 96usize;
    let qk_nope = key_mla - rdim;
    let v_mla = 64usize;
    let abs_dim = kv_lora + rdim;
    let hc = 4usize;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let top_k = 8usize;
    let dense_inter = 64usize;
    let latent = 512usize;
    let d_ff_exp = 512usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let shexp_inter = 64usize;
    let p_heads_per_ngram = 4usize;
    let p_ngram = 3usize;
    let p_cols = (p_ngram - 1) * p_heads_per_ngram;
    let p_dim = 32usize;
    let p_vocab = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "hy_v4_flash");
    w.add_u32("hy_v4_flash.block_count", (n_layers + 1) as u32);
    w.add_u32("hy_v4_flash.context_length", 256);
    w.add_u32("hy_v4_flash.embedding_length", h as u32);
    w.add_u32("hy_v4_flash.feed_forward_length", dense_inter as u32);
    w.add_u32("hy_v4_flash.leading_dense_block_count", 1);
    w.add_u32_array("hy_v4_flash.attention.head_count", &head_counts);
    w.add_u32("hy_v4_flash.attention.head_count_kv", 1);
    w.add_u32("hy_v4_flash.attention.q_lora_rank", q_lora as u32);
    w.add_u32("hy_v4_flash.attention.kv_lora_rank", kv_lora as u32);
    w.add_u32("hy_v4_flash.attention.key_length", abs_dim as u32);
    w.add_u32("hy_v4_flash.attention.value_length", kv_lora as u32);
    w.add_u32("hy_v4_flash.attention.key_length_mla", key_mla as u32);
    w.add_u32("hy_v4_flash.attention.value_length_mla", v_mla as u32);
    w.add_u32("hy_v4_flash.rope.dimension_count", rdim as u32);
    w.add_f32("hy_v4_flash.rope.freq_base", 1_000_000.0);
    w.add_f32("hy_v4_flash.rope.freq_base_swa", 10_000.0);
    w.add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("hy_v4_flash.attention.sliding_window", 4);
    w.add_bool_array("hy_v4_flash.attention.sliding_window_pattern", &swa_pattern);
    w.add_u32("hy_v4_flash.attention.indexer.head_count", idx_h as u32);
    w.add_u32("hy_v4_flash.attention.indexer.key_length", idx_d as u32);
    w.add_u32("hy_v4_flash.attention.indexer.top_k", top_k as u32);
    w.add_u32("hy_v4_flash.attention.indexer.kpool", kpool as u32);
    w.kvs.push((
        "hy_v4_flash.attention.indexer.kpool_select_tail".to_owned(),
        GgufValue::Bool(true),
    ));
    w.add_bool_array("hy_v4_flash.attention.indexer.types", &idx_types);
    w.add_u32("hy_v4_flash.hyper_connection.count", hc as u32);
    w.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-6);
    w.add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0);
    w.add_u32("hy_v4_flash.expert_count", n_exp as u32);
    w.add_u32("hy_v4_flash.expert_used_count", k_used as u32);
    w.add_u32("hy_v4_flash.expert_feed_forward_length", d_ff_exp as u32);
    w.add_u32("hy_v4_flash.expert_latent_length", latent as u32);
    w.add_u32("hy_v4_flash.expert_shared_count", 1);
    w.add_u32(
        "hy_v4_flash.expert_shared_feed_forward_length",
        shexp_inter as u32,
    );
    w.add_f32("hy_v4_flash.expert_weights_scale", 2.0);
    w.kvs.push((
        "hy_v4_flash.expert_weights_norm".to_owned(),
        GgufValue::Bool(true),
    ));
    w.add_u32("hy_v4_flash.expert_gating_func", 2);
    w.add_f32("hy_v4_flash.swiglu_clamp_exp", 0.5);
    w.add_u32_array("hy_v4_flash.ple.layers", &[0]);
    w.add_u32("hy_v4_flash.ple.ngram_size", p_ngram as u32);
    w.add_u32("hy_v4_flash.ple.heads_per_ngram", p_heads_per_ngram as u32);
    w.add_u32("hy_v4_flash.embedding_length_per_layer_input", p_dim as u32);
    w.add_u32("hy_v4_flash.engram.pad_token_id", (vocab - 1) as u32);
    let tmap: Vec<i32> = (0..vocab as i32).collect();
    w.add_i32_array("hy_v4_flash.engram.token_map", &tmap);
    w.add_u64_array("hy_v4_flash.ple.layer_multipliers", &[13, 97, 193]);
    w.add_u64_array(
        "hy_v4_flash.ple.head_offsets",
        &[0, 8, 16, 24, 32, 40, 48, 56],
    );
    w.add_u64_array("hy_v4_flash.ple.head_vocab_sizes", &[8; 8]);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.05);
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.10);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_mat("output_hc_fn.weight", hc * h, hc, &mut rng, 0.04);
    w.add_vec("output_hc_base.weight", &rng.vec(hc, 0.05));
    w.add_vec("output_hc_scale.weight", &[0.5]);
    w.add_mat_q8(
        "per_layer_token_embd.weight",
        p_dim,
        p_vocab,
        &mut rng,
        0.05,
    );

    let add_3d_q4k = |wb: &mut GgufBuilder,
                      name: &str,
                      cols: usize,
                      rows: usize,
                      slices: usize,
                      r: &mut Rng,
                      scale: f32| {
        let mut raw = Vec::new();
        for _ in 0..slices * rows {
            let row = r.vec(cols, scale);
            raw.extend_from_slice(&dubu_core::quantize_q4_k_row(&row).unwrap());
        }
        wb.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::Q4_K,
            raw,
        ));
    };

    for (l, &nh_u) in head_counts.iter().enumerate() {
        let nh = nh_u as usize;
        let is_nextn = l == n_layers;
        let pfx = format!("blk.{l}");
        if !is_nextn {
            w.add_mat(
                &format!("{pfx}.hc_attn_fn.weight"),
                hc * h,
                2 * hc,
                &mut rng,
                0.04,
            );
            w.add_vec(
                &format!("{pfx}.hc_attn_base.weight"),
                &rng.vec(2 * hc, 0.05),
            );
            w.add_vec(&format!("{pfx}.hc_attn_scale.weight"), &[0.5, 0.5]);
            w.add_mat(
                &format!("{pfx}.hc_ffn_fn.weight"),
                hc * h,
                2 * hc,
                &mut rng,
                0.04,
            );
            w.add_vec(&format!("{pfx}.hc_ffn_base.weight"), &rng.vec(2 * hc, 0.05));
            w.add_vec(&format!("{pfx}.hc_ffn_scale.weight"), &[0.5, 0.5]);
        } else {
            w.add_vec(&format!("{pfx}.nextn.enorm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("{pfx}.nextn.hnorm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("{pfx}.nextn.eh_proj.weight"),
                2 * h,
                h,
                &mut rng,
                0.04,
            );
            w.add_vec(
                &format!("{pfx}.nextn.shared_head_norm.weight"),
                &rng.norm_vec(h),
            );
        }

        if !is_nextn && l == 0 {
            w.add_mat_q8(
                &format!("{pfx}.engram_kv.weight"),
                p_cols * p_dim,
                (hc + 1) * h,
                &mut rng,
                0.04,
            );
            w.add_vec(
                &format!("{pfx}.engram_kv_b.weight"),
                &rng.vec((hc + 1) * h, 0.03),
            );
            w.add_vec(&format!("{pfx}.engram_gate.weight"), &rng.vec(hc * h, 0.05));
            w.add_vec(
                &format!("{pfx}.engram_lookup_norm.weight"),
                &rng.norm_vec(p_cols * p_dim),
            );
            w.add_vec(&format!("{pfx}.engram_pre_gamma.weight"), &rng.norm_vec(h));
            w.add_vec(
                &format!("{pfx}.engram_hc_scale.weight"),
                &rng.vec(hc * h, 0.04),
            );
        }

        w.add_vec(&format!("{pfx}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("{pfx}.attn_sinks.weight"), &rng.vec(nh, 0.1));
        w.add_mat_q8(&format!("{pfx}.attn_q_a.weight"), h, q_lora, &mut rng, 0.05);
        w.add_vec(
            &format!("{pfx}.attn_q_a_norm.weight"),
            &rng.norm_vec(q_lora),
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_q_b.weight"),
            q_lora,
            nh * key_mla,
            &mut rng,
            0.05,
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_kv_a_mqa.weight"),
            h,
            abs_dim,
            &mut rng,
            0.05,
        );
        w.add_vec(
            &format!("{pfx}.attn_kv_a_norm.weight"),
            &rng.norm_vec(kv_lora),
        );
        w.add_3d_q8(
            &format!("{pfx}.attn_k_b.weight"),
            qk_nope,
            kv_lora,
            nh,
            &mut rng,
            0.05,
        );
        w.add_3d_q8(
            &format!("{pfx}.attn_v_b.weight"),
            kv_lora,
            v_mla,
            nh,
            &mut rng,
            0.05,
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_output.weight"),
            nh * v_mla,
            h,
            &mut rng,
            0.05,
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_gate.weight"),
            h,
            nh * v_mla,
            &mut rng,
            0.05,
        );
        w.add_vec(
            &format!("{pfx}.post_attention_norm.weight"),
            &rng.norm_vec(h),
        );

        if is_nextn || idx_types[l] {
            w.add_mat_q8(
                &format!("{pfx}.indexer.attn_k.weight"),
                h,
                idx_d,
                &mut rng,
                0.05,
            );
            w.add_vec(
                &format!("{pfx}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_d),
            );
            w.add_mat_q8(
                &format!("{pfx}.indexer_compressor_value.weight"),
                idx_d,
                idx_d,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.indexer_compressor_gate.weight"),
                idx_d,
                idx_d,
                &mut rng,
                0.05,
            );
            w.add_vec(
                &format!("{pfx}.indexer_compressor_ape.weight"),
                &rng.vec(kpool * idx_d, 0.05),
            );
            w.add_vec(
                &format!("{pfx}.indexer_compressor_norm.weight"),
                &rng.norm_vec(idx_d),
            );
            w.add_mat_q8(
                &format!("{pfx}.indexer.attn_q_b.weight"),
                q_lora,
                idx_h * idx_d,
                &mut rng,
                0.05,
            );
            w.add_mat(
                &format!("{pfx}.indexer.proj.weight"),
                h,
                idx_h,
                &mut rng,
                0.05,
            );
        }

        w.add_vec(&format!("{pfx}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("{pfx}.post_ffw_norm.weight"), &rng.norm_vec(h));
        if !is_nextn && l == 0 {
            w.add_mat_q8(
                &format!("{pfx}.ffn_gate.weight"),
                h,
                dense_inter,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.05,
            );
        } else {
            w.add_mat(
                &format!("{pfx}.ffn_gate_inp.weight"),
                h,
                n_exp,
                &mut rng,
                0.1,
            );
            w.add_vec(
                &format!("{pfx}.exp_probs_b.bias"),
                &[0.30, 0.10, -0.10, -0.30],
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_routed_down.weight"),
                h,
                latent,
                &mut rng,
                0.04,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_routed_up.weight"),
                latent,
                h,
                &mut rng,
                0.04,
            );
            add_3d_q4k(
                &mut w,
                &format!("{pfx}.ffn_gate_exps.weight"),
                latent,
                d_ff_exp,
                n_exp,
                &mut rng,
                0.25,
            );
            add_3d_q4k(
                &mut w,
                &format!("{pfx}.ffn_up_exps.weight"),
                latent,
                d_ff_exp,
                n_exp,
                &mut rng,
                0.25,
            );
            add_3d_q4k(
                &mut w,
                &format!("{pfx}.ffn_down_exps.weight"),
                d_ff_exp,
                latent,
                n_exp,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_gate_shexp.weight"),
                h,
                shexp_inter,
                &mut rng,
                0.04,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_up_shexp.weight"),
                h,
                shexp_inter,
                &mut rng,
                0.04,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_down_shexp.weight"),
                shexp_inter,
                h,
                &mut rng,
                0.04,
            );
        }
    }
    w.open(tag)
}

#[test]
fn synthetic_hy4_flash_mla_swa_kpool_engram_latent_moe_parity() {
    let dev = gpu_device();
    let (_guard, gguf) = build_synthetic_hy4_flash_gguf("hy4_flash_parity", 7001);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Hy4Flash);
    assert_eq!(cfg.n_layers, 3);
    assert!(cfg.frontier.hy4.has_mtp);

    let cpu = CpuHy4FlashModel::from_gguf(&gguf, cfg.clone()).unwrap();
    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(model.has_mtp());

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 16);

    // Prefill 10 tokens (> top_k=8) to trigger pooled indexer + sparse attention + SWA + Engram + HC + LatentMoE.
    let prompt: Vec<u32> = vec![1, 5, 2, 9, 3, 12, 4, 7, 15, 6];
    kv.ensure_capacity(&dev, &mut seq, prompt.len() + 6)
        .unwrap();
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_prefill, _) = cpu.forward_sequence(&prompt);
    assert_logits_close("hy4 prefill", &gpu_prefill, &cpu_prefill, 2e-2);

    // Single-token decode step at pos=10.
    let next_tok = 8u32;
    model
        .forward_logits_gpu(&[next_tok], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let mut full = prompt.clone();
    full.push(next_tok);
    let (cpu_dec, mut cpu_h_nextn) = cpu.forward_sequence(&full);
    assert_logits_close("hy4 decode", &gpu_dec, &cpu_dec, 2e-2);

    // Multi-token verify_last_k (K=3) after decode.
    let ver_toks = vec![2u32, 11, 14];
    let gpu_ver = model
        .forward_verify_last_k(&ver_toks, &mut kv, &mut seq, full.len(), &mut scratch)
        .unwrap();
    let mut cpu_ver_argmax = Vec::new();
    for step in 0..ver_toks.len() {
        let mut p = full.clone();
        p.extend_from_slice(&ver_toks[..=step]);
        let (l, _) = cpu.forward_sequence(&p);
        cpu_ver_argmax.push(argmax(&l) as u32);
    }
    assert_eq!(gpu_ver, cpu_ver_argmax);

    // MTP NextN 2-step draft parity (following single decode step).
    kv.rollback(&mut seq, prompt.len());
    model
        .forward_logits_gpu(&[next_tok], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let mut mtp_kv_hist = Vec::new();
    let mut mtp_idx_hist = Vec::new();
    let mut draft_tok = 3u32;
    for mtp_pos in 0..2usize {
        let gpu_dt = model
            .forward_mtp_token_gpu(draft_tok, &mut kv, &mut seq, mtp_pos, &mut scratch)
            .unwrap();
        let (cpu_mtp_logits, next_h) = cpu
            .mtp_step(
                draft_tok,
                &cpu_h_nextn,
                mtp_pos,
                &mut mtp_kv_hist,
                &mut mtp_idx_hist,
            )
            .unwrap();
        let gpu_mtp_logits = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        // Allow minor Q8_1 activation rounding under native SPIR-V DP4A; argmax parity remains strict.
        assert_logits_close(
            &format!("hy4 mtp step {mtp_pos}"),
            &gpu_mtp_logits,
            &cpu_mtp_logits,
            3e-2,
        );
        assert_eq!(gpu_dt, argmax(&cpu_mtp_logits) as u32);
        cpu_h_nextn = next_h;
        draft_tok = gpu_dt;
    }
}

#[test]
fn synthetic_hy4_flash_tp2_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{ParallelMode, WireDType};
    use std::sync::Arc;

    let dev = gpu_device();
    let (_guard, gguf) = build_synthetic_hy4_flash_gguf("hy4_flash_tp2", 7002);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();

    // TP=1 baseline
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = cfg
        .kv_cache_config(&dev.profile, 64, KvDType::Q8_0)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scratch = ExecutionScratch::new(&dev, &cfg, 16);

    let prompt: Vec<u32> = vec![1, 4, 9, 2, 7, 13, 3, 6, 10, 5];
    let dec_tok = 11u32;
    let verify_toks = vec![2u32, 8, 12];
    ref_kv
        .ensure_capacity(&dev, &mut ref_seq, prompt.len() + 8)
        .unwrap();
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scratch)
        .unwrap();
    let ref_pre = ref_model.read_logits(&ref_scratch).unwrap()[..cfg.vocab_size].to_vec();
    ref_model
        .forward_logits_gpu(
            &[dec_tok],
            &mut ref_kv,
            &mut ref_seq,
            prompt.len(),
            &mut ref_scratch,
        )
        .unwrap();
    let ref_dec = ref_model.read_logits(&ref_scratch).unwrap()[..cfg.vocab_size].to_vec();
    let ref_mtp0 = ref_model
        .forward_mtp_token_gpu(4, &mut ref_kv, &mut ref_seq, 0, &mut ref_scratch)
        .unwrap();
    let ref_ver = ref_model
        .forward_verify_last_k(
            &verify_toks,
            &mut ref_kv,
            &mut ref_seq,
            prompt.len() + 1,
            &mut ref_scratch,
        )
        .unwrap();

    for wire in [WireDType::F32, WireDType::Bf16] {
        let tol = if wire == WireDType::F32 { 2e-2 } else { 5e-2 };
        let comms = create_inproc_world(2, wire);
        let tp_results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    let pr = &prompt;
                    let vt = &verify_toks;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let mut kv = PagedKvCache::new(
                            &d,
                            model
                                .config
                                .kv_cache_config_dist(
                                    &d.profile,
                                    64,
                                    KvDType::Q8_0,
                                    model.dist.as_ref(),
                                )
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &model.config, 16);
                        kv.ensure_capacity(&d, &mut seq, pr.len() + 8).unwrap();
                        model
                            .forward_logits_gpu(pr, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        model
                            .forward_logits_gpu(&[dec_tok], &mut kv, &mut seq, pr.len(), &mut scr)
                            .unwrap();
                        let dec =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        let mtp0 = model
                            .forward_mtp_token_gpu(4, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let ver = model
                            .forward_verify_last_k(vt, &mut kv, &mut seq, pr.len() + 1, &mut scr)
                            .unwrap();
                        (pre, dec, mtp0, ver)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        for (rank, (pre, dec, mtp0, ver)) in tp_results.iter().enumerate() {
            assert_logits_close(
                &format!("hy4 tp2 {wire:?} rank{rank} prefill"),
                pre,
                &ref_pre,
                tol,
            );
            assert_logits_close(
                &format!("hy4 tp2 {wire:?} rank{rank} decode"),
                dec,
                &ref_dec,
                tol,
            );
            assert_eq!(*mtp0, ref_mtp0);
            assert_eq!(ver, &ref_ver);
        }
    }
}

#[test]
fn heterogeneous_3node_pp_standard_transformer_matches_single_node() {
    use dubu_dist::{
        NodeCapability, ParallelMode, WireDType, inproc::create_inproc_world_with_capabilities,
    };

    let mut rng = Rng::new(7777);
    let n_layers = 4usize;
    let h = 32usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 8usize;
    let vocab = 32usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32("qwen3.block_count", n_layers as u32);
    w.add_u32("qwen3.embedding_length", h as u32);
    w.add_u32("qwen3.feed_forward_length", inter as u32);
    w.add_u32("qwen3.attention.head_count", n_heads as u32);
    w.add_u32("qwen3.attention.head_count_kv", n_kv_heads as u32);
    w.add_u32("qwen3.attention.key_length", head_dim as u32);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("qwen3.rope.freq_base", 1_000_000.0);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            n_heads * head_dim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            n_kv_heads * head_dim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            n_kv_heads * head_dim,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_q_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            n_heads * head_dim,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.ffn_gate.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_up.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_down.weight"), inter, h, &mut rng, 0.2);
    }
    let (_tmp, gguf) = w.open("hetero_std_pp3");

    let dev = gpu_device();
    let prompt = [1u32, 4, 9];
    let dec_tok = 7u32;

    let single = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default())
        .expect("load single");
    let mut s_kv = PagedKvCache::new(
        &dev,
        single
            .config
            .kv_cache_config(&dev.profile, 64, KvDType::F16)
            .unwrap(),
    )
    .unwrap();
    let mut s_seq = s_kv.new_sequence(&dev);
    let mut s_scr = ExecutionScratch::new(&dev, &single.config, 8);
    s_kv.ensure_capacity(&dev, &mut s_seq, prompt.len() + 4)
        .unwrap();
    single
        .forward_logits_gpu(&prompt, &mut s_kv, &mut s_seq, 0, &mut s_scr)
        .unwrap();
    let ref_pre = single.read_logits(&s_scr).unwrap()[..vocab].to_vec();
    single
        .forward_logits_gpu(&[dec_tok], &mut s_kv, &mut s_seq, prompt.len(), &mut s_scr)
        .unwrap();
    let ref_dec = single.read_logits(&s_scr).unwrap()[..vocab].to_vec();

    let caps = vec![
        NodeCapability {
            node_name: "mac-ultra".into(),
            device_name: "Apple M5 Ultra".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 128 << 30,
            bandwidth_gbs: 800.0,
            compute_tflops: 120.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "linux-halo".into(),
            device_name: "AMD Strix Halo".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 64 << 30,
            bandwidth_gbs: 256.0,
            compute_tflops: 59.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "win-client".into(),
            device_name: "Qualcomm Adreno X2".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 32 << 30,
            bandwidth_gbs: 228.0,
            compute_tflops: 18.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
    ];

    for (wire, tol) in [(WireDType::F32, 1e-3f32), (WireDType::Bf16, 1.5e-1f32)] {
        let comms = create_inproc_world_with_capabilities(3, wire, caps.clone());
        let results: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let comm: std::sync::Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    let pr = &prompt;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::Auto, None)),
                        )
                        .unwrap();
                        let dist = model.dist.as_ref().expect("dist active");
                        assert_eq!(dist.mode, ParallelMode::PipelineParallel);
                        let plan = dist.hetero_plan.as_ref().expect("hetero plan");
                        assert_eq!(plan.counts.len(), 3);
                        assert_eq!(plan.counts.iter().sum::<usize>(), n_layers);
                        assert!(
                            plan.counts.iter().any(|&c| c != plan.counts[0]),
                            "expected unequal layer split for hetero cluster, got {:?}",
                            plan.counts
                        );

                        let mut kv = PagedKvCache::new(
                            &d,
                            model
                                .config
                                .kv_cache_config_dist(
                                    &d.profile,
                                    64,
                                    KvDType::F16,
                                    model.dist.as_ref(),
                                )
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &model.config, 8);
                        kv.ensure_capacity(&d, &mut seq, pr.len() + 4).unwrap();
                        model
                            .forward_logits_gpu(pr, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre = model.read_logits(&scr).unwrap()[..vocab].to_vec();
                        model
                            .forward_logits_gpu(&[dec_tok], &mut kv, &mut seq, pr.len(), &mut scr)
                            .unwrap();
                        let dec = model.read_logits(&scr).unwrap()[..vocab].to_vec();
                        (pre, dec)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let (last_pre, last_dec) = &results[2];
        assert_logits_close(
            &format!("hetero 3-node PP {wire:?} prefill"),
            last_pre,
            &ref_pre,
            tol,
        );
        assert_logits_close(
            &format!("hetero 3-node PP {wire:?} decode"),
            last_dec,
            &ref_dec,
            tol,
        );
    }
}

#[test]
fn synthetic_standard_tp2_and_batched_decode_parity() {
    use dubu_dist::{ParallelMode, WireDType, inproc::create_inproc_world};

    let mut rng = Rng::new(9021);
    let n_layers = 2usize;
    let h = 32usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 8usize;
    let vocab = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32("qwen3.block_count", n_layers as u32);
    w.add_u32("qwen3.embedding_length", h as u32);
    w.add_u32("qwen3.feed_forward_length", inter as u32);
    w.add_u32("qwen3.attention.head_count", n_heads as u32);
    w.add_u32("qwen3.attention.head_count_kv", n_kv_heads as u32);
    w.add_u32("qwen3.attention.key_length", head_dim as u32);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("qwen3.rope.freq_base", 1_000_000.0);

    // Tied embeddings (`output.weight` omitted) exercises vocab_sharded row slicing on tied models.
    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, q_dim, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_k.weight"), h, kv_dim, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_v.weight"), h, kv_dim, &mut rng, 0.2);
        w.add_vec(&format!("blk.{l}.attn_q.bias"), &rng.vec(q_dim, 0.05));
        w.add_vec(&format!("blk.{l}.attn_k.bias"), &rng.vec(kv_dim, 0.05));
        w.add_vec(&format!("blk.{l}.attn_v.bias"), &rng.vec(kv_dim, 0.05));
        w.add_vec(
            &format!("blk.{l}.attn_q_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            q_dim,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.ffn_gate.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_up.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_down.weight"), inter, h, &mut rng, 0.2);
    }
    let (_tmp, gguf) = w.open("std_tp2_batch");
    let dev = gpu_device();

    let run_seq_and_batch = |model: &TransformerModel, d: &UmaDevice| {
        let mut kv = PagedKvCache::new(
            d,
            model
                .config
                .kv_cache_config_dist(&d.profile, 64, KvDType::F16, model.dist.as_ref())
                .unwrap(),
        )
        .unwrap();
        let mut scr = ExecutionScratch::new(d, &model.config, 8);
        let mut seq = kv.new_sequence(d);
        let prompt = [1u32, 4, 9];
        kv.ensure_capacity(d, &mut seq, prompt.len() + 8).unwrap();
        model
            .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
            .unwrap();
        let pre_logits = model.read_logits(&scr).unwrap()[..vocab].to_vec();
        let mut seq_toks = Vec::new();
        let mut tok = model.argmax_next_token(&scr).unwrap();
        seq_toks.push(tok);
        for step in 0..3 {
            model
                .forward_logits_gpu(&[tok], &mut kv, &mut seq, prompt.len() + step, &mut scr)
                .unwrap();
            tok = model.argmax_next_token(&scr).unwrap();
            seq_toks.push(tok);
        }
        kv.free_sequence(&mut seq);

        // Batched decode parity (B = 4, varying prompt lengths).
        let batch_prompts: [&[u32]; 4] = [&[1, 2], &[3, 4, 5], &[6, 7, 8, 9], &[10]];
        let mut b_seqs: Vec<_> = (0..4).map(|_| kv.new_sequence(d)).collect();
        let mut b_toks = Vec::with_capacity(4);
        for (i, bp) in batch_prompts.iter().enumerate() {
            kv.ensure_capacity(d, &mut b_seqs[i], bp.len() + 4).unwrap();
            model
                .forward_logits_gpu(bp, &mut kv, &mut b_seqs[i], 0, &mut scr)
                .unwrap();
            b_toks.push(model.argmax_next_token(&scr).unwrap());
        }
        let mut step1_refs: Vec<&mut _> = b_seqs.iter_mut().collect();
        let b_step1 = model
            .forward_decode_batch_gpu(&b_toks, &mut kv, &mut step1_refs, &mut scr)
            .unwrap();
        let mut step2_refs: Vec<&mut _> = b_seqs.iter_mut().collect();
        let b_step2 = model
            .forward_decode_batch_gpu(&b_step1, &mut kv, &mut step2_refs, &mut scr)
            .unwrap();
        for s in &mut b_seqs {
            kv.free_sequence(s);
        }
        (pre_logits, seq_toks, b_toks, b_step1, b_step2)
    };

    let single = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default())
        .expect("load single");
    let (ref_pre, ref_seq_toks, ref_b0, ref_b1, ref_b2) = run_seq_and_batch(&single, &dev);

    for (wire, tol) in [(WireDType::F32, 1e-4f32), (WireDType::Bf16, 1e-1f32)] {
        let comms = create_inproc_world(2, wire);
        let results: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: std::sync::Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let dist = model.dist.as_ref().expect("dist active");
                        assert_eq!(dist.mode, ParallelMode::TensorParallel);
                        assert!(dist.vocab_sharded);
                        run_seq_and_batch(&model, &d)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (r, (pre, seq_toks, b0, b1, b2)) in results.iter().enumerate() {
            assert_logits_close(
                &format!("standard TP=2 {wire:?} rank={r} prefill"),
                pre,
                &ref_pre,
                tol,
            );
            assert_eq!(
                seq_toks, &ref_seq_toks,
                "standard TP=2 {wire:?} rank={r} seq decode tokens mismatch"
            );
            assert_eq!(
                b0, &ref_b0,
                "standard TP=2 {wire:?} rank={r} batch init tokens mismatch"
            );
            assert_eq!(
                b1, &ref_b1,
                "standard TP=2 {wire:?} rank={r} batch step1 mismatch"
            );
            assert_eq!(
                b2, &ref_b2,
                "standard TP=2 {wire:?} rank={r} batch step2 mismatch"
            );
        }
    }
}

#[test]
fn inkling2_flat_config_gguf_and_hf_and_q4h_reject() {
    let mut rng = Rng::new(4101);
    let h = 32usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2");
    w.add_u32("inkling2.block_count", n_layers as u32);
    w.add_u32("inkling2.embedding_length", h as u32);
    w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_count", n_experts as u32);
    w.add_u32("inkling2.expert_used_count", 2);
    w.add_u32("inkling2.attention.head_count", nh as u32);
    w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2.attention.key_length", hd as u32);
    w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2.sliding_window_pattern", &[true, false]);
    w.add_u32("inkling2.attention.sliding_window", 4);
    w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2.attn_res.block_size", 2);
    w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    w.add_f32("inkling2.activation.situ_beta", 4.0);
    w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    w.add_f32("inkling2.expert_gating_scale", 8.0);
    w.add_u32("inkling2.vocab_size", emb_rows as u32);
    w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2.final_logit_softcapping", 30.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.2);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.2);
    w.add_vec("token_embd_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l == 0;
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.15,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.15),
            );
        }
        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.15));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.15,
        );
    }

    let (_guard, mut gguf) = w.open("inkling2_flat_cfg");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Inkling2);
    assert_eq!(cfg.frontier.inkling2.n_passes, 1);
    assert_eq!(cfg.frontier.inkling2.core_start, 0);
    assert_eq!(cfg.frontier.inkling2.core_end, 0);
    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    assert_eq!(cfg.frontier.inkling2.shortconv_kernel, 4);
    assert!((cfg.frontier.inkling2.situ_beta - 4.0).abs() < 1e-6);
    assert!((cfg.frontier.inkling2.situ_linear_beta - 25.0).abs() < 1e-6);
    assert!((cfg.frontier.expert_weights_scale - 8.0).abs() < 1e-6);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);
    assert!((cfg.frontier.final_logit_softcap - 30.0).abs() < 1e-6);

    // Check Unsloth / alternate alias keys too.
    let kv = &mut gguf.metadata.kv;
    kv.remove("inkling2.attn_res.block_size");
    kv.remove("inkling2.attention.relative_length");
    kv.remove("inkling2.shortconv.l_cache");
    kv.remove("inkling2.activation.situ_beta");
    kv.remove("inkling2.activation.situ_linear_beta");
    kv.insert(
        "inkling2.attention_residual.block_size".into(),
        dubu_gguf::GgufValue::U32(6),
    );
    kv.insert("inkling2.d_rel".into(), dubu_gguf::GgufValue::U32(16));
    kv.insert(
        "inkling2.shortconv_kernel".into(),
        dubu_gguf::GgufValue::U32(4),
    );
    kv.insert(
        "inkling2.mlp_gate_softcap".into(),
        dubu_gguf::GgufValue::F32(4.0),
    );
    kv.insert(
        "inkling2.mlp_up_softcap".into(),
        dubu_gguf::GgufValue::F32(25.0),
    );
    let cfg_alias = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg_alias.arch, ModelArch::Inkling2);
    assert_eq!(cfg_alias.frontier.inkling2.attn_res_block_size, 6);
    assert_eq!(cfg_alias.frontier.inkling2.n_rel, 16);
    assert_eq!(cfg_alias.frontier.inkling2.shortconv_kernel, 4);
    assert!((cfg_alias.frontier.inkling2.situ_beta - 4.0).abs() < 1e-6);
    assert!((cfg_alias.frontier.inkling2.situ_linear_beta - 25.0).abs() < 1e-6);

    // Check HF config.json parsing for Inkling 2 Small.
    let hf_dir = std::env::temp_dir().join(format!("inkling2_hf_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&hf_dir).unwrap();
    let local_ids: Vec<usize> = (0..48).filter(|l| l % 6 != 5).collect();
    let hf_json = serde_json::json!({
        "architectures": ["Inkling2ForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2",
            "num_hidden_layers": 48,
            "hidden_size": 4608,
            "intermediate_size": 2304,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": local_ids,
            "n_layers_per_attn_res_block": 6,
            "d_rel": 16,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058
        }
    });
    std::fs::write(hf_dir.join("config.json"), hf_json.to_string()).unwrap();
    let hf_cfg = ModelConfig::from_hf_dir(&hf_dir).unwrap();
    let _ = std::fs::remove_dir_all(&hf_dir);
    assert_eq!(hf_cfg.arch, ModelArch::Inkling2);
    assert_eq!(hf_cfg.n_layers, 48);
    assert_eq!(hf_cfg.hidden_size, 4608);
    assert_eq!(hf_cfg.expert_intermediate_size, 2304);
    assert_eq!(hf_cfg.n_experts, 384);
    assert_eq!(hf_cfg.n_experts_used, 8);
    assert_eq!(hf_cfg.n_heads, 48);
    assert_eq!(hf_cfg.n_kv_heads, 8);
    assert_eq!(hf_cfg.head_dim, 128);
    assert_eq!(
        hf_cfg
            .frontier
            .sliding_window_pattern
            .iter()
            .filter(|&&b| b)
            .count(),
        40
    );
    assert_eq!(hf_cfg.frontier.inkling2.attn_res_block_size, 6);
    assert_eq!(hf_cfg.frontier.inkling2.n_rel, 16);
    assert_eq!(hf_cfg.frontier.inkling2.rel_extent, 1024);
    assert_eq!(hf_cfg.frontier.inkling2.shortconv_kernel, 4);
    assert_eq!(hf_cfg.frontier.inkling2.vocab_unpadded, 200058);

    // Check Q4H KV cache rejection on Inkling2 runtime.
    let kv_cfg_q4h = cfg
        .kv_cache_config(&gpu_device().profile, 32, KvDType::Q4H)
        .unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let mut kv_q4h = PagedKvCache::new(&dev, kv_cfg_q4h).unwrap();
    let mut seq = kv_q4h.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 4);
    let err = gpu
        .forward_logits_gpu(&[1u32, 2], &mut kv_q4h, &mut seq, 0, &mut scratch)
        .unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("Q4H") && msg.contains("Q8_0"),
        "expected Q4H rejection mentioning Q8_0, got: {msg}"
    );
}

#[test]
fn synthetic_inkling2_flat_tp2_pp2_and_verify_last_k_parity() {
    use dubu_dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use std::sync::Arc;

    let mut rng = Rng::new(4102);
    let h = 32usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 4usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2");
    w.add_u32("inkling2.block_count", n_layers as u32);
    w.add_u32("inkling2.embedding_length", h as u32);
    w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_count", n_experts as u32);
    w.add_u32("inkling2.expert_used_count", 2);
    w.add_u32("inkling2.attention.head_count", nh as u32);
    w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2.attention.key_length", hd as u32);
    w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array(
        "inkling2.sliding_window_pattern",
        &[true, true, false, true],
    );
    w.add_u32("inkling2.attention.sliding_window", 4);
    w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2.attn_res.block_size", 2);
    w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    w.add_f32("inkling2.activation.situ_beta", 4.0);
    w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    w.add_f32("inkling2.expert_gating_scale", 8.0);
    w.add_u32("inkling2.vocab_size", emb_rows as u32);
    w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2.final_logit_softcapping", 25.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.2);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.2);
    w.add_vec("token_embd_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l != 2;
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );

        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
            if l > 0 {
                w.add_vec(&format!("blk.{l}.attn_res_query.weight"), &rng.vec(h, 0.2));
            }
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.18,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.18,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.2),
            );
        }

        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.2));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &rng.vec(n_experts, 0.05),
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.ffn_gate_up_exps.scale"),
            &[0.9, 1.1, 0.85, 1.15],
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.ffn_down_exps.scale"),
            &[1.05, 0.95, 1.1, 0.9],
        );
    }

    let (_guard, gguf) = w.open("inkling2_flat_tp_pp");
    let dev = gpu_device();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 16);

    let prompt = [1u32, 3, 2, 4, 5];
    let step_tok = [6u32];
    let verify_toks = [7u32, 8, 9];

    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_prefill = ref_model.read_logits(&ref_scr).unwrap()[..vocab_unpadded].to_vec();
    ref_model
        .forward_logits_gpu(
            &step_tok,
            &mut ref_kv,
            &mut ref_seq,
            prompt.len(),
            &mut ref_scr,
        )
        .unwrap();
    let ref_decode = ref_model.read_logits(&ref_scr).unwrap()[..vocab_unpadded].to_vec();
    let ref_verify: Vec<u32> = ref_model
        .forward_verify_last_k(
            &verify_toks,
            &mut ref_kv,
            &mut ref_seq,
            prompt.len() + 1,
            &mut ref_scr,
        )
        .unwrap();
    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    for wire in [WireDType::F32, WireDType::Bf16] {
        let comms = create_inproc_world(2, wire);
        let tp_res = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn CommBackend> = comms[r].clone();
                    let dev_r = dev.clone();
                    let gguf_r = &gguf;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            dev_r.clone(),
                            gguf_r,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let kv_cfg = model
                            .config
                            .kv_cache_config_dist(
                                &dev_r.profile,
                                32,
                                KvDType::F16,
                                model.dist.as_ref(),
                            )
                            .unwrap();
                        let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                        let mut seq = kv.new_sequence(&dev_r);
                        let mut scr = ExecutionScratch::new(&dev_r, &model.config, 16);

                        model
                            .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                        model
                            .forward_logits_gpu(
                                &step_tok,
                                &mut kv,
                                &mut seq,
                                prompt.len(),
                                &mut scr,
                            )
                            .unwrap();
                        let dec = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                        let ver: Vec<u32> = model
                            .forward_verify_last_k(
                                &verify_toks,
                                &mut kv,
                                &mut seq,
                                prompt.len() + 1,
                                &mut scr,
                            )
                            .unwrap();
                        (pre, dec, ver)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        let tol = match wire {
            WireDType::F32 => 1e-2,
            WireDType::Bf16 => 5e-2,
        };
        for (rank, (pre, dec, ver)) in tp_res.iter().enumerate() {
            assert_logits_close(
                &format!("inkling2 TP=2 {wire:?} rank{rank} prefill"),
                pre,
                &ref_prefill,
                tol,
            );
            assert_logits_close(
                &format!("inkling2 TP=2 {wire:?} rank{rank} decode"),
                dec,
                &ref_decode,
                tol,
            );
            assert_eq!(argmax(pre), argmax(&ref_prefill));
            assert_eq!(argmax(dec), argmax(&ref_decode));
            assert_eq!(ver, &ref_verify, "inkling2 TP=2 {wire:?} rank{rank} verify");
        }
    }

    // PP=2 across multi-block DepthBank boundaries (layers 0..2 on rank 0, 2..4 on rank 1).
    let comms = create_inproc_world(2, WireDType::F32);
    let pp_res = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let dev_r = dev.clone();
                let gguf_r = &gguf;
                s.spawn(move || {
                    let model = TransformerModel::from_gguf_dist(
                        dev_r.clone(),
                        gguf_r,
                        &LoadOptions::default(),
                        Some((comm, ParallelMode::PipelineParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::F16, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 16);

                    model
                        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    let pre = if r == 1 {
                        Some(model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec())
                    } else {
                        None
                    };
                    model
                        .forward_logits_gpu(&step_tok, &mut kv, &mut seq, prompt.len(), &mut scr)
                        .unwrap();
                    let dec = if r == 1 {
                        Some(model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec())
                    } else {
                        None
                    };
                    (pre, dec)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let pp_pre = pp_res[1].0.as_ref().unwrap();
    let pp_dec = pp_res[1].1.as_ref().unwrap();
    assert_logits_close("inkling2 PP=2 rank1 prefill", pp_pre, &ref_prefill, 1e-2);
    assert_logits_close("inkling2 PP=2 rank1 decode", pp_dec, &ref_decode, 1e-2);
    assert_eq!(argmax(pp_pre), argmax(&ref_prefill));
    assert_eq!(argmax(pp_dec), argmax(&ref_decode));
}

#[test]
fn synthetic_inkling2_uma_shard_tp2_mixed_precision_parity() {
    use dubu_core::{
        DType, DubuShardWriter, quantize_q8_0_row, quantize_u2_i8_with_imatrix,
        quantize_u3_sliced_with_imatrix, quantize_uprog24, repack_q8_0_multi_bytes,
    };
    use dubu_dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use std::sync::Arc;

    let mut rng = Rng::new(4103);
    let h = 64usize;
    let emb_rows = 64usize;
    let vocab_unpadded = 50usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 128usize;

    let mut cfg_w = GgufBuilder::new();
    cfg_w.add_str("general.architecture", "inkling2");
    cfg_w.add_u32("inkling2.block_count", n_layers as u32);
    cfg_w.add_u32("inkling2.embedding_length", h as u32);
    cfg_w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    cfg_w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    cfg_w.add_u32("inkling2.expert_count", n_experts as u32);
    cfg_w.add_u32("inkling2.expert_used_count", 2);
    cfg_w.add_u32("inkling2.attention.head_count", nh as u32);
    cfg_w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    cfg_w.add_u32("inkling2.attention.key_length", hd as u32);
    cfg_w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_w.add_bool_array("inkling2.sliding_window_pattern", &[true, false]);
    cfg_w.add_u32("inkling2.attention.sliding_window", 4);
    cfg_w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    cfg_w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    cfg_w.add_u32("inkling2.attn_res.block_size", 2);
    cfg_w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    cfg_w.add_f32("inkling2.activation.situ_beta", 4.0);
    cfg_w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    cfg_w.add_f32("inkling2.expert_gating_scale", 8.0);
    cfg_w.add_u32("inkling2.vocab_size", emb_rows as u32);
    cfg_w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    cfg_w.add_f32("inkling2.final_logit_softcapping", 30.0);
    cfg_w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.01);
    cfg_w.add_mat("output.weight", h, emb_rows, &mut rng, 0.01);
    cfg_w.add_vec("output_norm.weight", &vec![1.0f32; h]);
    let (_cfg_guard, cfg_gguf) = cfg_w.open("inkling2_shard_cfg");
    let cfg = ModelConfig::from_gguf(&cfg_gguf).unwrap();
    let meta_json = serde_json::json!({ "config": cfg });

    let slice_cols = |w: &[f32], rows: usize, total_cols: usize, c0: usize, c_len: usize| {
        let mut out = Vec::with_capacity(rows * c_len);
        for r in 0..rows {
            out.extend_from_slice(&w[r * total_cols + c0..r * total_cols + c0 + c_len]);
        }
        out
    };
    let add_encoded = |writer: &mut DubuShardWriter,
                       name: &str,
                       rows: usize,
                       cols: usize,
                       w: &[f32],
                       dt: DType,
                       axis: Option<u8>| match dt {
        DType::Q8_0 => {
            let mut raw = Vec::new();
            for r in 0..rows {
                raw.extend_from_slice(&quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap());
            }
            let packed = repack_q8_0_multi_bytes(&[(&raw, rows)], cols, false).unwrap();
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rows,
                    axis,
                    &[
                        ("qs", bytemuck::cast_slice(&packed.qs)),
                        ("scales", bytemuck::cast_slice(&packed.scales)),
                    ],
                )
                .unwrap();
        }
        DType::F32 => {
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rows,
                    axis,
                    &[("data", bytemuck::cast_slice(w))],
                )
                .unwrap();
        }
        other => panic!("unexpected test 2D dtype {other:?}"),
    };
    let write_2d = |writers: &mut [DubuShardWriter],
                    name: &str,
                    rows: usize,
                    cols: usize,
                    w: &[f32],
                    dt: DType,
                    axis: Option<u8>| {
        let tp = writers.len();
        for (rank, wr) in writers.iter_mut().enumerate() {
            match axis {
                None => add_encoded(wr, name, rows, cols, w, dt, None),
                Some(0) => {
                    let sr = rows / tp;
                    let r0 = rank * sr;
                    add_encoded(
                        wr,
                        name,
                        sr,
                        cols,
                        &w[r0 * cols..(r0 + sr) * cols],
                        dt,
                        Some(0),
                    );
                }
                Some(1) => {
                    let sc = cols / tp;
                    let c0 = rank * sc;
                    let sub = slice_cols(w, rows, cols, c0, sc);
                    add_encoded(wr, name, rows, sc, &sub, dt, Some(1));
                }
                _ => unreachable!(),
            }
        }
    };
    let write_1d_rep = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
        for wr in writers.iter_mut() {
            wr.add_tensor(
                name,
                DType::F32,
                vec![v.len()],
                v.len(),
                None,
                &[("data", bytemuck::cast_slice(v))],
            )
            .unwrap();
        }
    };
    let write_1d_sharded = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
        let tp = writers.len();
        let sl = v.len() / tp;
        for (rank, wr) in writers.iter_mut().enumerate() {
            wr.add_tensor(
                name,
                DType::F32,
                vec![sl],
                sl,
                if tp > 1 { Some(0) } else { None },
                &[("data", bytemuck::cast_slice(&v[rank * sl..(rank + 1) * sl]))],
            )
            .unwrap();
        }
    };

    let pid = std::process::id();
    let p_tp1 = std::env::temp_dir().join(format!("uma_ik2_tp1_{pid}.dubu-shard"));
    let p_r0 = std::env::temp_dir().join(format!("uma_ik2_r0_{pid}.dubu-shard"));
    let p_r1 = std::env::temp_dir().join(format!("uma_ik2_r1_{pid}.dubu-shard"));

    let mut tp1_w = vec![
        DubuShardWriter::create(
            &p_tp1,
            "inkling2",
            0,
            1,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
    ];
    let mut tp2_w = vec![
        DubuShardWriter::create(
            &p_r0,
            "inkling2",
            0,
            2,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
        DubuShardWriter::create(
            &p_r1,
            "inkling2",
            1,
            2,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
    ];

    let tok_emb = rng.vec(emb_rows * h, 0.2);
    let out_w = rng.vec(emb_rows * h, 0.2);
    let tok_norm = rng.norm_vec(h);
    let out_norm = rng.norm_vec(h);
    let out_res = rng.vec(h, 0.2);
    for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
        let axis0 = if writers.len() > 1 { Some(0) } else { None };
        write_2d(
            writers,
            "token_embd.weight",
            emb_rows,
            h,
            &tok_emb,
            DType::Q8_0,
            axis0,
        );
        write_2d(
            writers,
            "output.weight",
            emb_rows,
            h,
            &out_w,
            DType::Q8_0,
            axis0,
        );
        write_1d_rep(writers, "token_embd_norm.weight", &tok_norm);
        write_1d_rep(writers, "output_norm.weight", &out_norm);
        write_1d_rep(writers, "output_res_query.weight", &out_res);
    }

    for l in 0..n_layers {
        let is_swa = l == 0;
        let wq = rng.vec(nh * hd * h, 0.15);
        let wk = rng.vec(nkv * hd * h, 0.15);
        let wv = rng.vec(nkv * hd * h, 0.15);
        let wo = rng.vec(h * nh * hd, 0.15);
        let wgate = rng.vec(nh * hd * h, 0.15);
        let wsink = rng.vec(nh * h, 0.15);
        let wrel = rng.vec(nh * n_rel * h, 0.15);
        let rel_bias = rng.vec(n_rel * (rel_extent - 1), 0.15);
        let k_conv_w = rng.vec(k_conv * nkv * hd, 0.15);
        let v_conv_w = rng.vec(k_conv * nkv * hd, 0.15);
        let attn_pc = rng.vec(k_conv * h, 0.15);
        let ffn_pc = rng.vec(k_conv * h, 0.15);
        let attn_norm = if is_swa { Some(rng.norm_vec(h)) } else { None };
        let q_inp = if !is_swa { Some(rng.norm_vec(h)) } else { None };
        let k_inp = if !is_swa { Some(rng.norm_vec(h)) } else { None };
        let v_inp = if !is_swa { Some(rng.norm_vec(h)) } else { None };
        let k_cproj = if !is_swa {
            Some(rng.vec(nkv * k_conv * h, 0.15))
        } else {
            None
        };
        let v_cproj = if !is_swa {
            Some(rng.vec(nkv * k_conv * h, 0.15))
        } else {
            None
        };
        let attn_res = if !is_swa {
            Some(rng.vec(3 * h, 0.2))
        } else {
            None
        };
        let ffn_res = rng.vec(h, 0.2);
        let ffn_norm = rng.norm_vec(h);
        let router = rng.vec(n_experts * h, 0.15);
        let bias = rng.vec(n_experts, 0.05);
        let ge = rng.vec(n_experts * e_inter * h, 0.15);
        let ue = rng.vec(n_experts * e_inter * h, 0.15);
        let de = rng.vec(n_experts * h * e_inter, 0.15);

        let (gu_dt, dn_dt) = if l == 0 {
            (DType::U3_SLICED, DType::U_PROG24)
        } else {
            (DType::U2_I8, DType::U3_SLICED)
        };

        for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
            let tp = writers.len();
            let a0 = if tp > 1 { Some(0) } else { None };
            let a1 = if tp > 1 { Some(1) } else { None };
            write_2d(
                writers,
                &format!("blk.{l}.attn_q.weight"),
                nh * hd,
                h,
                &wq,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_k.weight"),
                nkv * hd,
                h,
                &wk,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_v.weight"),
                nkv * hd,
                h,
                &wv,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_output.weight"),
                h,
                nh * hd,
                &wo,
                DType::Q8_0,
                a1,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_gate.weight"),
                nh * hd,
                h,
                &wgate,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_sink_proj.weight"),
                nh,
                h,
                &wsink,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_rel.weight"),
                nh * n_rel,
                h,
                &wrel,
                DType::Q8_0,
                a0,
            );
            write_1d_rep(writers, &format!("blk.{l}.attn_rel_bias.weight"), &rel_bias);
            write_1d_sharded(writers, &format!("blk.{l}.attn_k_conv.weight"), &k_conv_w);
            write_1d_sharded(writers, &format!("blk.{l}.attn_v_conv.weight"), &v_conv_w);
            write_1d_rep(writers, &format!("blk.{l}.attn_post_conv.weight"), &attn_pc);
            write_1d_rep(writers, &format!("blk.{l}.ffn_post_conv.weight"), &ffn_pc);
            if let Some(v) = &attn_norm {
                write_1d_rep(writers, &format!("blk.{l}.attn_norm.weight"), v);
            }
            if let Some(v) = &q_inp {
                write_1d_rep(writers, &format!("blk.{l}.attn_q_inp_norm.weight"), v);
            }
            if let Some(v) = &k_inp {
                write_1d_rep(writers, &format!("blk.{l}.attn_k_inp_norm.weight"), v);
            }
            if let Some(v) = &v_inp {
                write_1d_rep(writers, &format!("blk.{l}.attn_v_inp_norm.weight"), v);
            }
            if let Some(m) = &k_cproj {
                write_2d(
                    writers,
                    &format!("blk.{l}.attn_k_conv_proj.weight"),
                    nkv * k_conv,
                    h,
                    m,
                    DType::Q8_0,
                    a0,
                );
            }
            if let Some(m) = &v_cproj {
                write_2d(
                    writers,
                    &format!("blk.{l}.attn_v_conv_proj.weight"),
                    nkv * k_conv,
                    h,
                    m,
                    DType::Q8_0,
                    a0,
                );
            }
            if let Some(v) = &attn_res {
                write_1d_rep(writers, &format!("blk.{l}.attn_res_query.weight"), v);
            }
            write_1d_rep(writers, &format!("blk.{l}.ffn_res_query.weight"), &ffn_res);
            write_1d_rep(writers, &format!("blk.{l}.ffn_norm.weight"), &ffn_norm);
            write_2d(
                writers,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                n_experts,
                h,
                &router,
                DType::F32,
                None,
            );
            write_1d_rep(writers, &format!("blk.{l}.exp_probs_b.bias"), &bias);

            for (tname, erows, ecols, data, axis, dt) in [
                (
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    e_inter,
                    h,
                    &ge,
                    0u8,
                    gu_dt,
                ),
                (
                    format!("blk.{l}.ffn_up_exps.weight"),
                    e_inter,
                    h,
                    &ue,
                    0u8,
                    gu_dt,
                ),
                (
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    e_inter,
                    &de,
                    1u8,
                    dn_dt,
                ),
            ] {
                for (rank, wr) in writers.iter_mut().enumerate() {
                    let (sr, sc) = if axis == 0 {
                        (erows / tp, ecols)
                    } else {
                        (erows, ecols / tp)
                    };
                    let mut p0 = Vec::new();
                    let mut p1 = Vec::new();
                    let mut p2 = Vec::new();
                    let mut padded = 0;
                    for e in 0..n_experts {
                        let eslice = &data[e * erows * ecols..(e + 1) * erows * ecols];
                        let sub = if axis == 0 {
                            let r0 = rank * sr;
                            eslice[r0 * sc..(r0 + sr) * sc].to_vec()
                        } else {
                            let c0 = rank * sc;
                            slice_cols(eslice, sr, ecols, c0, sc)
                        };
                        match dt {
                            DType::U_PROG24 => {
                                let rep = quantize_uprog24(&sub, sr, sc).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_hi));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_lo));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                            DType::U3_SLICED => {
                                let rep =
                                    quantize_u3_sliced_with_imatrix(&sub, sr, sc, None).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_b2));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_b1));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                            DType::U2_I8 => {
                                let rep = quantize_u2_i8_with_imatrix(&sub, sr, sc, None).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_b2));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                            other => panic!("unexpected expert test dtype {other:?}"),
                        }
                    }
                    let ax = if tp > 1 { Some(axis) } else { None };
                    match dt {
                        DType::U_PROG24 => {
                            wr.add_tensor(
                                &tname,
                                dt,
                                vec![n_experts, sr, sc],
                                padded,
                                ax,
                                &[("plane_hi", &p0), ("plane_lo", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        }
                        DType::U3_SLICED => {
                            wr.add_tensor(
                                &tname,
                                dt,
                                vec![n_experts, sr, sc],
                                padded,
                                ax,
                                &[("plane_b2", &p0), ("plane_b1", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        }
                        DType::U2_I8 => {
                            wr.add_tensor(
                                &tname,
                                dt,
                                vec![n_experts, sr, sc],
                                padded,
                                ax,
                                &[("plane_b2", &p0), ("scales", &p1)],
                            )
                            .unwrap();
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
    }

    for wr in tp1_w.into_iter().chain(tp2_w) {
        wr.finish().unwrap();
    }

    let dev = gpu_device();
    let s1 = dubu_core::DubuShardFile::open(&p_tp1).unwrap();
    let m1 = TransformerModel::from_uma_shard_dist(dev.clone(), &s1, &LoadOptions::default(), None)
        .unwrap();
    let kv_cfg1 = m1
        .config
        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q8_0, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, kv_cfg1).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &m1.config, 8);
    m1.forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv1, &mut seq1, 0, &mut scr1)
        .unwrap();
    m1.forward_logits_gpu(&[6], &mut kv1, &mut seq1, 5, &mut scr1)
        .unwrap();
    let tp1_logits = m1.read_logits(&scr1).unwrap()[..vocab_unpadded].to_vec();
    let tp1_top = m1.argmax_next_token(&scr1).unwrap();

    for wire in [WireDType::F32, WireDType::Bf16] {
        let comms = create_inproc_world(2, wire);
        let paths = [&p_r0, &p_r1];
        let results: Vec<(Vec<f32>, u32)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn CommBackend> = comms[r].clone();
                    let shard_path = paths[r];
                    let dev_r = dev.clone();
                    s.spawn(move || {
                        let sh = dubu_core::DubuShardFile::open(shard_path).unwrap();
                        let model = TransformerModel::from_uma_shard_dist(
                            dev_r.clone(),
                            &sh,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let kv_cfg = model
                            .config
                            .kv_cache_config_dist(
                                &dev_r.profile,
                                32,
                                KvDType::Q8_0,
                                model.dist.as_ref(),
                            )
                            .unwrap();
                        let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                        let mut seq = kv.new_sequence(&dev_r);
                        let mut scr = ExecutionScratch::new(&dev_r, &model.config, 8);
                        model
                            .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let _ = model.argmax_next_token(&scr).unwrap();
                        model
                            .forward_logits_gpu(&[6], &mut kv, &mut seq, 5, &mut scr)
                            .unwrap();
                        let logits = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                        let top = model.argmax_next_token(&scr).unwrap();
                        (logits, top)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        assert_logits_close(
            "inkling2 shard tp2 r0 vs r1",
            &results[0].0,
            &results[1].0,
            1e-4,
        );
        assert_eq!(results[0].1, results[1].1);

        let dot: f32 = tp1_logits
            .iter()
            .zip(results[0].0.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let n1: f32 = tp1_logits.iter().map(|&a| a * a).sum::<f32>().sqrt();
        let n2: f32 = results[0].0.iter().map(|&b| b * b).sum::<f32>().sqrt();
        let cos = if n1 > 0.0 && n2 > 0.0 {
            dot / (n1 * n2)
        } else {
            1.0
        };
        assert!(
            cos > 0.99,
            "inkling2 shard TP=2 {wire:?} vs TP=1 cosine {cos} too low (tp1_top={tp1_top}, tp2_top={})",
            results[0].1
        );
    }

    let _ = std::fs::remove_file(&p_tp1);
    let _ = std::fs::remove_file(&p_r0);
    let _ = std::fs::remove_file(&p_r1);
}

fn build_synthetic_ernie55_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let n_layers = 3usize; // L0 dense+HCA, L1 MoE+HCA, L2 MoE+MLA-DSA
    let h = 64usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let o_groups = 2usize;
    let o_lora = 32usize;
    let q_lora = 32usize;
    let kv_lora = 64usize;
    let rot_dim = 32usize;
    let mla_qk_nope = 32usize;
    let mla_qk_head = mla_qk_nope + rot_dim;
    let mla_v = 32usize;
    let hca_hd = 64usize;
    let ratio = 4usize;
    let swa = 4usize;
    let hc = 4usize;
    let hc_mix_dim = (2 + hc) * hc;
    let idx_nh = 2usize;
    let idx_dim = 64usize;
    let idx_topk = 4usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let moe_lat = 64usize;
    let moe_inter = 64usize;
    let vocab = 32usize;

    let mut b = GgufBuilder::new();
    b.add_str("general.architecture", "ernie5_5");
    b.add_str("general.name", "ernie55-synthetic");
    b.add_u32("ernie5_5.block_count", n_layers as u32);
    b.add_u32("ernie5_5.embedding_length", h as u32);
    b.add_u32("ernie5_5.feed_forward_length", inter as u32);
    b.add_u32("ernie5_5.expert_feed_forward_length", moe_inter as u32);
    b.add_u32(
        "ernie5_5.expert_shared_feed_forward_length",
        moe_inter as u32,
    );
    b.add_u32("ernie5_5.expert_latent_length", moe_lat as u32);
    b.add_u32("ernie5_5.expert_shared_count", 1);
    b.add_u32("ernie5_5.leading_dense_block_count", 1);
    b.add_u32("ernie5_5.attention.head_count", n_heads as u32);
    b.add_u32("ernie5_5.attention.head_count_kv", 1);
    b.add_u32("ernie5_5.attention.key_length", (kv_lora + rot_dim) as u32);
    b.add_u32("ernie5_5.attention.value_length", kv_lora as u32);
    b.add_u32("ernie5_5.attention.key_length_swa", hca_hd as u32);
    b.add_u32("ernie5_5.attention.key_length_mla", mla_qk_head as u32);
    b.add_u32("ernie5_5.attention.value_length_mla", mla_v as u32);
    b.add_u32("ernie5_5.attention.q_lora_rank", q_lora as u32);
    b.add_u32("ernie5_5.attention.kv_lora_rank", kv_lora as u32);
    b.add_u32("ernie5_5.attention.output_group_count", o_groups as u32);
    b.add_u32("ernie5_5.attention.output_lora_rank", o_lora as u32);
    b.add_u32("ernie5_5.attention.sliding_window", swa as u32);
    b.add_i32_array(
        "ernie5_5.attention.compress_ratios",
        &[ratio as i32, ratio as i32, 0],
    );
    b.add_f32("ernie5_5.attention.compress_rope_freq_base", 160_000.0);
    b.add_u32("ernie5_5.attention.indexer.head_count", idx_nh as u32);
    b.add_u32("ernie5_5.attention.indexer.key_length", idx_dim as u32);
    b.add_u32("ernie5_5.attention.indexer.top_k", idx_topk as u32);
    b.add_u32("ernie5_5.rope.dimension_count", rot_dim as u32);
    b.add_f32("ernie5_5.rope.freq_base", 8_000_000.0);
    b.add_f32("ernie5_5.rope.scaling.factor", 4.0);
    b.add_u32("ernie5_5.rope.scaling.original_context_length", 128);
    b.add_u32("ernie5_5.hyper_connection.count", hc as u32);
    b.add_u32("ernie5_5.hyper_connection.sinkhorn_iterations", 10);
    b.add_f32("ernie5_5.hyper_connection.epsilon", 1e-6);
    b.add_f32("ernie5_5.activation.situ_beta", 4.0);
    b.add_f32("ernie5_5.activation.situ_linear_beta", 25.0);
    b.add_u32("ernie5_5.context_length", 64);
    b.add_u32("ernie5_5.vocab_size", vocab as u32);
    b.add_u32("ernie5_5.expert_count", n_exp as u32);
    b.add_u32("ernie5_5.expert_used_count", k_used as u32);
    b.add_f32("ernie5_5.attention.layer_norm_rms_epsilon", 1e-6);
    b.add_f32_array(
        "ernie5_5.logit_multimax",
        &[-2.0, 2.0, -5.0, 5.0, 0.2, -0.1, 0.05, -0.02],
    );

    b.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("output_norm.weight", &rng.norm_vec(h));
    b.add_mat("output.weight", h, vocab, &mut rng, 0.2);
    b.add_mat("output_hc_fn.weight", hc * h, hc, &mut rng, 0.1);
    b.add_vec("output_hc_base.weight", &rng.vec(hc, 0.1));
    b.add_vec("output_hc_scale.weight", &[0.2]);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        b.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
        b.add_mat(
            &format!("{p}.hc_attn_fn.weight"),
            hc * h,
            hc_mix_dim,
            &mut rng,
            0.1,
        );
        b.add_vec(
            &format!("{p}.hc_attn_base.weight"),
            &rng.vec(hc_mix_dim, 0.1),
        );
        b.add_vec(&format!("{p}.hc_attn_scale.weight"), &[0.1, 0.1, 0.1]);
        b.add_mat(
            &format!("{p}.hc_ffn_fn.weight"),
            hc * h,
            hc_mix_dim,
            &mut rng,
            0.1,
        );
        b.add_vec(
            &format!("{p}.hc_ffn_base.weight"),
            &rng.vec(hc_mix_dim, 0.1),
        );
        b.add_vec(&format!("{p}.hc_ffn_scale.weight"), &[0.1, 0.1, 0.1]);
        b.add_vec(&format!("{p}.attn_sinks.weight"), &rng.vec(n_heads, 0.2));
        b.add_mat(
            &format!("{p}.attn_vha.weight"),
            n_heads,
            n_heads,
            &mut rng,
            0.15,
        );
        b.add_mat(&format!("{p}.attn_q_a.weight"), h, q_lora, &mut rng, 0.15);
        b.add_vec(&format!("{p}.attn_q_a_norm.weight"), &rng.norm_vec(q_lora));

        if l < 2 {
            b.add_mat(
                &format!("{p}.attn_q_b.weight"),
                q_lora,
                n_heads * hca_hd,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_gate.weight"),
                q_lora,
                o_groups * o_lora,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.attn_kv.weight"), h, hca_hd, &mut rng, 0.15);
            b.add_vec(&format!("{p}.attn_kv_a_norm.weight"), &rng.norm_vec(hca_hd));
            b.add_3d(
                &format!("{p}.attn_output_a.weight"),
                (n_heads * hca_hd) / o_groups,
                o_lora,
                o_groups,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_output_b.weight"),
                o_groups * o_lora,
                h,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_compressor_kv.weight"),
                h,
                hca_hd,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.attn_compressor_gate.weight"),
                h,
                hca_hd,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.attn_compressor_ape.weight"),
                &rng.vec(ratio * hca_hd, 0.1),
            );
            b.add_vec(
                &format!("{p}.attn_compressor_norm.weight"),
                &rng.norm_vec(hca_hd),
            );
        } else {
            b.add_mat(
                &format!("{p}.attn_q_b.weight"),
                q_lora,
                n_heads * mla_qk_head,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_gate.weight"),
                q_lora,
                n_heads * mla_v,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.attn_kv_a_mqa.weight"),
                h,
                kv_lora + rot_dim,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.attn_kv_a_norm.weight"),
                &rng.norm_vec(kv_lora),
            );
            b.add_3d(
                &format!("{p}.attn_k_b.weight"),
                mla_qk_nope,
                kv_lora,
                n_heads,
                &mut rng,
                0.1,
            );
            b.add_3d(
                &format!("{p}.attn_v_b.weight"),
                kv_lora,
                mla_v,
                n_heads,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * mla_v,
                h,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            b.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.1));
            b.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                q_lora,
                idx_nh * idx_dim,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.2,
            );
        }

        if l == 0 {
            b.add_mat(&format!("{p}.ffn_gate.weight"), h, inter, &mut rng, 0.12);
            b.add_mat(&format!("{p}.ffn_up.weight"), h, inter, &mut rng, 0.12);
            b.add_mat(&format!("{p}.ffn_down.weight"), inter, h, &mut rng, 0.12);
        } else {
            b.add_mat(
                &format!("{p}.ffn_gate_inp.weight"),
                h,
                2 * n_exp,
                &mut rng,
                0.25,
            );
            b.add_vec(&format!("{p}.exp_probs_b.bias"), &rng.vec(n_exp, 0.05));
            b.add_vec(&format!("{p}.exp_scale.weight"), &rng.norm_vec(n_exp));
            b.add_mat(
                &format!("{p}.ffn_routed_down.weight"),
                h,
                moe_lat,
                &mut rng,
                0.12,
            );
            b.add_vec(
                &format!("{p}.ffn_routed_norm.weight"),
                &rng.norm_vec(moe_lat),
            );
            b.add_mat(
                &format!("{p}.ffn_routed_up.weight"),
                moe_lat,
                h,
                &mut rng,
                0.12,
            );
            b.add_3d(
                &format!("{p}.ffn_gate_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
                0.1,
            );
            b.add_3d(
                &format!("{p}.ffn_up_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
                0.1,
            );
            b.add_3d(
                &format!("{p}.ffn_down_exps.weight"),
                moe_inter,
                moe_lat,
                n_exp,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.ffn_gate_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                moe_inter,
                h,
                &mut rng,
                0.1,
            );
        }
    }
    b.open(tag)
}

#[test]
fn ernie55_synthetic_cpu_gpu_parity() {
    let (_tmp, gguf) = build_synthetic_ernie55_gguf("ernie55_parity", 20261214);
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Ernie55);

    let cpu_w = super::ernie55::cpu_load_ernie55_weights(&gguf, &cfg).unwrap();
    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 32, KvDType::F16, None)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scr = ExecutionScratch::new(&dev, &cfg, 16);
    let mut cpu_kv = super::ernie55::Ernie55CpuKvCache::default();

    let prompt = [1u32, 3, 5, 7, 9, 11];
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
        .unwrap();
    let gpu_p = model.read_logits(&scr).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_p = super::ernie55::cpu_forward_ernie55(&cfg, &cpu_w, &prompt, &mut cpu_kv);
    assert_logits_close("ernie55 prefill", &gpu_p, &cpu_p, 5e-3);

    for (idx, tok) in [2u32, 4, 6].into_iter().enumerate() {
        let pos = prompt.len() + idx;
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, pos, &mut scr)
            .unwrap();
        let gpu_d = model.read_logits(&scr).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_d = super::ernie55::cpu_forward_ernie55(&cfg, &cpu_w, &[tok], &mut cpu_kv);
        assert_logits_close(&format!("ernie55 decode pos={pos}"), &gpu_d, &cpu_d, 5e-3);
    }
}

#[test]
fn ernie55_tp2_inproc_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{ParallelMode, WireDType};
    use std::sync::Arc;

    let (_tmp, gguf) = build_synthetic_ernie55_gguf("ernie55_tp2", 90909);
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let cfg = ref_model.config.clone();
    let mut ref_kv = PagedKvCache::new(
        &dev,
        cfg.kv_cache_config_dist(&dev.profile, 32, KvDType::F16, None)
            .unwrap(),
    )
    .unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &cfg, 16);
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_pre = ref_model.read_logits(&ref_scr).unwrap()[..cfg.vocab_size].to_vec();
    ref_model
        .forward_logits_gpu(&[9], &mut ref_kv, &mut ref_seq, prompt.len(), &mut ref_scr)
        .unwrap();
    let ref_dec = ref_model.read_logits(&ref_scr).unwrap()[..cfg.vocab_size].to_vec();

    // TP-sharded GGUF `token_embd.weight` is converted to BF16 during loading (`weights.rs`),
    // so TP=2 vs TP=1 F32 carries ~1 BF16 ULP (~3e-3..7e-3 after MultiMax), while rank0 == rank1.
    for wire in [WireDType::F32, WireDType::Bf16] {
        let tol = if wire == WireDType::F32 { 1.5e-2 } else { 3e-2 };
        let comms = create_inproc_world(2, wire);
        let tp_results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    let pr = &prompt;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let mut kv = PagedKvCache::new(
                            &d,
                            model
                                .config
                                .kv_cache_config_dist(
                                    &d.profile,
                                    32,
                                    KvDType::F16,
                                    model.dist.as_ref(),
                                )
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &model.config, 16);
                        model
                            .forward_logits_gpu(pr, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        model
                            .forward_logits_gpu(&[9], &mut kv, &mut seq, pr.len(), &mut scr)
                            .unwrap();
                        let dec =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        (pre, dec)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_logits_close(
            &format!("ernie55 tp2 {wire:?} r0 vs r1 pre"),
            &tp_results[0].0,
            &tp_results[1].0,
            1e-4,
        );
        assert_logits_close(
            &format!("ernie55 tp2 {wire:?} r0 vs r1 dec"),
            &tp_results[0].1,
            &tp_results[1].1,
            1e-4,
        );
        assert_eq!(argmax(&tp_results[0].0), argmax(&ref_pre));
        assert_eq!(argmax(&tp_results[0].1), argmax(&ref_dec));
        for (rank, (pre, dec)) in tp_results.iter().enumerate() {
            assert_logits_close(
                &format!("ernie55 tp2 {wire:?} r{rank} pre"),
                pre,
                &ref_pre,
                tol,
            );
            assert_logits_close(
                &format!("ernie55 tp2 {wire:?} r{rank} dec"),
                dec,
                &ref_dec,
                tol,
            );
        }
    }
}

#[test]
fn ernie55_gguf_config_and_kv_sizing() {
    let (_tmp, gguf) = build_synthetic_ernie55_gguf("ernie55_cfg", 12345);
    let mut cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Ernie55);
    assert_eq!(cfg.frontier.ernie55.compress_ratios, vec![4, 4, 0]);
    assert_eq!(cfg.frontier.sliding_window_pattern, vec![true, true, false]);
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 1024, KvDType::F16, None)
        .unwrap();
    assert_eq!(kv_cfg.layer_specs.len(), 3);
    assert!(
        kv_cfg
            .layer_specs
            .iter()
            .all(|l| l.kv_tied_k_v && l.n_kv_heads == 1 && l.head_dim == 96)
    );
    assert_eq!(kv_cfg.layer_specs[0].window_size, 4);
    assert_eq!(kv_cfg.layer_specs[2].window_size, 0);
    cfg.truncate_layers(2);
    assert_eq!(cfg.frontier.ernie55.compress_ratios.len(), 2);
}

#[test]
fn host_spilled_moe_active_expert_gather_matches_gpu_resident() {
    use super::PackedMoeProj;
    use dubu_core::{
        quantize_q8_0_row, quantize_u3_sliced, quantize_uprog24, repack_q8_0_multi_bytes,
    };

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let n_exp = 8usize;
    let in_dim = 256usize;
    let d_ff = 256usize;
    let k_used = 2usize;

    let cfg = ModelConfig {
        arch: ModelArch::Qwen4,
        n_layers: 1,
        hidden_size: in_dim,
        intermediate_size: d_ff,
        expert_intermediate_size: d_ff,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        vocab_size: 256,
        max_context_len: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_neox: true,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: n_exp,
        n_experts_used: k_used,
        frontier: Default::default(),
    };

    let mut rng = Rng::new(777);
    let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.12);
    let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.12);
    let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.12);

    let make_uprog = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let mut phi = Vec::new();
        let mut plo = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_uprog24(&src[e * rpe * c..(e + 1) * rpe * c], rpe, c).unwrap();
            padded = rep.padded_rows;
            phi.extend_from_slice(&rep.plane_hi);
            plo.extend_from_slice(&rep.plane_lo);
            psc.extend_from_slice(&rep.scales);
        }
        let b_hi: Vec<u8> = bytemuck::cast_slice(&phi).to_vec();
        let b_lo: Vec<u8> = bytemuck::cast_slice(&plo).to_vec();
        let b_sc: Vec<u8> = bytemuck::cast_slice(&psc).to_vec();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(super::HostSpilledMoeProj {
                layout: super::HostMoeLayout::UProg24,
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
                planes: vec![b_hi, b_lo, b_sc],
            }))
        } else {
            PackedMoeProj::UProg24 {
                plane_hi: dev.create_u32_from_bytes(&b_hi),
                plane_lo: dev.create_u32_from_bytes(&b_lo),
                scales: dev.create_u32_from_bytes(&b_sc),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
            }
        }
    };

    let make_u3_sliced = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let mut pb2 = Vec::new();
        let mut pb1 = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_u3_sliced(&src[e * rpe * c..(e + 1) * rpe * c], rpe, c).unwrap();
            padded = rep.padded_rows;
            pb2.extend_from_slice(&rep.plane_b2);
            pb1.extend_from_slice(&rep.plane_b1);
            psc.extend_from_slice(&rep.scales);
        }
        let b2: Vec<u8> = bytemuck::cast_slice(&pb2).to_vec();
        let b1: Vec<u8> = bytemuck::cast_slice(&pb1).to_vec();
        let sc: Vec<u8> = bytemuck::cast_slice(&psc).to_vec();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(super::HostSpilledMoeProj {
                layout: super::HostMoeLayout::U3Sliced,
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
                planes: vec![b2, b1, sc],
            }))
        } else {
            PackedMoeProj::U3Sliced {
                plane_b2: dev.create_u32_from_bytes(&b2),
                plane_b1: dev.create_u32_from_bytes(&b1),
                scales: dev.create_u32_from_bytes(&sc),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
            }
        }
    };

    let make_q8 = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let total_rows = n_exp * rpe;
        let mut raw_q8 = Vec::new();
        for r in 0..total_rows {
            raw_q8.extend_from_slice(&quantize_q8_0_row(&src[r * c..(r + 1) * c]).unwrap());
        }
        let rep = repack_q8_0_multi_bytes(&[(&raw_q8, total_rows)], c, false).unwrap();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(super::HostSpilledMoeProj {
                layout: super::HostMoeLayout::Q8_0SoA {
                    qs_row_stride_u32: rep.qs_row_stride_u32,
                    scales_per_row_u32: rep.scales_per_row_u32,
                },
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: rpe,
                planes: vec![rep.qs, rep.scales],
            }))
        } else {
            PackedMoeProj::Q8_0SoA {
                qs: dev.create_u32_from_bytes(&rep.qs),
                scales: dev.create_u32_from_bytes(&rep.scales),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                qs_row_stride_u32: rep.qs_row_stride_u32,
                scales_per_row_u32: rep.scales_per_row_u32,
            }
        }
    };

    let make_f32 = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let bytes: Vec<u8> = bytemuck::cast_slice(src).to_vec();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(super::HostSpilledMoeProj {
                layout: super::HostMoeLayout::F32,
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: rpe,
                planes: vec![bytes],
            }))
        } else {
            PackedMoeProj::F32 {
                buf: dev.create_u32_from_bytes(&bytes),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
            }
        }
    };

    for batch in [1usize, 2usize] {
        let x_host = rng.vec(batch * in_dim, 0.2);
        let x_gpu = dev.create_f32(&x_host);
        let mut scratch = ExecutionScratch::new(&dev, &cfg, batch);
        let mut top_idx = Vec::with_capacity(batch * k_used);
        let mut top_w = Vec::with_capacity(batch * k_used);
        for t in 0..batch {
            top_idx.push(((t * 3 + 1) % n_exp) as u32);
            top_idx.push(((t * 3 + 5) % n_exp) as u32);
            top_w.push(0.65);
            top_w.push(0.35);
        }
        scratch.q4_moe_top_idx = dev.create_u32(&top_idx);
        scratch.q4_moe_top_w = dev.create_f32(&top_w);

        let run_case = |g: &PackedMoeProj,
                        u: &PackedMoeProj,
                        d: &PackedMoeProj,
                        sc: &mut ExecutionScratch|
         -> Vec<f32> {
            let out = dev.empty_f32(batch * in_dim);
            super::gpu_forward_packed_moe_exec(
                &dev, g, u, d, &x_gpu, &out, batch, in_dim, d_ff, k_used, 0, // SwiGLU
                0.0, 0.0, sc,
            )
            .unwrap();
            dev.read_f32(&out).unwrap()
        };

        // 1. All-3 spilled for UProg24, Q8_0SoA, U3Sliced, F32
        let all_spilled_trios = [
            (
                "UProg24",
                (
                    make_uprog(&gate_f32, d_ff, in_dim, false),
                    make_uprog(&up_f32, d_ff, in_dim, false),
                    make_uprog(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_uprog(&gate_f32, d_ff, in_dim, true),
                    make_uprog(&up_f32, d_ff, in_dim, true),
                    make_uprog(&down_f32, in_dim, d_ff, true),
                ),
            ),
            (
                "Q8_0SoA",
                (
                    make_q8(&gate_f32, d_ff, in_dim, false),
                    make_q8(&up_f32, d_ff, in_dim, false),
                    make_q8(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_q8(&gate_f32, d_ff, in_dim, true),
                    make_q8(&up_f32, d_ff, in_dim, true),
                    make_q8(&down_f32, in_dim, d_ff, true),
                ),
            ),
            (
                "U3Sliced",
                (
                    make_u3_sliced(&gate_f32, d_ff, in_dim, false),
                    make_u3_sliced(&up_f32, d_ff, in_dim, false),
                    make_u3_sliced(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_u3_sliced(&gate_f32, d_ff, in_dim, true),
                    make_u3_sliced(&up_f32, d_ff, in_dim, true),
                    make_u3_sliced(&down_f32, in_dim, d_ff, true),
                ),
            ),
            (
                "F32",
                (
                    make_f32(&gate_f32, d_ff, in_dim, false),
                    make_f32(&up_f32, d_ff, in_dim, false),
                    make_f32(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_f32(&gate_f32, d_ff, in_dim, true),
                    make_f32(&up_f32, d_ff, in_dim, true),
                    make_f32(&down_f32, in_dim, d_ff, true),
                ),
            ),
        ];

        for (label, (gg, gu, gd), (hg, hu, hd)) in &all_spilled_trios {
            assert_eq!(hg.byte_size(), 0);
            assert!(hg.logical_bytes() > 0);
            let y_gpu = run_case(gg, gu, gd, &mut scratch);
            let y_host = run_case(hg, hu, hd, &mut scratch);
            let max_err = y_gpu
                .iter()
                .zip(y_host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "{label} batch={batch} MoE HostSpilled parity error: {max_err}"
            );
        }

        // 2. Partial boundary spill: gate GPU-resident, up & down HostSpilled
        let (partial_g, partial_u, partial_d) = (
            make_uprog(&gate_f32, d_ff, in_dim, false),
            make_uprog(&up_f32, d_ff, in_dim, true),
            make_uprog(&down_f32, in_dim, d_ff, true),
        );
        let y_gpu = &all_spilled_trios[0].1;
        let ref_uprog = run_case(&y_gpu.0, &y_gpu.1, &y_gpu.2, &mut scratch);
        let got_partial = run_case(&partial_g, &partial_u, &partial_d, &mut scratch);
        let max_err = ref_uprog
            .iter()
            .zip(got_partial.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "partial boundary spill UProg24 batch={batch} parity error: {max_err}"
        );
    }
}

fn build_synthetic_nemochonk_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let n_layers = 3usize; // L0: GDP+Dense, L1: GDP+None, L2: MQA+DSA+LatentMoE(MXFP4)
    let h = 64usize;
    let dense_inter = 64usize;
    let n_heads = 4usize;
    let head_dim = 64usize;
    let ssm_nh = 4usize;
    let ssm_dk = 128usize;
    let ssm_dv = 64usize;
    let ssm_r = 3usize;
    let conv_k = 4usize;
    let hc = 3usize;
    let idx_nh = 2usize;
    let idx_dim = 32usize;
    let idx_topk = 4usize;
    let n_exp = 8usize;
    let k_used = 2usize;
    let moe_lat = 64usize;
    let moe_inter = 64usize;
    let vocab = 32usize;

    let mut b = GgufBuilder::new();
    b.add_str("general.architecture", "nemochonk");
    b.add_str("general.name", "nemochonk-synthetic");
    b.add_u32("nemochonk.block_count", n_layers as u32);
    b.add_u32("nemochonk.embedding_length", h as u32);
    b.add_u32_array("nemochonk.feed_forward_length", &[dense_inter as u32, 0, 0]);
    b.add_u32_array(
        "nemochonk.expert_feed_forward_length",
        &[0, 0, moe_inter as u32],
    );
    b.add_u32("nemochonk.moe_latent_size", moe_lat as u32);
    b.add_u32("nemochonk.expert_shared_count", 1);
    b.add_u32("nemochonk.expert_count", n_exp as u32);
    b.add_u32("nemochonk.expert_used_count", k_used as u32);
    b.add_u32("nemochonk.expert_gating_func", 2);
    b.add_f32("nemochonk.expert_weights_scale", 3.16);
    b.add_bool("nemochonk.expert_weights_norm", true);
    b.add_str("nemochonk.router_bias_space", "score");
    b.add_u32("nemochonk.attention.head_count", n_heads as u32);
    b.add_u32_array("nemochonk.attention.head_count_kv", &[0, 0, 1]);
    b.add_u32("nemochonk.attention.key_length", head_dim as u32);
    b.add_u32("nemochonk.attention.value_length", head_dim as u32);
    b.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    b.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    b.add_u32("nemochonk.attention.indexer.head_count", idx_nh as u32);
    b.add_u32("nemochonk.attention.indexer.key_length", idx_dim as u32);
    b.add_u32("nemochonk.attention.indexer.top_k", idx_topk as u32);
    b.add_u32("nemochonk.ssm.conv_kernel", conv_k as u32);
    b.add_u32("nemochonk.ssm.state_size", ssm_dk as u32);
    b.add_u32("nemochonk.ssm.group_count", ssm_nh as u32);
    b.add_u32("nemochonk.ssm.time_step_rank", ssm_nh as u32);
    b.add_u32("nemochonk.ssm.inner_size", (ssm_nh * ssm_dv) as u32);
    b.add_f32("nemochonk.ssm.decay_min", -2.0);
    b.add_u32("nemochonk.hyper_connection.count", hc as u32);
    b.add_u32("nemochonk.context_length", 64);

    b.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("output_norm.weight", &rng.norm_vec(h));
    b.add_mat("output.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("hc_head_read.weight", &[0.4, 0.35, 0.25]);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        b.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        b.add_vec(&format!("{p}.hc_attn_read.weight"), &[0.5, 0.3, 0.2]);
        b.add_vec(&format!("{p}.hc_attn_write.weight"), &[0.6, 0.2, 0.2]);
        b.add_mat(&format!("{p}.hc_attn_mix.weight"), hc, hc, &mut rng, 0.25);

        if l < 2 {
            let d_tot = ssm_nh * ssm_dk;
            let v_tot = ssm_nh * ssm_dv;
            let channels = ssm_nh * (ssm_dk + ssm_r * (ssm_dk + ssm_dv));
            b.add_mat(&format!("{p}.attn_q.weight"), h, d_tot, &mut rng, 0.12);
            b.add_mat(
                &format!("{p}.attn_k.weight"),
                h,
                ssm_r * d_tot,
                &mut rng,
                0.12,
            );
            b.add_mat(
                &format!("{p}.attn_v.weight"),
                h,
                ssm_r * v_tot,
                &mut rng,
                0.12,
            );
            b.add_mat(&format!("{p}.attn_gate.weight"), h, v_tot, &mut rng, 0.12);
            b.add_mat(&format!("{p}.attn_output.weight"), v_tot, h, &mut rng, 0.12);
            b.add_mat(
                &format!("{p}.ssm_conv1d.weight"),
                conv_k,
                channels,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.ssm_alpha.weight"), h, ssm_nh, &mut rng, 0.15);
            b.add_mat(
                &format!("{p}.ssm_beta.weight"),
                h,
                ssm_r * ssm_nh,
                &mut rng,
                0.15,
            );
            let ssm_a_vals: Vec<f32> = (0..ssm_nh).map(|i| -0.4 - i as f32 * 0.1).collect();
            b.add_vec(&format!("{p}.ssm_a.weight"), &ssm_a_vals);
            b.add_vec(&format!("{p}.ssm_dt.bias"), &rng.vec(ssm_nh, 0.2));
            b.add_vec(&format!("{p}.ssm_norm.weight"), &rng.norm_vec(v_tot));
        } else {
            b.add_mat(
                &format!("{p}.attn_q.weight"),
                h,
                n_heads * head_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.attn_k.weight"), h, head_dim, &mut rng, 0.15);
            b.add_mat(&format!("{p}.attn_v.weight"), h, head_dim, &mut rng, 0.15);
            b.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * head_dim,
                h,
                &mut rng,
                0.15,
            );
            b.add_vec(&format!("{p}.indexer.q_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.indexer.q_norm.bias"), &rng.vec(h, 0.05));
            b.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            b.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.05));
            b.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                h,
                idx_nh * idx_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.15,
            );
        }

        if l == 0 {
            b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            b.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            b.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            b.add_mat(
                &format!("{p}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.15,
            );
        } else if l == 2 {
            b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            b.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            b.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            b.add_vec(&format!("{p}.hc_moe_read.weight"), &[0.45, 0.35, 0.2]);
            b.add_vec(&format!("{p}.ffn_pre_exp_norm.weight"), &rng.norm_vec(h));
            b.add_mat(&format!("{p}.ffn_gate_inp.weight"), h, n_exp, &mut rng, 0.2);
            b.add_vec(&format!("{p}.exp_probs_b.bias"), &rng.vec(n_exp, 0.1));
            b.add_mat(
                &format!("{p}.ffn_latent_down.weight"),
                h,
                moe_lat,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_latent_up.weight"),
                moe_lat,
                h,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.ffn_routed_norm.weight"),
                &rng.norm_vec(moe_lat),
            );
            b.add_3d_mxfp4(
                &format!("{p}.ffn_up_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
            );
            b.add_3d_mxfp4(
                &format!("{p}.ffn_down_exps.weight"),
                moe_inter,
                moe_lat,
                n_exp,
                &mut rng,
            );
            b.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                moe_inter,
                h,
                &mut rng,
                0.15,
            );
        }
    }

    b.open(tag)
}

#[test]
fn nemochonk_synthetic_cpu_gpu_parity() {
    let (_tmp, gguf) = build_synthetic_nemochonk_gguf("nemochonk_parity", 20261218);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::NemoChonk);
    assert_eq!(cfg.frontier.nemochonk.is_gdp, vec![true, true, false]);
    assert_eq!(cfg.frontier.nemochonk.ssm_r_steps, 3);

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 64, KvDType::Q8_0, None)
        .unwrap();
    assert_eq!(kv_cfg.layer_specs.len(), 3);
    assert!(kv_cfg.layer_specs[0].is_recurrent);
    assert!(kv_cfg.layer_specs[1].is_recurrent);
    assert!(!kv_cfg.layer_specs[2].is_recurrent);
    assert_eq!(kv_cfg.layer_specs[2].n_kv_heads, 1);
    assert_eq!(kv_cfg.layer_specs[2].indexer_k_dim, 32);

    let model = TransformerModel::from_gguf(
        dev,
        &gguf,
        &LoadOptions {
            repack_soa: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut kv = PagedKvCache::new(&model.dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&model.dev);
    let mut scratch = ExecutionScratch::new(&model.dev, &cfg, 16);

    let cpu_w = crate::arch::nemochonk::cpu_load_nemochonk_weights(&gguf, &cfg).unwrap();
    let mut cpu_st = crate::arch::nemochonk::CpuNemoChonkState::default();

    // Prefill 6 tokens (> indexer_top_k = 4) to exercise both sparse DSA top-k and chunked/step GDP.
    let prompt = [1u32, 3, 5, 7, 11, 13];
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill =
        crate::arch::nemochonk::cpu_forward_nemochonk(&cfg, &cpu_w, &prompt, &mut cpu_st);
    let cpu_last = &cpu_prefill[(prompt.len() - 1) * cfg.vocab_size..];
    assert_logits_close("nemochonk prefill", &gpu_prefill, cpu_last, 1e-2);

    // Two sequential decode steps.
    for (step, &tok) in [4u32, 9u32].iter().enumerate() {
        let pos = prompt.len() + step;
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, pos, &mut scratch)
            .unwrap();
        let gpu_d = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_d =
            crate::arch::nemochonk::cpu_forward_nemochonk(&cfg, &cpu_w, &[tok], &mut cpu_st);
        assert_logits_close(
            &format!("nemochonk decode step {step}"),
            &gpu_d,
            &cpu_d,
            1e-2,
        );
    }
}

#[test]
fn nemochonk_forward_allocates_multiple_kv_blocks_without_pre_ensure_capacity() {
    let (_tmp, gguf) = build_synthetic_nemochonk_gguf("nemochonk_multiblk", 20261219);
    let mut cfg = ModelConfig::from_gguf(&gguf).unwrap();
    // Exercise dense flash attention (total_kv <= indexer_top_k) across >1 KV block (block_size=16).
    cfg.frontier.nemochonk.indexer_top_k = 32;

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 64, KvDType::F16, None)
        .unwrap();
    assert_eq!(kv_cfg.block_size, 16);

    let model = TransformerModel::from_gguf(
        dev,
        &gguf,
        &LoadOptions {
            repack_soa: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut kv = PagedKvCache::new(&model.dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&model.dev);
    assert_eq!(seq.block_table.len(), 0);
    assert_eq!(seq.seq_len, 0);
    let mut scratch = ExecutionScratch::new(&model.dev, &cfg, 32);

    let cpu_w = crate::arch::nemochonk::cpu_load_nemochonk_weights(&gguf, &cfg).unwrap();
    let mut cpu_st = crate::arch::nemochonk::CpuNemoChonkState::default();

    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 5 + 1) % 31 + 1).collect();
    // Explicitly skip pre-calling `kv.ensure_capacity` — `gpu_forward_nemochonk_core` must allocate.
    crate::arch::nemochonk::gpu_forward_nemochonk_into_scratch_dist(
        &model.dev,
        &cfg,
        match &model.weights.variant {
            crate::weights::ModelWeightsVariant::NemoChonk(w) => w,
            _ => unreachable!(),
        },
        &model.weights.token_embd,
        &model.weights.output_norm,
        model
            .weights
            .output
            .as_ref()
            .unwrap_or(&model.weights.token_embd),
        &prompt,
        &mut kv,
        &mut seq,
        0,
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(seq.seq_len, prompt.len());
    assert_eq!(seq.block_table.len(), 2);

    let gpu_prefill = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill =
        crate::arch::nemochonk::cpu_forward_nemochonk(&cfg, &cpu_w, &prompt, &mut cpu_st);
    let cpu_last = &cpu_prefill[(prompt.len() - 1) * cfg.vocab_size..];
    assert_logits_close(
        "nemochonk multi-block prefill",
        &gpu_prefill,
        cpu_last,
        1e-2,
    );
}
