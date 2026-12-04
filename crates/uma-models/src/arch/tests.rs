use std::path::PathBuf;

use uma_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
use uma_kernels::{BackendPreference, UmaDevice};
use uma_kv::{KvDType, PagedKvCache};

use super::deepseek41::CpuDeepSeekV41Model;
use super::gemma4::CpuGemma4Model;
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

#[test]
fn synthetic_qwen4_hybrid_deltanet_qsa_hc_ple_moe_mtp_parity() {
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

    let (_guard, gguf) = w.open("qwen4");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Qwen4);

    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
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
        .forward_mtp_logits_gpu(
            next_tok,
            &hc_state,
            &mut kv,
            &mut seq,
            prompt.len(),
            &mut scratch,
        )
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&prompt, Some(next_tok));
    assert_logits_close("qwen4 mtp", &gpu_mtp, &cpu_mtp.unwrap(), 5e-2);

    // Next-token decode parity on a fresh sequence: prefill [1, 2, 3] then step [4]
    let mut seq2 = kv.new_sequence(&dev);
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq2, 0, &mut scratch)
        .unwrap();
    gpu.forward_logits_gpu(&[4u32], &mut kv, &mut seq2, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_dec, _) = cpu.forward_with_mtp(&[1, 2, 3, 4], None);
    assert_logits_close("qwen4 decode", &gpu_dec, &cpu_dec, 5e-2);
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
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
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
}

#[test]
fn synthetic_deepseek41_mhc_csa2_mla_engram_moe_parity() {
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
    w.add_u32_array("deepseek41.ple.layers", &[0]);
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
    w.add_mat("per_layer_tok_embd.weight", p_dim, p_vocab, &mut rng, 0.2);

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
            w.add_mat(
                "blk.0.engram_kv.weight",
                p_heads * p_dim,
                (hc + 1) * h,
                &mut rng,
                0.15,
            );
            w.add_vec("blk.0.engram_gate.weight", &rng.norm_vec(hc * h));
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

    let (_guard, gguf) = w.open("deepseek41");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::DeepSeekV41);

    let cpu = CpuDeepSeekV41Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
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

    let (_guard, gguf) = w.open("inkling2_loop");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Inkling2Loop);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);

    let cpu = CpuInkling2Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 4, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("inkling2_loop prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_dec = cpu.forward(&[1, 4, 2, 5]);
    assert_logits_close("inkling2_loop decode", &gpu_dec, &cpu_dec, 5e-2);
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
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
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
