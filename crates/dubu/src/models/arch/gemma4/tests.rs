use crate::engine::{Engine, EngineConfig};
use crate::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
use crate::kernels::{BackendPreference, Device};
use crate::kv::{KvDType, PagedKvCache};
use crate::models::config::{ModelArch, ModelConfig};
use crate::models::model::TransformerModel;
use crate::models::scope::ScopedForwardOptions;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::LoadOptions;
use std::collections::HashMap;
use std::path::PathBuf;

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

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

struct TempGguf(PathBuf);

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct GgufFixtureBuilder {
    kvs: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
    matrices: HashMap<String, (usize, usize, Vec<f32>)>,
}

impl GgufFixtureBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
            matrices: HashMap::new(),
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

    fn add_kv(&mut self, k: &str, v: GgufValue) {
        self.kvs.push((k.to_owned(), v));
    }

    fn add_vec(&mut self, name: &str, v: &[f32]) {
        self.tensors
            .push((name.to_owned(), vec![v.len()], GgmlType::F32, f32_bytes(v)));
    }

    fn add_mat(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<f32> {
        let data = rng.vec(rows * cols, scale);
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows],
            GgmlType::F32,
            f32_bytes(&data),
        ));
        self.matrices
            .insert(name.to_owned(), (rows, cols, data.clone()));
        data
    }

    fn add_3d(&mut self, name: &str, c: usize, r: usize, n: usize, rng: &mut Rng, scale: f32) {
        let data = rng.vec(n * r * c, scale);
        self.tensors.push((
            name.to_owned(),
            vec![c, r, n],
            GgmlType::F32,
            f32_bytes(&data),
        ));
    }
}

struct SyntheticGemma4 {
    _guard: TempGguf,
    path: PathBuf,
    gguf: GgufFile,
    cfg: ModelConfig,
    token_embd: Vec<f32>,
    matrices: HashMap<String, (usize, usize, Vec<f32>)>,
}

fn test_device() -> Device {
    Device::init(BackendPreference::Auto)
        .expect("GPU or CPU test device required for Gemma 4 capture tests")
}

fn build_synthetic_gemma4(tag: &str, seed: u64, with_moe_and_ple: bool) -> SyntheticGemma4 {
    let mut rng = Rng::new(seed);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 4usize;
    let nh = 2usize;
    let nkv_swa = 2usize;
    let nkv_glob = 1usize;
    let hd_swa = 16usize;
    let hd_glob = 32usize;
    let rot_glob = 16usize;
    let dense_inter = 12usize;
    let ple_dim = 8usize;
    let e_inter = 8usize;
    let n_experts = 4usize;

    let mut b = GgufFixtureBuilder::new();
    b.add_str("general.architecture", "gemma4");
    b.add_u32("gemma4.block_count", n_layers as u32);
    b.add_u32("gemma4.embedding_length", h as u32);
    b.add_u32("gemma4.feed_forward_length", dense_inter as u32);
    b.add_u32("gemma4.attention.head_count", nh as u32);
    b.add_u32("gemma4.attention.head_count_kv", nkv_swa as u32);
    b.add_u32("gemma4.attention.head_count_kv_global", nkv_glob as u32);
    b.add_u32("gemma4.attention.key_length", hd_glob as u32);
    b.add_u32("gemma4.attention.key_length_swa", hd_swa as u32);
    b.add_u32("gemma4.rope.dimension_count", rot_glob as u32);
    b.add_f32("gemma4.rope.freq_base", 1_000_000.0);
    b.add_f32("gemma4.rope.freq_base_swa", 10_000.0);
    b.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    b.add_f32("gemma4.attention.scale", 1.0);
    b.add_f32("gemma4.final_logit_softcapping", 30.0);
    b.add_kv(
        "gemma4.attention.sliding_window_pattern",
        GgufValue::Array(
            [true, false, true, false]
                .into_iter()
                .map(GgufValue::Bool)
                .collect(),
        ),
    );
    b.add_u32("gemma4.attention.sliding_window", 4);
    b.add_u32("gemma4.attention.shared_kv_layers", 1);

    if with_moe_and_ple {
        b.add_u32("gemma4.expert_feed_forward_length", e_inter as u32);
        b.add_u32("gemma4.expert_count", n_experts as u32);
        b.add_u32("gemma4.expert_used_count", 2);
        b.add_u32("gemma4.embedding_length_per_layer", ple_dim as u32);
    }

    // Minimal tokenizer metadata so `Engine::load` initializes cleanly.
    b.add_str("tokenizer.ggml.model", "gpt2");
    b.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            (0..vocab)
                .map(|i| GgufValue::String(format!("t{i}")))
                .collect(),
        ),
    );
    b.add_kv("tokenizer.ggml.merges", GgufValue::Array(Vec::new()));
    b.add_u32("tokenizer.ggml.bos_token_id", 0);
    b.add_u32("tokenizer.ggml.eos_token_id", 1);

    let token_embd = b.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    let _ = b.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    b.add_vec("output_norm.weight", &rng.norm_vec(h));
    b.add_vec("rope_freqs.weight", &vec![1.0f32; rot_glob / 2]);

    if with_moe_and_ple {
        let _ = b.add_mat(
            "per_layer_tok_embd.weight",
            n_layers * ple_dim,
            vocab,
            &mut rng,
            0.2,
        );
        let _ = b.add_mat(
            "per_layer_model_proj.weight",
            h,
            n_layers * ple_dim,
            &mut rng,
            0.2,
        );
        b.add_vec("per_layer_proj_norm.weight", &rng.norm_vec(ple_dim));
    }

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        let hd = if is_swa { hd_swa } else { hd_glob };
        let nkv = if is_swa { nkv_swa } else { nkv_glob };
        let has_kv_write = l < n_layers - 1;

        b.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        let _ = b.add_mat(&format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
        if has_kv_write {
            let _ = b.add_mat(
                &format!("blk.{l}.attn_k.weight"),
                h,
                nkv * hd,
                &mut rng,
                0.2,
            );
            let _ = b.add_mat(
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
                &mut rng,
                0.2,
            );
            b.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        }
        let _ = b.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.2,
        );
        b.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        b.add_vec(&format!("blk.{l}.attn_post_norm.weight"), &rng.norm_vec(h));

        b.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        let _ = b.add_mat(
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            dense_inter,
            &mut rng,
            0.2,
        );
        let _ = b.add_mat(
            &format!("blk.{l}.ffn_up.weight"),
            h,
            dense_inter,
            &mut rng,
            0.2,
        );
        let _ = b.add_mat(
            &format!("blk.{l}.ffn_down.weight"),
            dense_inter,
            h,
            &mut rng,
            0.2,
        );
        b.add_vec(&format!("blk.{l}.ffn_post_norm.weight"), &rng.norm_vec(h));

        if with_moe_and_ple {
            let _ = b.add_mat(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                h,
                n_experts,
                &mut rng,
                0.2,
            );
            b.add_3d(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.2,
            );
            b.add_3d(
                &format!("blk.{l}.ffn_up_exps.weight"),
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.2,
            );
            b.add_3d(
                &format!("blk.{l}.ffn_down_exps.weight"),
                e_inter,
                h,
                n_experts,
                &mut rng,
                0.2,
            );
            b.add_vec(&format!("blk.{l}.ffn_pre_norm_2.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("blk.{l}.ffn_post_norm_1.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("blk.{l}.ffn_post_norm_2.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("blk.{l}.ffn_gate_inp_s.weight"), &rng.norm_vec(h));

            let _ = b.add_mat(
                &format!("blk.{l}.per_layer_inp_gate.weight"),
                h,
                ple_dim,
                &mut rng,
                0.2,
            );
            let _ = b.add_mat(
                &format!("blk.{l}.per_layer_proj.weight"),
                ple_dim,
                h,
                &mut rng,
                0.2,
            );
            b.add_vec(
                &format!("blk.{l}.per_layer_post_norm.weight"),
                &rng.norm_vec(h),
            );
        }
        b.add_vec(&format!("blk.{l}.out_scale.weight"), &[0.9]);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_gemma4_capture_{tag}_{}_{}.gguf",
        std::process::id(),
        rng.next_u32()
    ));
    let mut writer = GgufWriter::new();
    for (k, v) in b.kvs {
        writer.add_kv(k, v);
    }
    for (name, dims, gtype, bytes) in &b.tensors {
        writer.add_tensor(name.clone(), dims.clone(), *gtype, bytes.as_slice());
    }
    writer.write_to(&path).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Gemma4);

    SyntheticGemma4 {
        _guard: TempGguf(path.clone()),
        path,
        gguf,
        cfg,
        token_embd,
        matrices: b.matrices,
    }
}

fn assert_module_io_matches_weights(
    fixture: &SyntheticGemma4,
    module_io: &[(String, Vec<f32>, Vec<f32>)],
) {
    let n_layers = fixture.cfg.n_layers;
    assert_eq!(
        module_io.len(),
        n_layers * 2,
        "expected attn_output + ffn_down for all {n_layers} layers"
    );
    for l in 0..n_layers {
        let expected_names = [
            format!("blk.{l}.attn_output.weight"),
            format!("blk.{l}.ffn_down.weight"),
        ];
        for (offset, expected_name) in expected_names.iter().enumerate() {
            let (name, mx, my) = &module_io[l * 2 + offset];
            assert_eq!(name, expected_name);
            let (rows, cols, w) = fixture
                .matrices
                .get(expected_name)
                .unwrap_or_else(|| panic!("missing weight matrix {expected_name}"));
            assert_eq!(mx.len(), *cols, "{name} input dim mismatch");
            assert_eq!(my.len(), *rows, "{name} output dim mismatch");
            let mut max_err = 0.0f32;
            for (r, &y) in my.iter().enumerate().take(*rows) {
                let mut acc = 0.0f32;
                let row_off = r * *cols;
                for c in 0..*cols {
                    acc += w[row_off + c] * mx[c];
                }
                max_err = max_err.max((acc - y).abs());
            }
            assert!(
                max_err < 1e-4,
                "{name} captured I/O linear check failed: max_err={max_err}"
            );
        }
    }
}

fn assert_embed_hidden_matches(fixture: &SyntheticGemma4, embed_hidden: &[f32], last_tok: u32) {
    let h = fixture.cfg.hidden_size;
    let scale = fixture.cfg.frontier.gemma4.embed_scale;
    assert_eq!(embed_hidden.len(), h);
    let base = (last_tok as usize) * h;
    let max_err = embed_hidden
        .iter()
        .enumerate()
        .map(|(i, &got)| (got - fixture.token_embd[base + i] * scale).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-5,
        "embed_hidden mismatch vs scaled token embedding: max_err={max_err}"
    );
}

#[test]
fn gemma4_dense_capture_heretic_io_and_bit_exact_inactive() {
    let fixture = build_synthetic_gemma4("dense", 4101, false);
    let dev = test_device();
    let ecfg = EngineConfig {
        max_context_len: 64,
        max_batch: 8,
        kv_dtype: KvDType::F16,
        kv_dtype_explicit: true,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev.clone(), &fixture.path, ecfg).unwrap();

    // Multi-token prompt: capture both residuals and per-layer module I/O.
    let prompt = [2u32, 5, 1];
    let both = engine.capture_heretic_io(&prompt, true, true).unwrap();
    let got_emb = both
        .embed_hidden
        .as_deref()
        .expect("embed_hidden must be populated when capture_residuals=true");
    assert_embed_hidden_matches(&fixture, got_emb, *prompt.last().unwrap());
    assert_eq!(both.layer_hidden.len(), fixture.cfg.n_layers);
    for (idx, (layer_idx, vec)) in both.layer_hidden.iter().enumerate() {
        assert_eq!(*layer_idx, idx);
        assert_eq!(vec.len(), fixture.cfg.hidden_size);
        assert!(vec.iter().all(|v| v.is_finite()));
    }
    assert_module_io_matches_weights(&fixture, &both.module_io);

    // Residuals-only mode (used by refusal direction collection).
    let res_only = engine.capture_heretic_io(&prompt, true, false).unwrap();
    let res_emb = res_only
        .embed_hidden
        .as_deref()
        .expect("embed_hidden missing in residuals-only capture");
    assert_embed_hidden_matches(&fixture, res_emb, *prompt.last().unwrap());
    assert_eq!(res_only.layer_hidden.len(), fixture.cfg.n_layers);
    assert!(res_only.module_io.is_empty());

    // Module-I/O-only mode (used by ARA/MPOA target activation capture).
    let io_only = engine.capture_heretic_io(&prompt, false, true).unwrap();
    assert!(io_only.embed_hidden.is_none());
    assert!(io_only.layer_hidden.is_empty());
    assert_module_io_matches_weights(&fixture, &io_only.module_io);

    // Single-token capture (`batch == 1`): guards against prequantized Q8_1 decode skipping `attn_out`.
    let single = engine.capture_heretic_io(&[7u32], true, true).unwrap();
    assert_embed_hidden_matches(&fixture, single.embed_hidden.as_deref().unwrap(), 7);
    assert_eq!(single.layer_hidden.len(), fixture.cfg.n_layers);
    assert_module_io_matches_weights(&fixture, &single.module_io);

    // Bit-exact invariance when capture hooks are inactive.
    let model =
        TransformerModel::from_gguf(dev.clone(), &fixture.gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = fixture
        .cfg
        .kv_cache_config(&dev.profile, 64, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut scratch = ExecutionScratch::new(&dev, &fixture.cfg, 8);

    let mut seq_a = kv.new_sequence(&dev);
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq_a, 0, &mut scratch)
        .unwrap();
    let logits_normal = model.read_logits(&scratch).unwrap()[..fixture.cfg.vocab_size].to_vec();
    kv.free_sequence(&mut seq_a);

    let mut seq_b = kv.new_sequence(&dev);
    let inactive = model
        .forward_scoped(
            &prompt,
            &mut kv,
            &mut seq_b,
            0,
            &mut scratch,
            &ScopedForwardOptions::default(),
        )
        .unwrap();
    let logits_scoped = model.read_logits(&scratch).unwrap()[..fixture.cfg.vocab_size].to_vec();
    kv.free_sequence(&mut seq_b);

    assert!(inactive.embed_hidden.is_none());
    assert!(inactive.layer_hidden.is_empty());
    assert!(inactive.module_io.is_empty());
    assert_eq!(
        logits_normal
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        logits_scoped
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "inactive scoped Gemma 4 forward must be bit-exact with normal forward"
    );
}

#[test]
fn gemma4_hybrid_moe_ple_capture_heretic_io() {
    let fixture = build_synthetic_gemma4("hybrid_moe_ple", 4102, true);
    let dev = test_device();
    let ecfg = EngineConfig {
        max_context_len: 64,
        max_batch: 8,
        kv_dtype: KvDType::F16,
        kv_dtype_explicit: true,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev, &fixture.path, ecfg).unwrap();

    let prompt = [3u32, 6, 2];
    let out = engine.capture_heretic_io(&prompt, true, true).unwrap();
    assert_embed_hidden_matches(&fixture, out.embed_hidden.as_deref().unwrap(), 2);
    assert_eq!(out.layer_hidden.len(), fixture.cfg.n_layers);
    for (idx, (layer_idx, vec)) in out.layer_hidden.iter().enumerate() {
        assert_eq!(*layer_idx, idx);
        assert_eq!(vec.len(), fixture.cfg.hidden_size);
        assert!(vec.iter().all(|v| v.is_finite()));
    }
    assert_module_io_matches_weights(&fixture, &out.module_io);
}

#[cfg(all(feature = "hip", target_os = "linux"))]
mod hip_fp16_128_tests {
    use super::Rng;
    use crate::kernels::hiprtc::{
        can_use_hiprtc, try_fwht32_f32_to_f16, try_geglu_fwht32_f32_to_f16, try_gemm_rq_128x128,
    };
    use crate::kernels::{BackendPreference, Device};
    use crate::models::arch::gemma4::helpers::{
        can_linear_pre_fwht_fp16_128, try_linear_pre_fwht_fp16_128,
    };
    use crate::models::scratch::WeightMatrix;

    fn cpu_fwht32(v: &mut [f32; 32]) {
        let mut h = 1;
        while h < 32 {
            let mut i = 0;
            while i < 32 {
                for j in 0..h {
                    let a = v[i + j];
                    let b = v[i + j + h];
                    v[i + j] = a + b;
                    v[i + j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
        let s = 1.0f32 / (32.0f32).sqrt();
        for x in v.iter_mut() {
            *x *= s;
        }
    }

    fn cpu_gelu_tanh(x: f32) -> f32 {
        let k = (2.0f32 / std::f32::consts::PI).sqrt();
        0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
    }

    fn unpack_f16_words(words: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(words.len() * 2);
        for &w in words {
            out.push(half::f16::from_bits((w & 0xFFFF) as u16).to_f32());
            out.push(half::f16::from_bits((w >> 16) as u16).to_f32());
        }
        out
    }

    #[test]
    fn gemma4_fp16_128_fwht_and_geglu_parity() {
        let Ok(dev) = Device::init(BackendPreference::Hip) else {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but HIP Device::init failed");
            }
            return;
        };
        if !can_use_hiprtc(&dev) {
            return;
        }

        let mut rng = Rng::new(5150);
        let batch = 128usize;
        let cols = 128usize;
        let n_blocks = batch * (cols / 32);
        let gate_h = rng.vec(batch * cols, 1.5);
        let up_h = rng.vec(batch * cols, 1.5);

        // 1. Standalone fwht32_f32_to_f16 (write_rot=true)
        let src_g = dev.create_f32(&gate_h);
        let dst_f16 = dev.empty_u32(batch * (cols / 2));
        let dst_rot = dev.empty_f32(batch * cols);
        assert!(try_fwht32_f32_to_f16(
            &dev,
            &src_g,
            &dst_f16,
            Some(&dst_rot),
            batch,
            cols
        ));
        let got_rot = dev.read_f32(&dst_rot).unwrap();
        let got_f16 = unpack_f16_words(&dev.read_u32(&dst_f16).unwrap());
        let mut max_rot_err = 0.0f32;
        let mut max_f16_err = 0.0f32;
        for b in 0..n_blocks {
            let mut blk = [0.0f32; 32];
            blk.copy_from_slice(&gate_h[b * 32..(b + 1) * 32]);
            cpu_fwht32(&mut blk);
            for i in 0..32 {
                let idx = b * 32 + i;
                max_rot_err = max_rot_err.max((got_rot[idx] - blk[i]).abs());
                let exp_h = half::f16::from_f32(blk[i]).to_f32();
                max_f16_err = max_f16_err.max((got_f16[idx] - exp_h).abs());
            }
        }
        assert!(
            max_rot_err < 1e-4,
            "fwht32_f32_to_f16 f32 rot err={max_rot_err}"
        );
        assert!(
            max_f16_err < 2e-3,
            "fwht32_f32_to_f16 f16 err={max_f16_err}"
        );

        // 2. Fused geglu_fwht32_f32_to_f16 (write_rot=true)
        let gate_g = dev.create_f32(&gate_h);
        let up_g = dev.create_f32(&up_h);
        let geglu_f16 = dev.empty_u32(batch * (cols / 2));
        assert!(try_geglu_fwht32_f32_to_f16(
            &dev, &gate_g, &up_g, &geglu_f16, batch, cols, true
        ));
        let got_geglu_rot = dev.read_f32(&gate_g).unwrap();
        let got_geglu_f16 = unpack_f16_words(&dev.read_u32(&geglu_f16).unwrap());
        let mut max_g_rot = 0.0f32;
        let mut max_g_f16 = 0.0f32;
        for b in 0..n_blocks {
            let mut blk = [0.0f32; 32];
            for i in 0..32 {
                let idx = b * 32 + i;
                blk[i] = cpu_gelu_tanh(gate_h[idx]) * up_h[idx];
            }
            cpu_fwht32(&mut blk);
            for i in 0..32 {
                let idx = b * 32 + i;
                max_g_rot = max_g_rot.max((got_geglu_rot[idx] - blk[i]).abs());
                let exp_h = half::f16::from_f32(blk[i]).to_f32();
                max_g_f16 = max_g_f16.max((got_geglu_f16[idx] - exp_h).abs());
            }
        }
        assert!(
            max_g_rot < 5e-4,
            "geglu_fwht32_f32_to_f16 f32 rot err={max_g_rot}"
        );
        assert!(
            max_g_f16 < 5e-3,
            "geglu_fwht32_f32_to_f16 f16 err={max_g_f16}"
        );
    }

    #[test]
    fn gemma4_fp16_128_wmma_all_formats_parity() {
        let Ok(dev) = Device::init(BackendPreference::Hip) else {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but HIP Device::init failed");
            }
            return;
        };
        if !can_use_hiprtc(&dev) {
            return;
        }

        let mut rng = Rng::new(5151);
        let batch = 128usize;
        let rows = 128usize;
        for cols in [128usize, 256usize, 2048usize] {
            let x_h = rng.vec(batch * cols, 0.5);
            let w_h = rng.vec(rows * cols, 0.25);

            let x_g = dev.create_f32(&x_h);
            let x_f16_stride = if cols.is_multiple_of(2048) {
                cols + 64
            } else {
                cols
            };
            let x_f16 = dev.empty_u32(batch * (x_f16_stride / 2));
            let x_rot = dev.empty_f32(batch * cols);
            assert!(try_fwht32_f32_to_f16(
                &dev,
                &x_g,
                &x_f16,
                Some(&x_rot),
                batch,
                cols
            ));

            let rep_up = crate::core::quantize_uprog24(&w_h, rows, cols).unwrap();
            let rep_u3 = crate::core::quantize_u3_sliced(&w_h, rows, cols).unwrap();
            let rep_spq3 = crate::core::quantize_uspq3_ldlq(&w_h, rows, cols).unwrap();
            let rep_u45 = crate::core::quantize_uprog45(&w_h, rows, cols).unwrap();
            let rep_u46 = crate::core::quantize_uprog46(&w_h, rows, cols).unwrap();
            let rep_u8h = crate::core::quantize_u8_h(&w_h, rows, cols).unwrap();

            let cases: [(&str, WeightMatrix); 6] = [
                (
                    "DQ4",
                    WeightMatrix::UProg24 {
                        plane_hi: dev.create_u32(&rep_up.plane_hi),
                        plane_lo: dev.create_u32(&rep_up.plane_lo),
                        scales: dev.create_u32(&rep_up.scales),
                        rows,
                        cols,
                        padded_rows: rep_up.padded_rows,
                    },
                ),
                (
                    "DQ3",
                    WeightMatrix::U3Sliced {
                        plane_b2: dev.create_u32(&rep_u3.plane_b2),
                        plane_b1: dev.create_u32(&rep_u3.plane_b1),
                        scales: dev.create_u32(&rep_u3.scales),
                        rows,
                        cols,
                        padded_rows: rep_u3.padded_rows,
                    },
                ),
                (
                    "DQ3X",
                    WeightMatrix::USpq3Ldlq {
                        plane_b2: dev.create_u32(&rep_spq3.dense.plane_b2),
                        plane_b1: dev.create_u32(&rep_spq3.dense.plane_b1),
                        scales: dev.create_u32(&rep_spq3.dense.scales),
                        outliers: dev.create_u32(&rep_spq3.outliers),
                        rows,
                        cols,
                        padded_rows: rep_spq3.dense.padded_rows,
                    },
                ),
                (
                    "DQ5",
                    WeightMatrix::UProg45 {
                        plane_b4: dev.create_u32(&rep_u45.plane_b4),
                        plane_b1: dev.create_u32(&rep_u45.plane_b1),
                        scales: dev.create_u32(&rep_u45.scales),
                        rows,
                        cols,
                        padded_rows: rep_u45.padded_rows,
                    },
                ),
                (
                    "DQ6",
                    WeightMatrix::UProg46 {
                        plane_b4: dev.create_u32(&rep_u46.plane_b4),
                        plane_b2: dev.create_u32(&rep_u46.plane_b2),
                        scales: dev.create_u32(&rep_u46.scales),
                        rows,
                        cols,
                        padded_rows: rep_u46.padded_rows,
                    },
                ),
                (
                    "U8H",
                    WeightMatrix::U8H {
                        qs: dev.create_u32(&rep_u8h.qs),
                        scales: dev.create_u32(&rep_u8h.scales),
                        rows,
                        cols,
                        padded_rows: rep_u8h.padded_rows,
                    },
                ),
            ];

            for (label, mat) in &cases {
                assert!(
                    can_linear_pre_fwht_fp16_128(&dev, mat, batch),
                    "expected can_linear_pre_fwht_fp16_128=true for {label}"
                );

                // Reference: dequantized matrix multiply in f64 on CPU
                let w_deq = mat.to_host_f32(&dev).unwrap();
                let mut ref_h = vec![0.0f32; batch * rows];
                for m in 0..batch {
                    for r in 0..rows {
                        let mut acc = 0.0f64;
                        for c in 0..cols {
                            acc += (x_h[m * cols + c] as f64) * (w_deq[r * cols + c] as f64);
                        }
                        ref_h[m * rows + r] = acc as f32;
                    }
                }

                // Candidate: new pure-FP16 128x128x64 path consuming pre-packed x_f16
                let out_new = dev.empty_f32(batch * rows);
                assert!(
                    try_linear_pre_fwht_fp16_128(&dev, mat, Some(&x_rot), &x_f16, &out_new, batch),
                    "try_linear_pre_fwht_fp16_128 returned false for {label}"
                );
                let new_h = dev.read_f32(&out_new).unwrap();

                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (&a, &b) in new_h.iter().zip(ref_h.iter()) {
                    assert!(a.is_finite(), "{label}: non-finite output {a}");
                    let d = (a - b) as f64;
                    num += d * d;
                    den += (b as f64) * (b as f64);
                }
                let rel_l2 = (num / den.max(1e-12)).sqrt();
                assert!(
                    rel_l2 < 0.005,
                    "{label} fp16_128 vs f64 ref rel_l2={rel_l2:.6} too high"
                );

                // Also verify direct `try_gemm_rq_128x128` for new fmt_id 1 and 5
                match mat {
                    WeightMatrix::U3Sliced {
                        plane_b2,
                        plane_b1,
                        scales,
                        ..
                    } => {
                        let out_rq = dev.empty_f32(batch * rows);
                        assert!(try_gemm_rq_128x128(
                            &dev, plane_b2, plane_b1, scales, scales, &x_rot, &out_rq, batch, rows,
                            cols, 1,
                        ));
                        let rq_h = dev.read_f32(&out_rq).unwrap();
                        let max_diff = new_h
                            .iter()
                            .zip(rq_h.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-3,
                            "fmt1 try_gemm_rq_128x128 vs _f16 max_diff={max_diff}"
                        );
                    }
                    WeightMatrix::U8H { qs, scales, .. } => {
                        let out_rq = dev.empty_f32(batch * rows);
                        assert!(try_gemm_rq_128x128(
                            &dev, qs, qs, scales, scales, &x_rot, &out_rq, batch, rows, cols, 5,
                        ));
                        let rq_h = dev.read_f32(&out_rq).unwrap();
                        let max_diff = new_h
                            .iter()
                            .zip(rq_h.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-3,
                            "fmt5 try_gemm_rq_128x128 vs _f16 max_diff={max_diff}"
                        );
                    }
                    _ => {}
                }
            }
        }
    }
}
