#![cfg(feature = "model-gemma4")]

use dubu_core::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
use dubu_engine::engine::{Engine, EngineConfig};
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_kv::kv::{KvDType, PagedKvCache};
use dubu_models::models::config::{ModelArch, ModelConfig};
use dubu_models::models::model::TransformerModel;
use dubu_models::models::scope::ScopedForwardOptions;
use dubu_models::models::scratch::ExecutionScratch;
use dubu_models::models::weights::LoadOptions;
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
