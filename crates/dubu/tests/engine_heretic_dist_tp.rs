use std::path::PathBuf;
use std::sync::Arc;

use dubu::tooling::dist::inproc::create_inproc_world;
use dubu::tooling::dist::{ParallelMode, WireDType};
use dubu::tooling::engine::{Engine, EngineConfig, LoraDtype, LoraExecMode};
use dubu::tooling::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu::tooling::kernels::BackendPreference;
use dubu::tooling::kv::KvDType;
use dubu::tooling::models::HostLoraPair;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        (((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0) as f32
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() * scale).collect()
    }

    fn norm_vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 0.9 + self.next_f32() * 0.1).collect()
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct OwnedGguf {
    kvs: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl OwnedGguf {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn add_kv(&mut self, k: &str, v: GgufValue) {
        self.kvs.push((k.into(), v));
    }

    fn add_str(&mut self, k: &str, v: &str) {
        self.add_kv(k, GgufValue::String(v.into()));
    }

    fn add_u32(&mut self, k: &str, v: u32) {
        self.add_kv(k, GgufValue::U32(v));
    }

    fn add_f32(&mut self, k: &str, v: f32) {
        self.add_kv(k, GgufValue::F32(v));
    }

    fn add_bool(&mut self, k: &str, v: bool) {
        self.add_kv(k, GgufValue::Bool(v));
    }

    fn add_mat(&mut self, name: &str, in_d: usize, out_d: usize, rng: &mut Rng, s: f32) {
        let vals = rng.vec(out_d * in_d, s);
        self.tensors.push((
            name.into(),
            vec![in_d, out_d],
            GgmlType::F32,
            f32_bytes(&vals),
        ));
    }

    fn add_vec(&mut self, name: &str, vals: &[f32]) {
        self.tensors.push((
            name.into(),
            vec![vals.len()],
            GgmlType::F32,
            f32_bytes(vals),
        ));
    }

    fn add_3d_mxfp4(
        &mut self,
        name: &str,
        in_d: usize,
        out_d: usize,
        slices: usize,
        rng: &mut Rng,
    ) {
        assert!(in_d.is_multiple_of(32));
        let blocks_per_row = in_d / 32;
        let mut raw = Vec::with_capacity(slices * out_d * blocks_per_row * 17);
        for _ in 0..slices * out_d * blocks_per_row {
            let e = 123u8 + ((rng.next_u64() % 5) as u8);
            raw.push(e);
            for _ in 0..16 {
                raw.push((rng.next_u64() & 0xFF) as u8);
            }
        }
        self.tensors
            .push((name.into(), vec![in_d, out_d, slices], GgmlType::MXFP4, raw));
    }

    fn write_to(&self, path: &PathBuf) {
        let mut w = GgufWriter::new();
        for (k, v) in &self.kvs {
            w.add_kv(k.clone(), v.clone());
        }
        for (name, dims, ty, bytes) in &self.tensors {
            w.add_tensor(name.clone(), dims.clone(), *ty, bytes.as_slice());
        }
        w.write_to(path).unwrap();
    }
}

fn write_synthetic_nemochonk_gguf(tag: &str) -> PathBuf {
    let mut rng = Rng::new(20261222);
    let n_layers = 2usize; // L0: GDP+Dense, L1: MQA+DSA+LatentMoE(MXFP4)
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
    let vocab = 64usize;

    let mut og = OwnedGguf::new();
    og.add_str("general.architecture", "nemochonk");
    og.add_str("general.name", "nemochonk-heretic-dist-tp");
    og.add_u32("nemochonk.block_count", n_layers as u32);
    og.add_u32("nemochonk.embedding_length", h as u32);
    og.add_kv(
        "nemochonk.feed_forward_length",
        GgufValue::Array(vec![GgufValue::U32(dense_inter as u32), GgufValue::U32(0)]),
    );
    og.add_kv(
        "nemochonk.expert_feed_forward_length",
        GgufValue::Array(vec![GgufValue::U32(0), GgufValue::U32(moe_inter as u32)]),
    );
    og.add_u32("nemochonk.moe_latent_size", moe_lat as u32);
    og.add_u32("nemochonk.expert_shared_count", 1);
    og.add_u32("nemochonk.expert_count", n_exp as u32);
    og.add_u32("nemochonk.expert_used_count", k_used as u32);
    og.add_u32("nemochonk.expert_gating_func", 2);
    og.add_f32("nemochonk.expert_weights_scale", 3.16);
    og.add_bool("nemochonk.expert_weights_norm", true);
    og.add_str("nemochonk.router_bias_space", "logit");
    og.add_u32("nemochonk.attention.head_count", n_heads as u32);
    og.add_kv(
        "nemochonk.attention.head_count_kv",
        GgufValue::Array(vec![GgufValue::U32(0), GgufValue::U32(1)]),
    );
    og.add_u32("nemochonk.attention.key_length", head_dim as u32);
    og.add_u32("nemochonk.attention.value_length", head_dim as u32);
    og.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    og.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    og.add_u32("nemochonk.attention.indexer.head_count", idx_nh as u32);
    og.add_u32("nemochonk.attention.indexer.key_length", idx_dim as u32);
    og.add_u32("nemochonk.attention.indexer.top_k", idx_topk as u32);
    og.add_u32("nemochonk.ssm.conv_kernel", conv_k as u32);
    og.add_u32("nemochonk.ssm.state_size", ssm_dk as u32);
    og.add_u32("nemochonk.ssm.group_count", ssm_nh as u32);
    og.add_u32("nemochonk.ssm.time_step_rank", ssm_nh as u32);
    og.add_u32("nemochonk.ssm.inner_size", (ssm_nh * ssm_dv) as u32);
    og.add_f32("nemochonk.ssm.decay_min", -20.0);
    og.add_u32("nemochonk.hyper_connection.count", hc as u32);
    og.add_u32("nemochonk.context_length", 64);
    og.add_str("tokenizer.ggml.model", "llama");
    og.add_kv(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            (0..vocab)
                .map(|i| GgufValue::String(format!("t{i}")))
                .collect(),
        ),
    );
    og.add_u32("tokenizer.ggml.bos_token_id", 1);
    og.add_u32("tokenizer.ggml.eos_token_id", 2);

    og.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    og.add_vec("output_norm.weight", &rng.norm_vec(h));
    og.add_mat("output.weight", h, vocab, &mut rng, 0.2);
    og.add_vec("hc_head_read.weight", &[0.4, 0.35, 0.25]);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        og.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        og.add_vec(&format!("{p}.hc_attn_read.weight"), &[0.5, 0.3, 0.2]);
        og.add_vec(&format!("{p}.hc_attn_write.weight"), &[0.6, 0.2, 0.2]);
        og.add_mat(&format!("{p}.hc_attn_mix.weight"), hc, hc, &mut rng, 0.25);

        if l == 0 {
            let d_tot = ssm_nh * ssm_dk;
            let v_tot = ssm_nh * ssm_dv;
            let channels = ssm_nh * (ssm_dk + ssm_r * (ssm_dk + ssm_dv));
            og.add_mat(&format!("{p}.attn_q.weight"), h, d_tot, &mut rng, 0.12);
            og.add_mat(
                &format!("{p}.attn_k.weight"),
                h,
                ssm_r * d_tot,
                &mut rng,
                0.12,
            );
            og.add_mat(
                &format!("{p}.attn_v.weight"),
                h,
                ssm_r * v_tot,
                &mut rng,
                0.12,
            );
            og.add_mat(&format!("{p}.attn_gate.weight"), h, v_tot, &mut rng, 0.12);
            og.add_mat(&format!("{p}.attn_output.weight"), v_tot, h, &mut rng, 0.12);
            og.add_mat(
                &format!("{p}.ssm_conv1d.weight"),
                conv_k,
                channels,
                &mut rng,
                0.15,
            );
            og.add_mat(&format!("{p}.ssm_alpha.weight"), h, ssm_nh, &mut rng, 0.15);
            og.add_mat(
                &format!("{p}.ssm_beta.weight"),
                h,
                ssm_r * ssm_nh,
                &mut rng,
                0.15,
            );
            let ssm_a_vals: Vec<f32> = (0..ssm_nh).map(|i| -0.4 - i as f32 * 0.25).collect();
            og.add_vec(&format!("{p}.ssm_a.weight"), &ssm_a_vals);
            og.add_vec(&format!("{p}.ssm_dt.bias"), &rng.vec(ssm_nh, 0.2));
            og.add_vec(&format!("{p}.ssm_norm.weight"), &rng.norm_vec(v_tot));

            og.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            og.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            og.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            og.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            og.add_mat(
                &format!("{p}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.15,
            );
            og.add_mat(
                &format!("{p}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.15,
            );
        } else {
            og.add_mat(
                &format!("{p}.attn_q.weight"),
                h,
                n_heads * head_dim,
                &mut rng,
                0.15,
            );
            og.add_mat(&format!("{p}.attn_k.weight"), h, head_dim, &mut rng, 0.15);
            og.add_mat(&format!("{p}.attn_v.weight"), h, head_dim, &mut rng, 0.15);
            og.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * head_dim,
                h,
                &mut rng,
                0.15,
            );
            og.add_vec(&format!("{p}.indexer.q_norm.weight"), &rng.norm_vec(h));
            og.add_vec(&format!("{p}.indexer.q_norm.bias"), &rng.vec(h, 0.05));
            og.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            og.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.05));
            og.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                h,
                idx_nh * idx_dim,
                &mut rng,
                0.15,
            );
            og.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.15,
            );
            og.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.15,
            );

            og.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            og.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            og.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            og.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            og.add_vec(&format!("{p}.hc_moe_read.weight"), &[0.45, 0.35, 0.2]);
            og.add_vec(&format!("{p}.ffn_pre_exp_norm.weight"), &rng.norm_vec(h));
            og.add_mat(&format!("{p}.ffn_gate_inp.weight"), h, n_exp, &mut rng, 0.2);
            og.add_vec(&format!("{p}.exp_probs_b.bias"), &rng.vec(n_exp, 0.25));
            og.add_mat(
                &format!("{p}.ffn_latent_down.weight"),
                h,
                moe_lat,
                &mut rng,
                0.15,
            );
            og.add_mat(
                &format!("{p}.ffn_latent_up.weight"),
                moe_lat,
                h,
                &mut rng,
                0.15,
            );
            og.add_vec(
                &format!("{p}.ffn_routed_norm.weight"),
                &rng.norm_vec(moe_lat),
            );
            og.add_3d_mxfp4(
                &format!("{p}.ffn_up_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
            );
            og.add_3d_mxfp4(
                &format!("{p}.ffn_down_exps.weight"),
                moe_inter,
                moe_lat,
                n_exp,
                &mut rng,
            );
            og.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.15,
            );
            og.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                moe_inter,
                h,
                &mut rng,
                0.15,
            );
        }
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_heretic_tp_{tag}_{}.gguf",
        std::process::id()
    ));
    og.write_to(&path);
    path
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn heretic_nemochonk_tp2_matches_tp1() {
    let path = write_synthetic_nemochonk_gguf("nemochonk");
    let dev = dubu::tooling::kernels::Device::init(BackendPreference::Auto).unwrap();
    let make_cfg = || EngineConfig {
        max_context_len: 64,
        max_batch: 8,
        kv_dtype: KvDType::Q8,
        ..EngineConfig::default()
    };

    // TP=1 baseline
    let eng1 = Engine::load(dev.clone(), &path, make_cfg()).unwrap();
    let targets1 = eng1.heretic_targets();
    assert_eq!(targets1.len(), 5);
    assert!(targets1.iter().all(|t| !t.tp_col_sharded));

    let prompt = [1u32, 3, 5, 7, 11, 13];
    let cap1 = eng1.capture_heretic_io(&prompt, true, true).unwrap();
    let base_logits1 = eng1.eval_prompt_first_logits(&prompt).unwrap();
    let mut rng = Rng::new(777);
    let pairs: Vec<HostLoraPair> = targets1
        .iter()
        .map(|t| {
            let r = 4usize;
            HostLoraPair {
                target: t.tensor_name.clone(),
                r,
                in_dim: t.in_dim,
                out_dim: t.out_dim,
                alpha: r as f32,
                use_rslora: false,
                a_f32: rng.vec(r * t.in_dim, 0.08),
                b_f32: rng.vec(t.out_dim * r, 0.08),
            }
        })
        .collect();
    let lora_mode = if dev.has_fixed_plane_dim(32) {
        LoraExecMode::FusedWave32
    } else {
        LoraExecMode::ScaleFolded
    };
    eng1.set_in_memory_lora_host(Some(&pairs), LoraDtype::F16, lora_mode, 1.0)
        .unwrap();
    let lora_logits1 = eng1.eval_prompt_first_logits(&prompt).unwrap();
    let lora_gen1 = eng1
        .generate_batch_greedy_with_early_stop(&[prompt.to_vec()], 4, |_, _| false)
        .unwrap();
    eng1.set_in_memory_lora_host(None, LoraDtype::F16, lora_mode, 1.0)
        .unwrap();
    let restored_logits1 = eng1.eval_prompt_first_logits(&prompt).unwrap();
    assert!(max_abs_diff(&base_logits1, &restored_logits1) < 1e-5);
    assert!(max_abs_diff(&base_logits1, &lora_logits1) > 1e-3);

    let mut deq1 = Vec::new();
    for t in &targets1 {
        deq1.push(eng1.dequantize_heretic_target(&t.tensor_name).unwrap());
    }

    // TP=2 in-process world
    let comms = create_inproc_world(2, WireDType::F32);
    let c0 = comms[0].clone();
    let c1 = comms[1].clone();
    let p1 = path.clone();
    let cfg1 = make_cfg();
    let dev1 = dev.clone();
    let h1 = std::thread::spawn(move || {
        let eng_w = Engine::load_with_comm(
            dev1,
            &p1,
            cfg1,
            Some(c1),
            ParallelMode::TensorParallel,
            None,
        )
        .unwrap();
        eng_w.run_worker_loop().unwrap();
    });

    let eng2 = Arc::new(
        Engine::load_with_comm(
            dev,
            &path,
            make_cfg(),
            Some(c0),
            ParallelMode::TensorParallel,
            None,
        )
        .unwrap(),
    );
    {
        let targets2 = eng2.heretic_targets();
        assert_eq!(targets2.len(), targets1.len());
        for (t1, t2) in targets1.iter().zip(targets2.iter()) {
            assert_eq!(t1.tensor_name, t2.tensor_name);
            assert_eq!((t1.in_dim, t1.out_dim), (t2.in_dim, t2.out_dim));
            let expect_sharded = t2.tensor_name != "blk.1.ffn_latent_up.weight";
            assert_eq!(
                t2.tp_col_sharded, expect_sharded,
                "tp_col_sharded mismatch for {}",
                t2.tensor_name
            );
        }

        // Dequantized weights match TP=1
        for (t, (r1, c1, w1)) in targets2.iter().zip(deq1.iter()) {
            let (r2, c2, w2) = eng2.dequantize_heretic_target(&t.tensor_name).unwrap();
            assert_eq!((*r1, *c1), (r2, c2));
            let d = max_abs_diff(w1, &w2);
            assert!(d < 1e-5, "dequant mismatch for {}: {d}", t.tensor_name);
        }

        // Captured residuals and module I/O match TP=1
        let cap2 = eng2.capture_heretic_io(&prompt, true, true).unwrap();
        let e1 = cap1.embed_hidden.as_ref().unwrap();
        let e2 = cap2.embed_hidden.as_ref().unwrap();
        assert!(max_abs_diff(e1, e2) < 3e-2, "embed hidden mismatch");
        assert_eq!(cap1.layer_hidden.len(), cap2.layer_hidden.len());
        for ((l1, h1), (l2, h2)) in cap1.layer_hidden.iter().zip(cap2.layer_hidden.iter()) {
            assert_eq!(l1, l2);
            let d = max_abs_diff(h1, h2);
            assert!(d < 3e-2, "layer {l1} hidden mismatch: {d}");
        }
        assert_eq!(cap1.module_io.len(), cap2.module_io.len());
        for ((n1, x1, y1), (n2, x2, y2)) in cap1.module_io.iter().zip(cap2.module_io.iter()) {
            assert_eq!(n1, n2);
            let dx = max_abs_diff(x1, x2);
            let dy = max_abs_diff(y1, y2);
            assert!(dx < 3e-2, "module {n1} x mismatch: {dx}");
            assert!(dy < 3e-2, "module {n1} y mismatch: {dy}");
        }

        // Base logits match TP=1
        let base_logits2 = eng2.eval_prompt_first_logits(&prompt).unwrap();
        let d_base = max_abs_diff(&base_logits1, &base_logits2);
        assert!(d_base < 3e-2, "base logits mismatch: {d_base}");

        // In-memory LoRA logits & greedy generation match TP=1
        eng2.set_in_memory_lora_host(Some(&pairs), LoraDtype::F16, lora_mode, 1.0)
            .unwrap();
        let lora_logits2 = eng2.eval_prompt_first_logits(&prompt).unwrap();
        let d_lora = max_abs_diff(&lora_logits1, &lora_logits2);
        assert!(d_lora < 3e-2, "lora logits mismatch: {d_lora}");
        let lora_gen2 = eng2
            .generate_batch_greedy_with_early_stop(&[prompt.to_vec()], 4, |_, _| false)
            .unwrap();
        assert_eq!(
            lora_gen1, lora_gen2,
            "TP=2 greedy tokens diverged from TP=1"
        );

        // Clearing restores base logits
        eng2.set_in_memory_lora_host(None, LoraDtype::F16, lora_mode, 1.0)
            .unwrap();
        let restored_logits2 = eng2.eval_prompt_first_logits(&prompt).unwrap();
        assert!(max_abs_diff(&base_logits2, &restored_logits2) < 1e-5);
    }
    let _ = eng2.shutdown_workers();
    h1.join().unwrap();
    let _ = std::fs::remove_file(&path);
}
