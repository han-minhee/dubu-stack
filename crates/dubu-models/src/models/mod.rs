//! Transformer architectures, weight loaders, LoRA/Heretic hooks, and execution scratch buffers.

pub mod arch;
#[cfg(feature = "audio-core")]
pub mod audio;
pub mod config;
pub mod cpu_ref;
#[cfg(feature = "diffusion-core")]
pub mod diffusion;
pub mod dist;
pub mod lora;
pub mod model;
pub mod npu_bridge;
pub mod registry;
pub mod scope;
pub mod scratch;
pub mod speculative_hybrid;
pub mod weights;

#[cfg(feature = "model-gemma4")]
pub use arch::gemma4::Gemma4DecodeProfile;
#[cfg(feature = "model-hy4-flash")]
pub use arch::hy4_flash::Hy4FlashDecodeProfile;
#[cfg(feature = "model-minimax-m3")]
pub use arch::minimax_m3::MiniMaxM3DecodeProfile;
#[cfg(feature = "model-qwen4")]
pub use arch::qwen4::Qwen4DecodeProfile;
pub use config::{FfnActivation, FrontierConfig, ModelArch, ModelConfig, ModelError, Result};
pub use cpu_ref::CpuReferenceModel;
pub use dist::DistContext;
pub use lora::{
    HostLoraPair, LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext,
    LoraTargetPreset, apply_lora_2d, generate_synthetic_lora_gguf, generate_synthetic_lora_peft,
    has_lora_target, load_lora_host_f32, map_gguf_lora_key_to_hf_for_arch, save_lora_gguf,
    save_lora_peft,
};
pub use model::{HereticTargetSpec, TransformerModel};
pub use scope::{
    LayerOpBreakdown, LayerSpec, ScopedForwardOptions, ScopedForwardOutput, ScopedForwardProfile,
};
pub use scratch::{ExecutionScratch, MAX_SPEC_VERIFY_K, WeightMatrix};
pub use speculative_hybrid::{
    DynamicVerifyLengthSelector, GdnState, GdnStateRebuildPlanner, GdnStepInputs,
    IncrementalSuffixAutomaton, RouterBoundaryVerifier, SuffixDraftProposal, VerifyCostModel,
    VerifyLengthDecision,
};
pub use weights::{
    ColdExpertSsdRuntime, ExpertWeights, FfnWeights, LayerWeights, LedgerBudgetBinding,
    LoadOptions, ModelTopologyManifest, ModelWeightsVariant, TransformerWeights,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::core::quantize_q4_k_row;
    use dubu_core::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvCacheConfig, KvDType, PagedKvCache};

    fn make_mat_q4k(seed: f32, rows: usize, cols: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for r in 0..rows {
            let row: Vec<f32> = (0..cols)
                .map(|c| ((r * cols + c) as f32 * seed + 0.1).sin() * 0.15)
                .collect();
            out.extend_from_slice(&quantize_q4_k_row(&row).unwrap());
        }
        out
    }

    fn make_vec_f32(val: f32, len: usize) -> Vec<u8> {
        let v: Vec<f32> = (0..len).map(|i| val + (i as f32) * 0.001).collect();
        bytemuck::cast_slice(&v).to_vec()
    }

    #[test]
    fn synthetic_2layer_qwen3_q4k_gpu_matches_cpu_ref() {
        let n_layers = 2usize;
        let hidden = 256usize;
        let inter = 512usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let vocab = 64usize;

        let path = std::env::temp_dir().join("dubu_models_synth_qwen3_q4k.gguf");
        let emb = make_mat_q4k(0.031, vocab, hidden);
        let out_w = make_mat_q4k(0.029, vocab, hidden);
        let out_norm = make_vec_f32(1.0, hidden);

        let mut layer_blobs: Vec<Vec<u8>> = Vec::new();
        for l in 0..n_layers {
            let s = 0.017 + (l as f32) * 0.005;
            layer_blobs.push(make_vec_f32(1.0, hidden)); // attn_norm
            layer_blobs.push(make_mat_q4k(s + 0.001, n_heads * head_dim, hidden)); // q
            layer_blobs.push(make_mat_q4k(s + 0.002, n_kv_heads * head_dim, hidden)); // k
            layer_blobs.push(make_mat_q4k(s + 0.003, n_kv_heads * head_dim, hidden)); // v
            layer_blobs.push(make_vec_f32(1.0, head_dim)); // q_norm
            layer_blobs.push(make_vec_f32(1.0, head_dim)); // k_norm
            layer_blobs.push(make_mat_q4k(s + 0.004, hidden, n_heads * head_dim)); // o
            layer_blobs.push(make_vec_f32(1.0, hidden)); // ffn_norm
            layer_blobs.push(make_mat_q4k(s + 0.005, inter, hidden)); // gate
            layer_blobs.push(make_mat_q4k(s + 0.006, inter, hidden)); // up
            layer_blobs.push(make_mat_q4k(s + 0.007, hidden, inter)); // down
        }

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
        w.add_kv("qwen3.block_count", GgufValue::U32(n_layers as u32));
        w.add_kv("qwen3.embedding_length", GgufValue::U32(hidden as u32));
        w.add_kv("qwen3.feed_forward_length", GgufValue::U32(inter as u32));
        w.add_kv("qwen3.attention.head_count", GgufValue::U32(n_heads as u32));
        w.add_kv(
            "qwen3.attention.head_count_kv",
            GgufValue::U32(n_kv_heads as u32),
        );
        w.add_kv(
            "qwen3.attention.key_length",
            GgufValue::U32(head_dim as u32),
        );
        w.add_kv(
            "qwen3.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        w.add_kv("qwen3.rope.freq_base", GgufValue::F32(1_000_000.0));

        w.add_tensor(
            "token_embd.weight",
            vec![hidden, vocab],
            GgmlType::Q4_K,
            &emb,
        );
        w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::Q4_K, &out_w);
        w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &out_norm);

        for l in 0..n_layers {
            let b = l * 11;
            w.add_tensor(
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden],
                GgmlType::F32,
                &layer_blobs[b],
            );
            w.add_tensor(
                format!("blk.{l}.attn_q.weight"),
                vec![hidden, n_heads * head_dim],
                GgmlType::Q4_K,
                &layer_blobs[b + 1],
            );
            w.add_tensor(
                format!("blk.{l}.attn_k.weight"),
                vec![hidden, n_kv_heads * head_dim],
                GgmlType::Q4_K,
                &layer_blobs[b + 2],
            );
            w.add_tensor(
                format!("blk.{l}.attn_v.weight"),
                vec![hidden, n_kv_heads * head_dim],
                GgmlType::Q4_K,
                &layer_blobs[b + 3],
            );
            w.add_tensor(
                format!("blk.{l}.attn_q_norm.weight"),
                vec![head_dim],
                GgmlType::F32,
                &layer_blobs[b + 4],
            );
            w.add_tensor(
                format!("blk.{l}.attn_k_norm.weight"),
                vec![head_dim],
                GgmlType::F32,
                &layer_blobs[b + 5],
            );
            w.add_tensor(
                format!("blk.{l}.attn_output.weight"),
                vec![n_heads * head_dim, hidden],
                GgmlType::Q4_K,
                &layer_blobs[b + 6],
            );
            w.add_tensor(
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden],
                GgmlType::F32,
                &layer_blobs[b + 7],
            );
            w.add_tensor(
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden, inter],
                GgmlType::Q4_K,
                &layer_blobs[b + 8],
            );
            w.add_tensor(
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden, inter],
                GgmlType::Q4_K,
                &layer_blobs[b + 9],
            );
            w.add_tensor(
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, hidden],
                GgmlType::Q4_K,
                &layer_blobs[b + 10],
            );
        }
        w.write_to(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let cpu_model = CpuReferenceModel::from_gguf(&gguf).unwrap();
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let gpu_model = TransformerModel::from_gguf(
            dev.clone(),
            &gguf,
            &LoadOptions {
                repack_soa: true,
                ..LoadOptions::default()
            },
        )
        .unwrap();

        let kv_cfg = KvCacheConfig::for_model(
            &dev.profile,
            gpu_model.config.n_layers,
            gpu_model.config.n_kv_heads,
            gpu_model.config.head_dim,
            64,
            KvDType::F16,
        )
        .unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut seq = kv.new_sequence(&dev);
        let mut scratch = ExecutionScratch::new(&dev, &gpu_model.config, 8);

        let prompt = [1u32, 7, 13, 42];
        gpu_model
            .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
            .unwrap();
        let gpu_logits = gpu_model.read_logits(&scratch).unwrap();
        let cpu_logits = cpu_model.forward(&prompt);

        let max_err = gpu_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-2,
            "2-layer Qwen3 Q4_K GPU vs CPU max_err={max_err}"
        );

        let gpu_tok = gpu_model.argmax_next_token(&scratch).unwrap();
        let cpu_tok = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(gpu_tok, cpu_tok, "greedy token mismatch");

        // Now verify decode step (pos=4) matches full-sequence CPU ref [1, 7, 13, 42, gpu_tok].
        gpu_model
            .forward_logits_gpu(&[gpu_tok], &mut kv, &mut seq, 4, &mut scratch)
            .unwrap();
        let gpu_next_logits = gpu_model.read_logits(&scratch).unwrap();
        let cpu_next_logits = cpu_model.forward(&[1, 7, 13, 42, gpu_tok]);
        let max_err_dec = gpu_next_logits
            .iter()
            .zip(cpu_next_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_dec < 1e-2, "decode step max_err={max_err_dec}");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn standard_runtime_lora_and_heretic_io_match_merged_cpu_ref() {
        let n_layers = 2usize;
        let hidden = 32usize;
        let inter = 64usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let head_dim = 16usize;
        let vocab = 24usize;
        let dir =
            std::env::temp_dir().join(format!("dubu_heretic_std_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let gen_f32 = |seed: f32, rows: usize, cols: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| ((i as f32) * seed + 0.13).sin() * 0.15)
                .collect()
        };
        let to_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };

        let emb = gen_f32(0.031, vocab, hidden);
        let out_w = gen_f32(0.029, vocab, hidden);
        let out_norm = vec![1.0f32; hidden];

        let r = 2usize;
        let lora_a: Vec<f32> = (0..r * hidden)
            .map(|i| ((i as f32) * 0.19).sin() * 0.2)
            .collect();
        let lora_b: Vec<f32> = (0..hidden * r)
            .map(|i| ((i as f32) * 0.23).cos() * 0.2)
            .collect();
        let lora_alpha = 4.0f32;
        let scale = lora_alpha / (r as f32);

        let write_model = |path: &std::path::Path, merge_l0_o: bool| -> Vec<f32> {
            let mut w = GgufWriter::new();
            w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
            w.add_kv("qwen3.block_count", GgufValue::U32(n_layers as u32));
            w.add_kv("qwen3.embedding_length", GgufValue::U32(hidden as u32));
            w.add_kv("qwen3.feed_forward_length", GgufValue::U32(inter as u32));
            w.add_kv("qwen3.attention.head_count", GgufValue::U32(n_heads as u32));
            w.add_kv(
                "qwen3.attention.head_count_kv",
                GgufValue::U32(n_kv_heads as u32),
            );
            w.add_kv(
                "qwen3.attention.key_length",
                GgufValue::U32(head_dim as u32),
            );
            w.add_kv(
                "qwen3.attention.layer_norm_rms_epsilon",
                GgufValue::F32(1e-6),
            );
            w.add_kv("qwen3.rope.freq_base", GgufValue::F32(10_000.0));
            let emb_b = to_bytes(&emb);
            let out_b = to_bytes(&out_w);
            let on_b = to_bytes(&out_norm);
            let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
            let mut l0_o_base = Vec::new();
            for l in 0..n_layers {
                let s = 0.017 + (l as f32) * 0.011;
                let an = vec![1.0f32; hidden];
                let q = gen_f32(s + 0.001, n_heads * head_dim, hidden);
                let k = gen_f32(s + 0.002, n_kv_heads * head_dim, hidden);
                let v = gen_f32(s + 0.003, n_kv_heads * head_dim, hidden);
                let qn = vec![1.0f32; head_dim];
                let kn = vec![1.0f32; head_dim];
                let mut o = gen_f32(s + 0.004, hidden, n_heads * head_dim);
                if l == 0 {
                    l0_o_base = o.clone();
                    if merge_l0_o {
                        for row in 0..hidden {
                            for col in 0..hidden {
                                let mut d = 0.0f32;
                                for kk in 0..r {
                                    d += lora_b[row * r + kk] * lora_a[kk * hidden + col];
                                }
                                o[row * hidden + col] += scale * d;
                            }
                        }
                    }
                }
                let fnm = vec![1.0f32; hidden];
                let gate = gen_f32(s + 0.005, inter, hidden);
                let up = gen_f32(s + 0.006, inter, hidden);
                let down = gen_f32(s + 0.007, hidden, inter);
                owned.push((
                    format!("blk.{l}.attn_norm.weight"),
                    vec![hidden],
                    to_bytes(&an),
                ));
                owned.push((
                    format!("blk.{l}.attn_q.weight"),
                    vec![hidden, n_heads * head_dim],
                    to_bytes(&q),
                ));
                owned.push((
                    format!("blk.{l}.attn_k.weight"),
                    vec![hidden, n_kv_heads * head_dim],
                    to_bytes(&k),
                ));
                owned.push((
                    format!("blk.{l}.attn_v.weight"),
                    vec![hidden, n_kv_heads * head_dim],
                    to_bytes(&v),
                ));
                owned.push((
                    format!("blk.{l}.attn_q_norm.weight"),
                    vec![head_dim],
                    to_bytes(&qn),
                ));
                owned.push((
                    format!("blk.{l}.attn_k_norm.weight"),
                    vec![head_dim],
                    to_bytes(&kn),
                ));
                owned.push((
                    format!("blk.{l}.attn_output.weight"),
                    vec![n_heads * head_dim, hidden],
                    to_bytes(&o),
                ));
                owned.push((
                    format!("blk.{l}.ffn_norm.weight"),
                    vec![hidden],
                    to_bytes(&fnm),
                ));
                owned.push((
                    format!("blk.{l}.ffn_gate.weight"),
                    vec![hidden, inter],
                    to_bytes(&gate),
                ));
                owned.push((
                    format!("blk.{l}.ffn_up.weight"),
                    vec![hidden, inter],
                    to_bytes(&up),
                ));
                owned.push((
                    format!("blk.{l}.ffn_down.weight"),
                    vec![inter, hidden],
                    to_bytes(&down),
                ));
            }
            w.add_tensor(
                "token_embd.weight",
                vec![hidden, vocab],
                GgmlType::F32,
                &emb_b,
            );
            w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::F32, &out_b);
            w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &on_b);
            for (name, dims, bytes) in &owned {
                w.add_tensor(name.clone(), dims.clone(), GgmlType::F32, bytes.as_slice());
            }
            w.write_to(path).unwrap();
            l0_o_base
        };

        let base_path = dir.join("base.gguf");
        let merged_path = dir.join("merged.gguf");
        let l0_o_base = write_model(&base_path, false);
        let _ = write_model(&merged_path, true);

        let dev = Device::init(BackendPreference::Auto).unwrap();
        let opts_load = LoadOptions {
            repack_soa: false,
            ..LoadOptions::default()
        };
        let base_gguf = GgufFile::open(&base_path).unwrap();
        let merged_gguf = GgufFile::open(&merged_path).unwrap();
        let base_model = TransformerModel::from_gguf(dev.clone(), &base_gguf, &opts_load).unwrap();
        let merged_model =
            TransformerModel::from_gguf(dev.clone(), &merged_gguf, &opts_load).unwrap();

        let targets = base_model.heretic_targets();
        assert_eq!(targets.len(), 4);
        assert_eq!(targets[0].tensor_name, "blk.0.attn_output.weight");
        let (rows, cols, deq) = base_model
            .dequantize_heretic_target("blk.0.attn_output.weight")
            .unwrap();
        assert_eq!((rows, cols), (hidden, hidden));
        assert!(
            deq.iter()
                .zip(&l0_o_base)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
                < 1e-6
        );

        let kv_cfg = KvCacheConfig::for_model(
            &dev.profile,
            base_model.config.n_layers,
            base_model.config.n_kv_heads,
            base_model.config.head_dim,
            32,
            KvDType::F16,
        )
        .unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut seq = kv.new_sequence(&dev);
        let mut scratch = ExecutionScratch::new(&dev, &base_model.config, 8);
        let prompt = [1u32, 3, 5];

        let cap_opts = ScopedForwardOptions {
            capture_embed_hidden: true,
            capture_module_io: true,
            ..ScopedForwardOptions::default()
        };
        let out = base_model
            .forward_scoped_with_lora(&prompt, &mut kv, &mut seq, 0, &mut scratch, &cap_opts, None)
            .unwrap();
        let last_emb = &emb[5 * hidden..6 * hidden];
        let got_emb = out.embed_hidden.expect("embed_hidden missing");
        assert!(
            got_emb
                .iter()
                .zip(last_emb)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
                < 1e-6
        );
        assert_eq!(out.module_io.len(), 4);
        let (mname, mx, my) = &out.module_io[0];
        assert_eq!(mname, "blk.0.attn_output.weight");
        for row in 0..hidden {
            let mut acc = 0.0f32;
            for col in 0..hidden {
                acc += l0_o_base[row * hidden + col] * mx[col];
            }
            assert!(
                (acc - my[row]).abs() < 1e-5,
                "module_io y mismatch row={row}"
            );
        }

        // Runtime LoRA parity vs manually merged model
        let adapter = LoraAdapter::from_host_pairs(
            &dev,
            "test",
            &[HostLoraPair {
                target: "blk.0.attn_output.weight".into(),
                r,
                in_dim: hidden,
                out_dim: hidden,
                alpha: lora_alpha,
                use_rslora: false,
                a_f32: lora_a,
                b_f32: lora_b,
            }],
            LoraDtype::F32,
            LoraExecMode::ScaleFolded,
            1.0,
        )
        .unwrap();
        let mut seq_l = kv.new_sequence(&dev);
        base_model
            .forward_scoped_with_lora(
                &prompt,
                &mut kv,
                &mut seq_l,
                0,
                &mut scratch,
                &ScopedForwardOptions::default(),
                Some(LoraRuntimeContext::Single(&adapter)),
            )
            .unwrap();
        let logits_lora = base_model.read_logits(&scratch).unwrap();

        let mut kv_m = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut seq_m = kv_m.new_sequence(&dev);
        let mut scratch_m = ExecutionScratch::new(&dev, &merged_model.config, 8);
        merged_model
            .forward_logits_gpu(&prompt, &mut kv_m, &mut seq_m, 0, &mut scratch_m)
            .unwrap();
        let logits_merged = merged_model.read_logits(&scratch_m).unwrap();
        let max_err = logits_lora
            .iter()
            .zip(&logits_merged)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "runtime LoRA vs merged logits err={max_err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
