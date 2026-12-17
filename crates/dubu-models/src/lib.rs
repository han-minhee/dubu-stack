pub mod arch;
pub mod config;
pub mod cpu_ref;
pub mod dist;
pub mod lora;
pub mod model;
pub mod npu_bridge;
pub mod scope;
pub mod scratch;
pub mod weights;

pub use arch::gemma4::Gemma4DecodeProfile;
pub use arch::hy4_flash::Hy4FlashDecodeProfile;
pub use arch::minimax_m3::MiniMaxM3DecodeProfile;
pub use arch::qwen4::Qwen4DecodeProfile;
pub use config::{FfnActivation, FrontierConfig, ModelArch, ModelConfig, ModelError, Result};
pub use cpu_ref::CpuReferenceModel;
pub use dist::DistContext;
pub use lora::{
    LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
    generate_synthetic_lora_gguf, generate_synthetic_lora_peft,
};
pub use model::TransformerModel;
pub use scope::{
    LayerOpBreakdown, LayerSpec, ScopedForwardOptions, ScopedForwardOutput, ScopedForwardProfile,
};
pub use scratch::{ExecutionScratch, MAX_SPEC_VERIFY_K, WeightMatrix};
pub use weights::{
    ColdExpertSsdRuntime, ExpertWeights, FfnWeights, LayerWeights, LoadOptions,
    ModelWeightsVariant, TransformerWeights,
};

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::quantize_q4_k_row;
    use dubu_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
    use dubu_kernels::{BackendPreference, UmaDevice};
    use dubu_kv::{KvCacheConfig, KvDType, PagedKvCache};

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
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let gpu_model = TransformerModel::from_gguf(
            dev.clone(),
            &gguf,
            &LoadOptions {
                repack_soa: true,
                use_cache: false,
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
}
