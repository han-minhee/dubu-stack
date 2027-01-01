use dubu_core::gguf::GgufFile;

use crate::models::arch::{
    cpu_load_matrix, cpu_load_vec_any, cpu_matmul, cpu_rms_norm, cpu_rms_norm_no_weight,
    cpu_rope_ex, cpu_sigmoid,
};
use crate::models::config::{ModelConfig, Result};
use crate::models::weights::read_f32_vector;

pub fn cpu_forward_muse_glimmer(
    gguf: &GgufFile,
    cfg: &ModelConfig,
    tokens: &[u32],
) -> Result<Vec<f32>> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.n_heads;
    let nkv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let eps = cfg.rms_norm_eps;
    let post_eps = if cfg.frontier.post_norm_eps > 0.0 {
        cfg.frontier.post_norm_eps
    } else {
        1e-8
    };
    let seq_len = tokens.len();

    let embd = cpu_load_matrix(gguf, "token_embd.weight")?;
    let mut hidden = vec![0.0f32; seq_len * h];
    for (t, &tok) in tokens.iter().enumerate() {
        let row = &embd[tok as usize * h..(tok as usize + 1) * h];
        let normed = if cfg.frontier.embd_rms_norm {
            cpu_rms_norm_no_weight(row, eps)
        } else {
            row.to_vec()
        };
        hidden[t * h..(t + 1) * h].copy_from_slice(&normed);
    }

    for l in 0..cfg.n_layers {
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(l % 4 != 3);
        let attn_norm_w = read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?;
        let wq = cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?;
        let wk = cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?;
        let wv = cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?;
        let wgate = cpu_load_matrix(gguf, &format!("blk.{l}.attn_gate.weight"))?;
        let wo = cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?;
        let qn_w = read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?;
        let kn_w = read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?;
        let attn_post_w = cpu_load_vec_any(
            gguf,
            &[
                &format!("blk.{l}.attn_post_norm.weight"),
                &format!("blk.{l}.post_attention_norm.weight"),
            ],
        )?;
        let ffn_norm_w = read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?;
        let w_fg = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_gate.weight"))?;
        let w_fu = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_up.weight"))?;
        let w_fd = cpu_load_matrix(gguf, &format!("blk.{l}.ffn_down.weight"))?;
        let ffn_post_w = cpu_load_vec_any(
            gguf,
            &[
                &format!("blk.{l}.ffn_post_norm.weight"),
                &format!("blk.{l}.post_ffw_norm.weight"),
            ],
        )?;

        let mut attn_inp = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let n = cpu_rms_norm(&hidden[t * h..(t + 1) * h], &attn_norm_w, eps);
            attn_inp[t * h..(t + 1) * h].copy_from_slice(&n);
        }
        let mut q = cpu_matmul(&attn_inp, &wq, seq_len, q_dim, h);
        let mut k = cpu_matmul(&attn_inp, &wk, seq_len, kv_dim, h);
        let v = cpu_matmul(&attn_inp, &wv, seq_len, kv_dim, h);
        let gate = cpu_matmul(&attn_inp, &wgate, seq_len, q_dim, h);

        for t in 0..seq_len {
            for hi in 0..nh {
                let slice = &mut q[(t * nh + hi) * hd..(t * nh + hi + 1) * hd];
                let n = cpu_rms_norm(slice, &qn_w, eps);
                slice.copy_from_slice(&n);
                if is_swa {
                    cpu_rope_ex(slice, t, hd, 0, cfg.rope_theta, false, false, None);
                }
            }
            for kvi in 0..nkv {
                let slice = &mut k[(t * nkv + kvi) * hd..(t * nkv + kvi + 1) * hd];
                let n = cpu_rms_norm(slice, &kn_w, eps);
                slice.copy_from_slice(&n);
                if is_swa {
                    cpu_rope_ex(slice, t, hd, 0, cfg.rope_theta, false, false, None);
                }
            }
        }

        let scale = 1.0f32 / (hd as f32).sqrt();
        let gqa = nh / nkv;
        let win = if is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        let mut attn_out = vec![0.0f32; seq_len * q_dim];
        for t in 0..seq_len {
            let start_s = if win > 0 {
                t.saturating_sub(win.saturating_sub(1))
            } else {
                0
            };
            for hi in 0..nh {
                let kvi = hi / gqa;
                let q_vec = &q[(t * nh + hi) * hd..(t * nh + hi + 1) * hd];
                let mut scores = Vec::with_capacity(t - start_s + 1);
                let mut max_s = f32::NEG_INFINITY;
                for s in start_s..=t {
                    let k_vec = &k[(s * nkv + kvi) * hd..(s * nkv + kvi + 1) * hd];
                    let dot: f32 = q_vec
                        .iter()
                        .zip(k_vec.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale;
                    max_s = max_s.max(dot);
                    scores.push(dot);
                }
                let sum_exp: f32 = scores.iter().map(|s| (s - max_s).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (idx, s) in (start_s..=t).enumerate() {
                        let p = (scores[idx] - max_s).exp() / sum_exp;
                        acc += p * v[(s * nkv + kvi) * hd + d];
                    }
                    let gi = (t * nh + hi) * hd + d;
                    attn_out[gi] = acc * cpu_sigmoid(gate[gi]);
                }
            }
        }
        let proj = cpu_matmul(&attn_out, &wo, seq_len, h, q_dim);
        for t in 0..seq_len {
            let pn = cpu_rms_norm(&proj[t * h..(t + 1) * h], &attn_post_w, post_eps);
            for d in 0..h {
                hidden[t * h + d] += pn[d];
            }
        }

        let mut ffn_inp = vec![0.0f32; seq_len * h];
        for t in 0..seq_len {
            let n = cpu_rms_norm(&hidden[t * h..(t + 1) * h], &ffn_norm_w, eps);
            ffn_inp[t * h..(t + 1) * h].copy_from_slice(&n);
        }
        let fg = cpu_matmul(&ffn_inp, &w_fg, seq_len, inter, h);
        let fu = cpu_matmul(&ffn_inp, &w_fu, seq_len, inter, h);
        let mut fa = vec![0.0f32; seq_len * inter];
        for i in 0..seq_len * inter {
            fa[i] = fg[i] * cpu_sigmoid(fg[i]) * fu[i];
        }
        let ffn_out = cpu_matmul(&fa, &w_fd, seq_len, h, inter);
        for t in 0..seq_len {
            let pn = cpu_rms_norm(&ffn_out[t * h..(t + 1) * h], &ffn_post_w, post_eps);
            for d in 0..h {
                hidden[t * h + d] += pn[d];
            }
        }
    }

    let out_norm_w = read_f32_vector(gguf, "output_norm.weight")?;
    let output_w = cpu_load_matrix(gguf, "output.weight")?;
    let last_h = cpu_rms_norm(&hidden[(seq_len - 1) * h..seq_len * h], &out_norm_w, eps);
    let mut logits = cpu_matmul(&last_h, &output_w, 1, cfg.vocab_size, h);
    for l in &mut logits {
        *l *= cfg.frontier.logit_scale;
        if cfg.frontier.final_logit_softcap > 0.0 {
            let cap = cfg.frontier.final_logit_softcap;
            *l = cap * (*l / cap).tanh();
        }
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TransformerModel;
    use crate::models::scratch::ExecutionScratch;
    use crate::models::weights::LoadOptions;
    use dubu_core::gguf::{GgmlType, GgufWriter};
    use dubu_kernels::kernels::Device;
    use dubu_kv::kv::{KvDType, PagedKvCache};

    fn pseudo_rand(seed: &mut u64, scale: f32) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
        v * scale
    }

    fn write_f32_bytes(seed: &mut u64, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&pseudo_rand(seed, scale).to_le_bytes());
        }
        out
    }

    fn write_pos_f32_bytes(seed: &mut u64, n: usize, base: f32, spread: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let v = base + pseudo_rand(seed, spread);
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn write_synthetic_muse_glimmer_gguf(tag: &str) -> std::path::PathBuf {
        let n_layers = 4usize;
        let h = 64usize;
        let inter = 128usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 32usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let vocab = 48usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "muse-glimmer");
        w.add_u32("muse-glimmer.block_count", n_layers as u32);
        w.add_u32("muse-glimmer.embedding_length", h as u32);
        w.add_u32("muse-glimmer.feed_forward_length", inter as u32);
        w.add_u32("muse-glimmer.attention.head_count", nh as u32);
        w.add_u32("muse-glimmer.attention.head_count_kv", nkv as u32);
        w.add_u32("muse-glimmer.attention.key_length", hd as u32);
        w.add_u32("muse-glimmer.context_length", 128);
        w.add_u32("muse-glimmer.attention.sliding_window", 3);
        w.add_bool_array(
            "muse-glimmer.attention.sliding_window_pattern",
            &[true, true, true, false],
        );
        w.add_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        w.add_f32("muse-glimmer.rope.freq_base", 500_000.0);
        w.add_f32("muse-glimmer.logit_scale", 0.19611613);
        w.add_f32("muse-glimmer.final_logit_softcapping", 20.0);

        let mut seed = 0x1500_0030_u64;
        let mut blobs: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
        blobs.push((
            "token_embd.weight".into(),
            vec![h, vocab],
            GgmlType::F32,
            write_f32_bytes(&mut seed, vocab * h, 0.4),
        ));
        blobs.push((
            "output_norm.weight".into(),
            vec![h],
            GgmlType::F32,
            write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
        ));
        blobs.push((
            "output.weight".into(),
            vec![h, vocab],
            GgmlType::F32,
            write_f32_bytes(&mut seed, vocab * h, 0.25),
        ));

        for l in 0..n_layers {
            blobs.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.attn_post_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.attn_q_norm.weight"),
                vec![hd],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, hd, 3.87, 0.0),
            ));
            blobs.push((
                format!("blk.{l}.attn_k_norm.weight"),
                vec![hd],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, hd, 1.0, 0.0),
            ));
            blobs.push((
                format!("blk.{l}.attn_q.weight"),
                vec![h, q_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, q_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_k.weight"),
                vec![h, kv_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, kv_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_v.weight"),
                vec![h, kv_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, kv_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_gate.weight"),
                vec![h, q_dim],
                GgmlType::F32,
                write_f32_bytes(&mut seed, q_dim * h, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.attn_output.weight"),
                vec![q_dim, h],
                GgmlType::F32,
                write_f32_bytes(&mut seed, h * q_dim, 0.2),
            ));
            blobs.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.ffn_post_norm.weight"),
                vec![h],
                GgmlType::F32,
                write_pos_f32_bytes(&mut seed, h, 1.0, 0.1),
            ));
            blobs.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![h, inter],
                GgmlType::F32,
                write_f32_bytes(&mut seed, inter * h, 0.15),
            ));
            blobs.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![h, inter],
                GgmlType::F32,
                write_f32_bytes(&mut seed, inter * h, 0.15),
            ));
            blobs.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, h],
                GgmlType::F32,
                write_f32_bytes(&mut seed, h * inter, 0.15),
            ));
        }

        for (name, dims, gtype, bytes) in &blobs {
            w.add_tensor(name, dims.clone(), *gtype, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_muse_glimmer_{tag}_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();
        path
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb + 1e-12)
    }

    #[test]
    fn muse_glimmer_gpu_cpu_parity_prefill_and_decode() -> Result<()> {
        let path = write_synthetic_muse_glimmer_gguf("parity");
        let gguf = GgufFile::open(&path)?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        assert_eq!(cfg.arch, crate::models::config::ModelArch::MuseGlimmer);
        assert!(!cfg.rope_neox);
        assert!(cfg.frontier.embd_rms_norm);
        assert_eq!(
            cfg.frontier.sliding_window_pattern,
            vec![true, true, true, false]
        );

        let dev = Device::init(dubu_kernels::kernels::BackendPreference::Auto).expect("UMA device");
        let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default())?;
        let kv_cfg = model
            .config
            .kv_cache_config(&model.dev.profile, 64, KvDType::F16)?;
        let mut kv = PagedKvCache::new(&model.dev, kv_cfg)?;
        let mut seq = kv.new_sequence(&model.dev);
        let mut scratch = ExecutionScratch::new(&model.dev, &model.config, 16);

        // Multi-token prefill exceeding sliding_window=3 so SWA masking is exercised.
        let prompt = [2u32, 7, 13, 19, 31, 5];
        let cpu_prefill = cpu_forward_muse_glimmer(&gguf, &cfg, &prompt)?;
        model.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)?;
        assert_eq!(seq.seq_len, prompt.len());
        let gpu_prefill = model.read_logits(&scratch)?[..cfg.vocab_size].to_vec();
        let max_abs_prefill = cpu_prefill
            .iter()
            .zip(&gpu_prefill)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_prefill = cosine(&cpu_prefill, &gpu_prefill);
        assert!(
            max_abs_prefill < 1e-3 && cos_prefill > 0.9999,
            "prefill mismatch: max_abs={max_abs_prefill}, cos={cos_prefill}"
        );

        // Autoregressive single-token decode continuing the KV cache via updated seq.seq_len.
        let mut full = prompt.to_vec();
        full.push(11);
        let cpu_decode = cpu_forward_muse_glimmer(&gguf, &cfg, &full)?;
        let dec_pos = seq.seq_len;
        model.forward_logits_gpu(&[11], &mut kv, &mut seq, dec_pos, &mut scratch)?;
        assert_eq!(seq.seq_len, prompt.len() + 1);
        let gpu_decode = model.read_logits(&scratch)?[..cfg.vocab_size].to_vec();
        let max_abs_decode = cpu_decode
            .iter()
            .zip(&gpu_decode)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_decode = cosine(&cpu_decode, &gpu_decode);
        assert!(
            max_abs_decode < 1e-3 && cos_decode > 0.9999,
            "decode mismatch: max_abs={max_abs_decode}, cos={cos_decode}"
        );

        let _ = std::fs::remove_file(path);
        Ok(())
    }
}
