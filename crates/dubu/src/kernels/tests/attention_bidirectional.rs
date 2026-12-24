use super::common::*;
use crate::kernels::attention;

#[allow(clippy::too_many_arguments)]
fn cpu_bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    m_q: usize,
    m_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m_q * n_heads * head_dim];
    let gqa = n_heads / n_kv_heads;
    for qi in 0..m_q {
        for h in 0..n_heads {
            let kv_h = h / gqa;
            let q_row = &q[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
            let mut scores = vec![0.0f32; m_kv];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..m_kv {
                let k_row = &k
                    [(ki * n_kv_heads + kv_h) * head_dim..(ki * n_kv_heads + kv_h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let s = dot * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_d = 1.0 / denom;
            let out_row =
                &mut out[(qi * n_heads + h) * head_dim..(qi * n_heads + h + 1) * head_dim];
            for (ki, &p) in scores.iter().enumerate() {
                let w = p * inv_d;
                let v_row = &v
                    [(ki * n_kv_heads + kv_h) * head_dim..(ki * n_kv_heads + kv_h + 1) * head_dim];
                for d in 0..head_dim {
                    out_row[d] += w * v_row[d];
                }
            }
        }
    }
    out
}

#[test]
fn gpu_bidirectional_flash_attention_mha_and_gqa_parity() {
    let dev = test_device();
    let cases = [
        // (m_q, m_kv, n_heads, n_kv_heads, head_dim)
        (64, 64, 4, 4, 128), // Flux 3 MHA self-attn shape
        (65, 37, 8, 2, 128), // Krea 2 GQA cross-attn (odd non-tile lengths)
        (32, 48, 4, 2, 64),  // head_dim=64 GQA
    ];
    for (m_q, m_kv, n_heads, n_kv_heads, head_dim) in cases {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..m_q * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.6)
            .collect();
        let k: Vec<f32> = (0..m_kv * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.023).cos() * 0.6)
            .collect();
        let v: Vec<f32> = (0..m_kv * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();

        let gq = dev.create_f32(&q);
        let gk = dev.create_f32(&k);
        let gv = dev.create_f32(&v);
        let gout = dev.empty_f32(m_q * n_heads * head_dim);

        attention::bidirectional_flash_attention(
            &dev, &gq, &gk, &gv, &gout, m_q, m_kv, n_heads, n_kv_heads, head_dim, scale,
        );

        let gpu = dev.read_f32(&gout).unwrap();
        let cpu = cpu_bidirectional_attention(
            &q, &k, &v, m_q, m_kv, n_heads, n_kv_heads, head_dim, scale,
        );
        let max_err = gpu
            .iter()
            .zip(cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = if dev.supports_cmma_f16_f32 {
            1e-2
        } else {
            1e-4
        };
        assert!(
            max_err < tol,
            "case ({m_q},{m_kv},{n_heads},{n_kv_heads},{head_dim}): max_err={max_err} >= tol={tol}"
        );
    }
}
