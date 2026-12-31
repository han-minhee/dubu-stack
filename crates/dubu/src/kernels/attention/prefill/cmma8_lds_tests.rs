use super::*;
use crate::kernels::backend::{BackendPreference, Device};

#[test]
fn apple_cmma8_prefill_fits_within_32kib_ceiling() {
    for hd in [64usize, 128, 256, 512] {
        assert!(
            cmma8_flash_attn_required_lds(hd) <= 32 * 1024,
            "head_dim={hd} must fit within Apple Silicon 32 KiB threadgroup memory"
        );
    }
    assert_eq!(cmma8_flash_attn_required_lds(96), usize::MAX);
}

#[test]
fn gpu_flash_attention_prefill_cmma8_hd512_matches_cpu_ref() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
        return;
    }
    let batch = 16usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 512usize;
    let block_size = 16usize;
    let row_stride_u32 = head_dim / 2;

    let q: Vec<f32> = (0..batch * n_heads * head_dim)
        .map(|i| ((i as f32) * 0.031).sin() * 0.25)
        .collect();
    let k_f16: Vec<f16> = (0..batch * n_kv_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.019).cos() * 0.25))
        .collect();
    let v_f16: Vec<f16> = (0..batch * n_kv_heads * head_dim)
        .map(|i| f16::from_f32(((i as f32) * 0.027).sin() * 0.25))
        .collect();
    let pack_f16_u32 = |vals: &[f16]| -> Vec<u32> {
        vals.as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0].to_bits() as u32) | ((c[1].to_bits() as u32) << 16))
            .collect()
    };
    let block_table: Vec<u32> = (0..batch.div_ceil(block_size) as u32).collect();
    let gq = dev.create_f32(&q);
    let gbt = dev.create_u32(&block_table);
    let gk = dev.create_u32(&pack_f16_u32(&k_f16));
    let gv = dev.create_u32(&pack_f16_u32(&v_f16));
    let gout = dev.empty_f32(batch * n_heads * head_dim);

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    flash_attention_ex(
        &dev,
        &gq,
        &gbt,
        &gk,
        &gv,
        &gout,
        0,
        batch,
        n_heads,
        n_kv_heads,
        head_dim,
        block_size,
        row_stride_u32,
        false,
        AttnConfig::standard(head_dim),
    );
    let got = dev.read_f32(&gout).unwrap();

    let gqa = n_heads / n_kv_heads;
    let mut max_diff = 0.0f32;
    for b in 0..batch {
        for h in 0..n_heads {
            let kv_h = h / gqa;
            let mut scores = vec![0.0f32; b + 1];
            let mut max_s = f32::NEG_INFINITY;
            for (t, sc_slot) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let qv = f16::from_f32(q[(b * n_heads + h) * head_dim + d]).to_f32();
                    let kv = k_f16[(t * n_kv_heads + kv_h) * head_dim + d].to_f32();
                    dot += qv * kv;
                }
                *sc_slot = dot * scale;
                max_s = max_s.max(*sc_slot);
            }
            let mut denom = 0.0f32;
            let probs: Vec<f32> = scores
                .iter()
                .map(|&s| {
                    let p = (s - max_s).exp();
                    denom += p;
                    p
                })
                .collect();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (t, &p) in probs.iter().enumerate() {
                    acc += p * v_f16[(t * n_kv_heads + kv_h) * head_dim + d].to_f32();
                }
                let exp = acc / denom;
                let actual = got[(b * n_heads + h) * head_dim + d];
                max_diff = max_diff.max((actual - exp).abs());
            }
        }
    }
    assert!(
        max_diff < 2e-3,
        "flash_attention_prefill_cmma8_hd512 max_diff={max_diff}"
    );
}
