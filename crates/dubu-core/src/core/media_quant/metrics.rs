//! Distortion metrics (PSNR/SQNR/max error) and symmetric per-row W4 reference codec.

use anyhow::{Result, ensure};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, Default)]
/// Aggregate distortion sums over a reference/reconstructed FP32 pair.
pub struct DistortionStats {
    pub sum_err2: f64,
    pub sum_sig2: f64,
    pub max_ref: f64,
    pub max_abs_err: f32,
}

/// Compute distortion sums with one parallel fold over reference/reconstructed FP32 tensors.
pub fn distortion_stats(reference: &[f32], reconstructed: &[f32]) -> Result<DistortionStats> {
    ensure!(
        reference.len() == reconstructed.len(),
        "distortion inputs differ in length: {} vs {}",
        reference.len(),
        reconstructed.len()
    );
    if reference.is_empty() {
        return Ok(DistortionStats::default());
    }
    let (sum_err2, sum_sig2, max_ref, max_err) = reference
        .par_iter()
        .zip(reconstructed.par_iter())
        .fold(
            || (0.0f64, 0.0f64, 0.0f64, 0.0f32),
            |(e2, s2, mr, me), (&r, &q)| {
                let diff = (r - q) as f64;
                let rf = r as f64;
                (
                    e2 + diff * diff,
                    s2 + rf * rf,
                    mr.max(rf.abs()),
                    me.max((r - q).abs()),
                )
            },
        )
        .reduce(
            || (0.0, 0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2), a.3.max(b.3)),
        );
    Ok(DistortionStats {
        sum_err2,
        sum_sig2,
        max_ref,
        max_abs_err: max_err,
    })
}

/// Derive `(psnr_db, sqnr_db, max_abs_err)` from aggregate distortion sums.
pub fn distortion_metrics_from_stats(stats: &DistortionStats, len: usize) -> (f64, f64, f32) {
    if len == 0 {
        return (f64::INFINITY, f64::INFINITY, 0.0);
    }
    let mse = stats.sum_err2 / (len as f64);
    let psnr = if mse <= 1e-30 {
        120.0
    } else {
        let peak = stats.max_ref.max(1e-12);
        20.0 * peak.log10() - 10.0 * mse.log10()
    };
    let sqnr = if stats.sum_err2 <= 1e-30 {
        120.0
    } else {
        10.0 * (stats.sum_sig2.max(1e-30) / stats.sum_err2).log10()
    };
    (psnr, sqnr, stats.max_abs_err)
}

/// Compute `(psnr_db, sqnr_db, max_abs_err)` between reference and reconstructed FP32 tensors.
pub fn distortion_metrics(reference: &[f32], reconstructed: &[f32]) -> Result<(f64, f64, f32)> {
    let stats = distortion_stats(reference, reconstructed)?;
    Ok(distortion_metrics_from_stats(&stats, reference.len()))
}

/// Quantize a matrix to symmetric signed INT4 (`[-7, 7]`), packed two nibbles per byte with
/// per-row FP32 scales. Even columns occupy the low nibble and odd columns the high nibble;
/// an odd final column pads the high nibble with zero.
pub fn quantize_w4_symmetric_per_row(
    residual: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    ensure!(cols > 0, "W4 quantization requires cols > 0");
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("W4 shape {rows}x{cols} overflow"))?;
    ensure!(
        residual.len() == expected,
        "W4 residual length {} != rows({rows}) * cols({cols})",
        residual.len()
    );
    ensure!(
        residual.iter().all(|v| v.is_finite()),
        "W4 residual contains NaN/Inf"
    );
    let packed_cols = cols.div_ceil(2);
    let packed_len = rows
        .checked_mul(packed_cols)
        .ok_or_else(|| anyhow::anyhow!("W4 packed shape overflow"))?;
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; rows];

    packed
        .par_chunks_mut(packed_cols)
        .zip(scales.par_iter_mut())
        .enumerate()
        .try_for_each(|(r, (packed_row, scale_slot))| -> Result<()> {
            let row = &residual[r * cols..(r + 1) * cols];
            let max_abs = row.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = (max_abs / 7.0).max(1e-12);
            let inv_scale = 1.0 / scale;
            *scale_slot = scale;
            for (c, &value) in row.iter().enumerate() {
                let q = (value * inv_scale).round().clamp(-7.0, 7.0) as i8;
                let nibble = (q & 0x0F) as u8;
                let byte = &mut packed_row[c / 2];
                if c.is_multiple_of(2) {
                    *byte |= nibble;
                } else {
                    *byte |= nibble << 4;
                }
            }
            Ok(())
        })?;
    Ok((packed, scales))
}

/// Dequantize symmetric signed INT4 (`[-7, 7]`, two nibbles per byte) with per-row FP32 scales.
pub fn dequantize_w4_symmetric_per_row(
    packed: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(cols > 0, "W4 dequantization requires cols > 0");
    let packed_cols = cols.div_ceil(2);
    let expected_packed = rows
        .checked_mul(packed_cols)
        .ok_or_else(|| anyhow::anyhow!("W4 packed shape overflow"))?;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("W4 shape {rows}x{cols} overflow"))?;
    ensure!(
        packed.len() == expected_packed,
        "W4 packed length {} != rows({rows}) * packed_cols({packed_cols})",
        packed.len()
    );
    ensure!(
        scales.len() == rows,
        "W4 scale length {} != rows({rows})",
        scales.len()
    );
    ensure!(
        scales.iter().all(|s| s.is_finite()),
        "W4 scales contain NaN/Inf"
    );
    let mut out = vec![0.0f32; expected];
    out.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(r, row_out)| {
            let scale = scales[r];
            let packed_row = &packed[r * packed_cols..(r + 1) * packed_cols];
            for (c, dst) in row_out.iter_mut().enumerate() {
                let byte = packed_row[c / 2];
                let nibble = if c.is_multiple_of(2) {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let q = ((nibble << 4) as i8) >> 4;
                *dst = (q as f32) * scale;
            }
        });
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "W4 dequantization overflowed to non-finite values"
    );
    Ok(out)
}
