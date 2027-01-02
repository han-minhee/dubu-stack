#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QnnSessionKind {
    Single,
    Dual,
    Q4Nbits { block_size: usize },
    Q8W8a8,
}

/// Dynamic-input graph cache key (no weight hash needed: ONNX graphs take weights as runtime inputs).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QnnSessionKey {
    kind: QnnSessionKind,
    m: usize,
    k: usize,
    n: usize,
    perf_profile: u8,
}

#[allow(dead_code)]
fn current_qnn_power_profile_id() -> u8 {
    match crate::npu::backend::active_npu_power_profile() {
        dubu_core::core::NpuPowerProfile::Eco => 0,
        dubu_core::core::NpuPowerProfile::MaxEfficiency => 1,
        dubu_core::core::NpuPowerProfile::Balanced => 2,
        dubu_core::core::NpuPowerProfile::MaxPerf => 3,
    }
}

#[allow(dead_code)]
fn qnn_power_profile_tag(id: u8) -> &'static str {
    match id {
        0 => "eco",
        1 => "maxeff",
        3 => "maxperf",
        _ => "balanced",
    }
}

#[allow(dead_code)]
pub fn quant_graphs_enabled_from_val(val: Option<&str>) -> bool {
    val != Some("0")
}

#[allow(dead_code)]
pub fn quant_graphs_enabled() -> bool {
    crate::npu::backend::quant_graphs_enabled()
}

#[allow(dead_code)]
pub fn make_q4_zero_points(rows: usize, n_blocks: usize) -> Vec<u8> {
    // Two unsigned 4-bit zero-points (value 8 for Q4_0 offset-8 signed [-8..=7]) per byte.
    vec![0x88u8; rows * n_blocks.div_ceil(2)]
}

#[allow(dead_code)]
pub fn dequant_q4_packed_to_f16_kn(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> crate::npu::error::Result<Vec<u16>> {
    use crate::npu::error::NpuError;

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let need_w = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 scale buffer size overflow".into()))?;
    if w_q4_packed.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q4 buffer too small for [{rows}x{cols}] block_size={bs}: got w={} (need {need_w}), s={} (need {need_s})",
            w_q4_packed.len(),
            w_scales_f16.len()
        )));
    }

    let w_kn = crate::npu::backend::dequant_q4_packed_to_f16_kn_tiled(
        w_q4_packed,
        w_scales_f16,
        cols,
        rows,
        bs,
    );
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn dequant_q8_to_f16_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> crate::npu::error::Result<Vec<u16>> {
    use crate::npu::error::NpuError;

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}: got w={} (need {need_w}), s={} (need {need_s})",
            w_q8.len(),
            w_scales_f16.len()
        )));
    }

    let w_kn = crate::npu::backend::dequant_q8_to_f16_kn_tiled(w_q8, w_scales_f16, cols, rows, bs);
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn pack_w8_weights_per_channel_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> crate::npu::error::Result<(Vec<i8>, Vec<u16>)> {
    use crate::npu::error::NpuError;
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let mut w_q_kn = vec![0i8; cols * rows];
    let mut w_scale_n = vec![0u16; rows];
    if n_blocks == 1 {
        for r in 0..rows {
            w_scale_n[r] = w_scales_f16[r];
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            for c in 0..cols {
                w_q_kn[c * rows + r] = src_row[c];
            }
        }
    } else {
        // Requantize block-scaled rows into per-output-channel INT8 for `DequantizeLinear(axis=1)`.
        for r in 0..rows {
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            let s_row = &w_scales_f16[r * n_blocks..(r + 1) * n_blocks];
            let mut max_abs = 0.0f32;
            for (c, &q) in src_row.iter().enumerate() {
                let d = f16_bits_to_f32(s_row[c / bs]);
                max_abs = max_abs.max((d * (q as f32)).abs());
            }
            if max_abs > 0.0 && max_abs.is_finite() {
                let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
                let s = f16_bits_to_f32(s_bits);
                let inv = 1.0 / s;
                w_scale_n[r] = s_bits;
                for (c, &q) in src_row.iter().enumerate() {
                    let v = f16_bits_to_f32(s_row[c / bs]) * (q as f32);
                    w_q_kn[c * rows + r] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    Ok((w_q_kn, w_scale_n))
}

#[allow(dead_code)]
pub fn quantize_activations_per_row_i8(
    x_f32: &[f32],
    m: usize,
    bucket_m: usize,
    k: usize,
) -> (Vec<i8>, Vec<u16>) {
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};

    let mut x_q = vec![0i8; bucket_m * k];
    let mut x_scale = vec![0u16; bucket_m];
    for r in 0..m {
        let src = &x_f32[r * k..(r + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_abs > 0.0 && max_abs.is_finite() {
            let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
            let s = f16_bits_to_f32(s_bits);
            let inv = 1.0 / s;
            x_scale[r] = s_bits;
            let dst = &mut x_q[r * k..(r + 1) * k];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (x_q, x_scale)
}

/// Fallback VTCM size only used when neither a runtime request, a reported VTCM value
/// (`DUBU_QNN_VTCM_MB`), nor a known `htp_arch` generation supplies the hardware budget.
pub const QNN_VTCM_FALLBACK_MB: usize = 8;
/// Maximum canonical zero-spill Dual-HMX tile dimension (`1024 x 1024` FP16 = 2 MiB/tile).
pub const QNN_VTCM_TILE_MAX_DIM: usize = 1024;
/// Minimum canonical tile dimension when a very small VTCM budget is reported.
pub const QNN_VTCM_TILE_MIN_DIM: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QnnVtcmSource {
    /// Explicit `vtcm_mb` request (`> 0`) passed to the QNN HTP provider.
    Requested,
    /// Runtime-reported VTCM size supplied via `DUBU_QNN_VTCM_MB`.
    ReportedEnv,
    /// Known Hexagon HTP architecture default (V81/V79/V75/V73/V69/V68).
    ArchDefault,
    /// Safe 8 MiB fallback when the hardware is unknown.
    Fallback,
}

/// Dynamically resolved QNN HTP VTCM budget and zero-spill tile dimensions.
///
/// The host-side zero-spill weight threshold is derived from the resolved VTCM size with a 50%
/// safety margin for activations, double-buffer scratch, and compiler layout overhead instead of
/// hard-coding an 8 MiB VTCM / 4 MiB weight constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QnnVtcmBudget {
    pub arch: Option<&'static str>,
    pub requested_vtcm_mb: usize,
    pub reported_vtcm_mb: Option<usize>,
    pub resolved_vtcm_mb: usize,
    pub source: QnnVtcmSource,
    pub direct_weight_budget_bytes: usize,
    pub tile_k: usize,
    pub tile_n: usize,
}

/// Zero-spill weight payload budget for a given VTCM size (bytes).
///
/// Reserves half of VTCM for activations, double-buffer scratch, and compiler workspace, so
/// 4 MiB -> 2 MiB, 8 MiB -> 4 MiB, and 16 MiB -> 8 MiB weight budgets.
pub fn zero_spill_weight_budget_bytes_for_vtcm_mb(vtcm_mb: usize) -> usize {
    let vtcm_bytes = vtcm_mb.max(1).saturating_mul(1024 * 1024);
    (vtcm_bytes / 2).max(256 * 1024)
}

/// Pick the largest power-of-two tile dimension in `[128, 1024]` whose paired Dual-HMX tiles
/// (`2 * tile^2 * sizeof(u16)`) fit within the zero-spill weight budget.
pub fn qnn_tile_dim_for_weight_budget(weight_budget_bytes: usize) -> usize {
    let mut tile = QNN_VTCM_TILE_MAX_DIM;
    while tile > QNN_VTCM_TILE_MIN_DIM {
        let pair_bytes = 4usize.saturating_mul(tile).saturating_mul(tile);
        if pair_bytes <= weight_budget_bytes {
            break;
        }
        tile /= 2;
    }
    tile
}

/// Default VTCM MiB for a detected HTP architecture generation (V81/V79/V75 -> 8 MiB).
pub fn arch_default_vtcm_mb(arch: Option<&str>) -> Option<usize> {
    match arch {
        Some("81") | Some("79") | Some("75") => Some(8),
        Some("73") | Some("69") => Some(4),
        Some("68") => Some(2),
        _ => None,
    }
}

impl QnnVtcmBudget {
    pub fn resolve(
        arch: Option<&'static str>,
        requested_vtcm_mb: usize,
        reported_vtcm_mb: Option<usize>,
    ) -> Self {
        let reported_vtcm_mb = reported_vtcm_mb.filter(|&mb| mb > 0);
        let (resolved_vtcm_mb, source) = if requested_vtcm_mb > 0 {
            (requested_vtcm_mb, QnnVtcmSource::Requested)
        } else if let Some(mb) = reported_vtcm_mb {
            (mb, QnnVtcmSource::ReportedEnv)
        } else if let Some(mb) = arch_default_vtcm_mb(arch) {
            (mb, QnnVtcmSource::ArchDefault)
        } else {
            (QNN_VTCM_FALLBACK_MB, QnnVtcmSource::Fallback)
        };
        let direct_weight_budget_bytes =
            zero_spill_weight_budget_bytes_for_vtcm_mb(resolved_vtcm_mb);
        let tile = qnn_tile_dim_for_weight_budget(direct_weight_budget_bytes);
        Self {
            arch,
            requested_vtcm_mb,
            reported_vtcm_mb,
            resolved_vtcm_mb,
            source,
            direct_weight_budget_bytes,
            tile_k: tile,
            tile_n: tile,
        }
    }

    pub fn from_env(arch: Option<&'static str>, requested_vtcm_mb: usize) -> Self {
        let reported = std::env::var("DUBU_QNN_VTCM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        Self::resolve(arch, requested_vtcm_mb, reported)
    }

    pub fn source_label(self) -> &'static str {
        match self.source {
            QnnVtcmSource::Requested => "requested",
            QnnVtcmSource::ReportedEnv => "reported_env",
            QnnVtcmSource::ArchDefault => "arch_default",
            QnnVtcmSource::Fallback => "fallback",
        }
    }
}

#[cfg(target_os = "windows")]
pub mod windows_ort_qnn;

#[cfg(test)]
mod tests;
