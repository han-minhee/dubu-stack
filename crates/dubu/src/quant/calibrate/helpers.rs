pub(super) fn normalize_base_name(name: &str) -> String {
    name.trim()
        .strip_suffix(".weight")
        .unwrap_or(name.trim())
        .to_owned()
}

pub(super) fn parse_layer_idx(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")
        .and_then(|s| s.split('.').next())
        .and_then(|s| s.parse::<usize>().ok())
}

pub(super) fn is_super_weight_candidate_name(name: &str) -> bool {
    name.contains("ffn_down")
        || name.contains("attn_output")
        || name.contains("ssm_out")
        || name.contains("linear_attn.out_proj")
}

pub(super) fn l2_norm_f32(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| {
            let xf = x as f64;
            if xf.is_finite() { xf * xf } else { 0.0 }
        })
        .sum::<f64>()
        .sqrt()
}

pub(super) fn peak_to_rms_f32(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut sq = 0.0f64;
    let mut peak = 0.0f64;
    for &x in v {
        if x.is_finite() {
            let a = (x as f64).abs();
            sq += a * a;
            if a > peak {
                peak = a;
            }
        }
    }
    let rms = (sq / v.len() as f64).sqrt();
    if rms <= 1e-12 { 0.0 } else { peak / rms }
}

pub(super) fn delta_norm_and_peak_rms(prev: &[f32], cur: &[f32]) -> (f64, f64) {
    let n = prev.len().min(cur.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut sq = 0.0f64;
    let mut peak = 0.0f64;
    for i in 0..n {
        let d = ((cur[i] - prev[i]) as f64).abs();
        if d.is_finite() {
            sq += d * d;
            if d > peak {
                peak = d;
            }
        }
    }
    let norm = sq.sqrt();
    let rms = (sq / n as f64).sqrt();
    let peak_rms = if rms <= 1e-12 { 0.0 } else { peak / rms };
    (norm, peak_rms)
}
