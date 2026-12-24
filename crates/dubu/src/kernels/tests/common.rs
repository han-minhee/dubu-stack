use crate::kernels::*;

pub(super) fn test_device() -> Device {
    Device::init(BackendPreference::Auto)
        .expect("GPU/Compute device required for dubu-kernels tests")
}

pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[allow(non_snake_case)]
pub(super) const fn KvDType_Q4H_words(hd: usize) -> usize {
    let nb = hd.div_ceil(32);
    nb.div_ceil(4) + nb * 4
}
