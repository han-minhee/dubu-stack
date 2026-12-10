/// Standard static sequence-length buckets for CoreML / Apple Neural Engine `.mlmodelc` functions.
pub const ANE_STATIC_BUCKETS: &[usize] = &[1, 64, 128];

/// Required byte alignment per row for zero-copy `IOSurface` <-> ANE / Metal buffer sharing.
pub const IOSURFACE_ROW_ALIGN_BYTES: usize = 64;

/// Compute the `IOSurface`-aligned row stride in bytes for `cols` elements of `elem_bytes` each.
pub fn ane_aligned_stride(cols: usize, elem_bytes: usize) -> usize {
    let raw = cols.saturating_mul(elem_bytes);
    let rem = raw % IOSURFACE_ROW_ALIGN_BYTES;
    if rem == 0 {
        raw.max(IOSURFACE_ROW_ALIGN_BYTES)
    } else {
        raw + (IOSURFACE_ROW_ALIGN_BYTES - rem)
    }
}

/// Select the smallest static CoreML ANE prefill/decode bucket `>= seq_len`.
pub fn select_ane_bucket(seq_len: usize) -> Option<usize> {
    ANE_STATIC_BUCKETS.iter().copied().find(|&b| b >= seq_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iosurface_stride_and_buckets() {
        assert_eq!(ane_aligned_stride(1, 2), 64);
        assert_eq!(ane_aligned_stride(32, 2), 64);
        assert_eq!(ane_aligned_stride(33, 2), 128);
        assert_eq!(ane_aligned_stride(2048, 2), 4096);
        assert_eq!(select_ane_bucket(1), Some(1));
        assert_eq!(select_ane_bucket(40), Some(64));
        assert_eq!(select_ane_bucket(128), Some(128));
        assert_eq!(select_ane_bucket(256), None);
    }
}
