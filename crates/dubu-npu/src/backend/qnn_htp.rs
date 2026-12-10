use dubu_core::f16_bits_to_f32;

use crate::error::{NpuError, Result};

/// Standard static sequence-length buckets used for AOT QNN HTP graph compilation.
pub const QNN_STATIC_BUCKETS: &[usize] = &[1, 16, 32, 64, 128, 256];

/// Select the smallest static QNN HTP shape bucket `>= seq_len`, or `None` if a dynamic chunking loop
/// must split `seq_len` into `128`-token tiles first.
pub fn select_static_bucket(seq_len: usize) -> Option<usize> {
    QNN_STATIC_BUCKETS.iter().copied().find(|&b| b >= seq_len)
}

/// QNN-friendly symmetric INT8 weight + f32 per-block/channel scale tensor pack extracted from DUBU `Q8_0SoA`.
#[derive(Debug, Clone, PartialEq)]
pub struct QnnPackedW8 {
    pub rows: usize,
    pub cols: usize,
    pub weights_i8: Vec<i8>,
    pub block_scales_f32: Vec<f32>,
}

/// QNN-friendly symmetric INT4 nibble weight (2 weights per byte, offset-free `-8..=7`) + f32 scale tensor
/// extracted from DUBU `Q4_0SoA`.
#[derive(Debug, Clone, PartialEq)]
pub struct QnnPackedW4 {
    pub rows: usize,
    pub cols: usize,
    pub nibbles_u8: Vec<u8>,
    pub block_scales_f32: Vec<f32>,
}

/// Repack DUBU `Q8_0SoA` (`qs_u32`, `scales_u32`) into contiguous row-major `i8` + `f32` block scales
/// ready for QNN HTP `Qnn_Tensor_t` upload.
pub fn pack_q8_0_for_qnn(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Result<QnnPackedW8> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "QNN Q8_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if qs_row_stride_u32 < blocks_per_row * 8
        || scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * qs_row_stride_u32
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q8_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut weights_i8 = Vec::with_capacity(rows * cols);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * qs_row_stride_u32..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f32.push(f16_bits_to_f32(s_bits));
            for w in 0..8 {
                let bytes = q_row[b * 8 + w].to_le_bytes();
                for byte in bytes {
                    weights_i8.push(byte as i8);
                }
            }
        }
    }

    Ok(QnnPackedW8 {
        rows,
        cols,
        weights_i8,
        block_scales_f32,
    })
}

/// Repack DUBU `Q4_0SoA` (`qs_u32`, `scales_u32`) into sequential `QnnPackedW4` nibbles where adjacent
/// columns `(2k, 2k+1)` share one byte in QNN HTP packed `QNN_DATATYPE_SFIXED_POINT_4` order.
pub fn pack_q4_0_for_qnn(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Result<QnnPackedW4> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "QNN Q4_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * blocks_per_row * 4
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q4_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut nibbles_u8 = vec![0u8; rows * (cols / 2)];
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * blocks_per_row * 4..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        let dst_row = &mut nibbles_u8[r * (cols / 2)..(r + 1) * (cols / 2)];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f32.push(f16_bits_to_f32(s_bits));

            // Reorder GGML split-half nibbles (0..16 in low nibbles, 16..32 in high nibbles)
            // into sequential pairs (2k, 2k+1) for QNN HTP.
            let mut vals = [0u8; 32];
            for w in 0..4 {
                let bytes = q_row[b * 4 + w].to_le_bytes();
                for (j, byte) in bytes.into_iter().enumerate() {
                    let idx = w * 4 + j;
                    vals[idx] = byte & 0x0F;
                    vals[idx + 16] = byte >> 4;
                }
            }
            let dst_blk = &mut dst_row[b * 16..(b + 1) * 16];
            for k in 0..16 {
                dst_blk[k] = (vals[k * 2] & 0x0F) | ((vals[k * 2 + 1] & 0x0F) << 4);
            }
        }
    }

    Ok(QnnPackedW4 {
        rows,
        cols,
        nibbles_u8,
        block_scales_f32,
    })
}

/// Probe `QnnInterface_getProviders` version info on Windows if `QnnHtp.dll` is present.
#[cfg(target_os = "windows")]
pub fn query_qnn_api_version(dll_path: &std::path::Path) -> Result<(u32, u32, u32)> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;

    #[repr(C)]
    struct QnnVersion {
        major: u32,
        minor: u32,
        patch: u32,
    }
    #[repr(C)]
    struct QnnInterfaceHeader {
        api_version: QnnVersion,
    }

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    unsafe extern "system" {
        fn LoadLibraryExW(
            lpLibFileName: *const u16,
            hFile: *mut core::ffi::c_void,
            dwFlags: u32,
        ) -> *mut core::ffi::c_void;
        fn GetProcAddress(
            hModule: *mut core::ffi::c_void,
            lpProcName: *const core::ffi::c_char,
        ) -> *mut core::ffi::c_void;
        fn FreeLibrary(hLibModule: *mut core::ffi::c_void) -> i32;
    }

    type GetProvidersFn = unsafe extern "C" fn(
        provider_list: *mut *const *const QnnInterfaceHeader,
        num: *mut u32,
    ) -> u32;

    let wide: Vec<u16> = OsStr::new(dll_path)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let handle = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            core::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    };
    if handle.is_null() {
        return Err(NpuError::RuntimeLoad(format!(
            "failed to load {}",
            dll_path.display()
        )));
    }
    let sym = unsafe { GetProcAddress(handle, c"QnnInterface_getProviders".as_ptr()) };
    if sym.is_null() {
        unsafe {
            let _ = FreeLibrary(handle);
        }
        return Err(NpuError::RuntimeLoad(
            "QnnInterface_getProviders symbol missing".into(),
        ));
    }

    let get_providers: GetProvidersFn = unsafe { core::mem::transmute(sym) };
    let mut list: *const *const QnnInterfaceHeader = core::ptr::null();
    let mut num: u32 = 0;
    let rc = unsafe { get_providers(&raw mut list, &raw mut num) };
    let version = if rc == 0 && num > 0 && !list.is_null() {
        let first = unsafe { *list };
        if !first.is_null() {
            let v = unsafe { &(*first).api_version };
            Ok((v.major, v.minor, v.patch))
        } else {
            Err(NpuError::RuntimeLoad("null QNN provider entry".into()))
        }
    } else {
        Err(NpuError::RuntimeLoad(format!(
            "QnnInterface_getProviders returned status {rc} (count={num})"
        )))
    };
    unsafe {
        let _ = FreeLibrary(handle);
    }
    version
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::{quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0};

    #[test]
    fn qnn_bucket_selection_and_packing() {
        assert_eq!(select_static_bucket(1), Some(1));
        assert_eq!(select_static_bucket(64), Some(64));
        assert_eq!(select_static_bucket(100), Some(128));
        assert_eq!(select_static_bucket(512), None);

        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();
        let raw_q8 = quantize_q8_0_row(&src).unwrap();
        let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
        let packed_w8 = pack_q8_0_for_qnn(
            &rep_q8.qs,
            &rep_q8.scales,
            1,
            64,
            16,
            rep_q8.scales_per_row_u32,
        )
        .unwrap();
        assert_eq!(packed_w8.weights_i8.len(), 64);
        assert_eq!(packed_w8.block_scales_f32.len(), 2);

        let raw_q4 = quantize_q4_0_row(&src).unwrap();
        let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
        let packed_w4 =
            pack_q4_0_for_qnn(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32)
                .unwrap();
        assert_eq!(packed_w4.nibbles_u8.len(), 32);
        assert_eq!(packed_w4.block_scales_f32.len(), 2);
    }
}
