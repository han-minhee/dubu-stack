use crate::npu::error::{NpuError, Result};
use dubu_core::core::f16_bits_to_f32;

/// Standard static sequence-length buckets used for AOT QNN HTP graph compilation.
pub const QNN_STATIC_BUCKETS: &[usize] = &[1, 16, 32, 64, 128, 256, 512];
/// Select the smallest static QNN HTP shape bucket `>= seq_len`, or `None` if a dynamic chunking loop
/// must split `seq_len` into `512`-token tiles first.
pub fn select_static_bucket(seq_len: usize) -> Option<usize> {
    QNN_STATIC_BUCKETS.iter().copied().find(|&b| b >= seq_len)
}

/// Detect the Qualcomm Hexagon HTP architecture code (`"81"`, `"79"`, `"75"`, `"73"`, `"69"`, `"68"`)
/// from sibling `QnnHtpV*Stub.dll` / `libQnnHtpV*Skel.so` files or the `QnnHtp.dll` path hint.
pub fn detect_htp_arch(qnn_htp_dll: &std::path::Path) -> Option<&'static str> {
    fn match_arch(hint: &str) -> Option<&'static str> {
        let lower = hint.to_ascii_lowercase();
        for &(needle, arch) in &[
            ("v81", "81"),
            ("8480", "81"),
            ("v79", "79"),
            ("v75", "75"),
            ("v73", "73"),
            ("8380", "73"),
            ("v69", "69"),
            ("v68", "68"),
        ] {
            if lower.contains(needle) {
                return Some(arch);
            }
        }
        None
    }

    if let Some(dir) = qnn_htp_dll.parent()
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        // Prefer highest generation stub/skel present in the runtime directory.
        for &(needle, arch) in &[
            ("v81", "81"),
            ("v79", "79"),
            ("v75", "75"),
            ("v73", "73"),
            ("v69", "69"),
            ("v68", "68"),
        ] {
            if names.iter().any(|n| {
                let l = n.to_ascii_lowercase();
                l.contains("qnnhtp") && l.contains(needle)
            }) {
                return Some(arch);
            }
        }
    }
    match_arch(&qnn_htp_dll.to_string_lossy())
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
/// Decoded QNN provider version and metadata from `QnnInterface_getProviders`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QnnProviderInfo {
    pub backend_id: u32,
    pub provider_name: String,
    pub core_api_version: (u32, u32, u32),
    pub backend_api_version: (u32, u32, u32),
}
/// Probe `QnnInterface_getProviders` provider metadata on Windows if `QnnHtp.dll` is present.
#[cfg(target_os = "windows")]
pub fn query_qnn_provider_info(dll_path: &std::path::Path) -> Result<QnnProviderInfo> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QnnVersion {
        major: u32,
        minor: u32,
        patch: u32,
    }
    #[repr(C)]
    struct QnnInterfaceHeader {
        backend_id: u32,
        _pad: u32,
        provider_name: *const core::ffi::c_char,
        core_api_version: QnnVersion,
        backend_api_version: QnnVersion,
    }

    type GetProvidersFn = unsafe extern "C" fn(
        provider_list: *mut *const *const QnnInterfaceHeader,
        num: *mut u32,
    ) -> u32;

    let dll = crate::npu::win_dll::WinDll::open(dll_path, false)
        .map_err(|_| NpuError::RuntimeLoad(format!("failed to load {}", dll_path.display())))?;
    let sym = dll
        .symbol(c"QnnInterface_getProviders")
        .ok_or_else(|| NpuError::RuntimeLoad("QnnInterface_getProviders symbol missing".into()))?;

    // SAFETY: symbol matches QNN 2.x `QnnInterface_getProviders` signature.
    let get_providers: GetProvidersFn = unsafe { core::mem::transmute(sym) };
    let mut list: *const *const QnnInterfaceHeader = core::ptr::null();
    let mut num: u32 = 0;
    let rc = unsafe { get_providers(&raw mut list, &raw mut num) };
    if rc == 0 && num > 0 && !list.is_null() {
        let first = unsafe { *list };
        if !first.is_null() {
            let hdr = unsafe { &*first };
            let provider_name = if hdr.provider_name.is_null() {
                String::new()
            } else {
                unsafe { core::ffi::CStr::from_ptr(hdr.provider_name) }
                    .to_string_lossy()
                    .into_owned()
            };
            Ok(QnnProviderInfo {
                backend_id: hdr.backend_id,
                provider_name,
                core_api_version: (
                    hdr.core_api_version.major,
                    hdr.core_api_version.minor,
                    hdr.core_api_version.patch,
                ),
                backend_api_version: (
                    hdr.backend_api_version.major,
                    hdr.backend_api_version.minor,
                    hdr.backend_api_version.patch,
                ),
            })
        } else {
            Err(NpuError::RuntimeLoad("null QNN provider entry".into()))
        }
    } else {
        Err(NpuError::RuntimeLoad(format!(
            "QnnInterface_getProviders returned status {rc} (count={num})"
        )))
    }
}
/// Probe `QnnInterface_getProviders` core API version `(major, minor, patch)` on Windows.
#[cfg(target_os = "windows")]
pub fn query_qnn_api_version(dll_path: &std::path::Path) -> Result<(u32, u32, u32)> {
    query_qnn_provider_info(dll_path).map(|info| info.core_api_version)
}
