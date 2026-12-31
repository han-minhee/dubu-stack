mod attn_deltanet;
mod deltanet;
mod dist;
pub mod ffi;
mod gemm;
mod gemv;
pub mod kernels;
mod moe;
#[cfg(test)]
mod tests;

pub use attn_deltanet::{try_bidirectional_flash_attention, try_causal_flash_attention_prefill};
pub use deltanet::{
    try_deltanet_conv1d_split_l2norm_b1_w32, try_deltanet_conv1d_split_l2norm_batched_w32,
    try_deltanet_step_128_fused_gates_batched_w32, try_deltanet_step_128_norm_q8_1_b1_w32,
    try_gemv_f32_b1_w32, try_gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32,
    try_gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32,
    try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32,
    try_gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32,
    try_gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32, try_moe_topk_softmax_b1_w32,
    try_qwen4_hc_add2_grouped_rms_norm_b1_w32, try_qwen4_hc_collapse_gated_q8_1_b1_w32,
    try_qwen4_hc_inject_grouped_rms_norm_b1_w32, try_qwen4_hc_silu_scale_q8_1_b1_w32,
    try_qwen4_ple_gated_norm_conv_in_b1_w32, try_ssm_conv1d_b1_w32, try_ssm_conv1d_batched_w32,
};
pub use dist::{
    DistPrefillQuantMode, dist_prefill_quant_mode, try_dist_exchange_bf16_add_rms_norm_hip,
    try_dist_exchange_bf16_dsv41_mhc_post_hip, try_dist_exchange_bf16_hip,
    try_dist_exchange_bf16_hip_dyn, try_dist_exchange_bf16_nemochonk_wide_res_write_hip,
    try_dist_exchange_bf16_post_add_pre_rms_norm_hip, try_dist_exchange_bf16_tiled_hip,
    try_dist_exchange_quant_prefill_hip, try_dist_pp_recv_bf16_hip_dyn,
    try_dist_pp_send_bf16_hip_dyn, try_dsv41_engram_gate_fused,
    try_dsv41_mhc_pre_rms_norm_fwht_q8_1,
};
pub(crate) use gemm::{
    enter_fp16_rq_wmma, fp16_packed_row_stride, try_fwht32_f32_to_f16, try_geglu_fwht32_f32_to_f16,
    try_gemm_rq_128x128_f16, try_gemm_rq_fmt1_ol_128x128_f16, try_gemm_uprog24_128x128_f16,
};
pub use gemm::{
    try_gemm_bf16_packed, try_gemm_f16_packed, try_gemm_q4k_direct,
    try_gemm_q4k_direct_gate_up_swiglu, try_gemm_q6k_soa, try_gemm_q6k_soa_gate_up_swiglu,
    try_gemm_q8_0_soa, try_gemm_q8_0_soa_gate_up_act, try_gemm_q8_0_soa_gate_up_act_i8_from_f32,
    try_gemm_q8_0_soa_gate_up_act_preq_i8, try_gemm_q8_0_soa_i8_from_f32,
    try_gemm_q8_0_soa_i8_quantizing_into, try_gemm_q8_0_soa_preq_i8, try_gemm_q8_0_t1,
    try_gemm_q8_0_t1_gate_up_c, try_gemm_q8_0_t1_gate_up_c_preact, try_gemm_rq_64x128,
    try_gemm_rq_128x128, try_gemm_rq_gate_up_swiglu_64x64, try_gemm_rq_i8_from_f32,
    try_gemm_rq_preq_i8, try_gemm_uprog24_64x128, try_gemm_uprog24_128x128,
    try_gemm_uprog24_gate_up_swiglu_64x64, try_gemm_uprog24_i8_from_f32, try_gemm_uprog24_preq_i8,
};
pub use gemv::{
    try_deltanet_wy_prefill_c32_w32, try_geglu_fwht32_q8_1, try_gemv_q4k_direct_f32_batch_sdot4,
    try_gemv_q4k_direct_q8_1_gate_up_geglu_sums_sdot4,
    try_gemv_q4k_direct_q8_1_gate_up_swiglu_sums_sdot4, try_gemv_q4k_direct_q8_1_qkv_sums_sdot4,
    try_gemv_q4k_direct_q8_1_sums_sdot4, try_gemv_q6k_soa_q8_1_sdot4, try_gemv_q8_0_q8_1_sdot4,
    try_gemv_rq_f32_batch_sdot4, try_gemv_u3_u2_sdot4, try_gemv_u8_h_sdot4,
    try_gemv_uprog24_f32_batch_sdot4, try_gemv_uprog24_gate_up_geglu_sdot4,
    try_gemv_uprog24_gate_up_swiglu_sdot4, try_gemv_uprog24_hc_up_collapse_b1_w32,
    try_gemv_uprog24_sdot4, try_gemv_uprog45_gate_up_swiglu_sdot4, try_gemv_uprog45_sdot4,
    try_gemv_uprog46_gate_up_swiglu_sdot4, try_gemv_uprog46_sdot4,
    try_gemv_uspq3_gate_up_geglu_sdot4, try_gemv_uspq3_sdot4, try_quantize_f32_to_q8_1_sums_w32,
    try_sigmoid_mul_fwht32_q8_1_blocksum, try_swiglu_fwht32_q8_1_blocksum,
    try_uspq3_outlier_add_f32,
};
pub(crate) use gemv::{
    try_fwht32_q8_1_blocksum_w32, try_gemv_f32_mw_b1_w32,
    try_qsa_flash_attn_q8_splitk_gpu_pos_b1_w32,
    try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32,
    try_qsa_indexer_k_store_and_pool_b1_w32, try_qsa_set_pos_b1_w32,
};
pub use moe::{
    try_moe_stage1_u3_u2_sdot4, try_moe_stage1_uprog24_sdot4, try_moe_stage2_u3_u2_sdot4,
    try_moe_stage2_uprog24_sdot4, try_moe_supertile_build, try_moe_supertile_stage1_u3_ungated_i8,
    try_moe_supertile_stage1_uprog24, try_moe_supertile_stage1_uprog24_i8,
    try_moe_supertile_stage2_u3, try_moe_supertile_stage2_u3_i8, try_moe_supertile_stage2_uprog24,
    try_moe_supertile_stage2_uprog24_i8, try_quantize_f32_to_q8_1_w32,
};

use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime};

const HSACO_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024;
const HSACO_MIN_ELF_BYTES: usize = 1024;

fn hsaco_cache_dir() -> Option<PathBuf> {
    if std::env::var_os("DUBU_NO_HIPRTC_CACHE").is_some_and(|v| v != "0" && !v.is_empty()) {
        return None;
    }
    if let Some(dir) = std::env::var_os("DUBU_HIPRTC_CACHE_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("dubu").join("hiprtc"));
    }
    std::env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("dubu").join("hiprtc"))
}

fn hsaco_cache_key(arch: &str, rocm_ver: &str, strict: bool, flags: &str, src: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    let header = format!(
        "dubu-hsaco-v1|arch={arch}|rocm={rocm_ver}|strict={strict}|flags={flags}|src_len={}\n",
        src.len()
    );
    hasher.update(header.as_bytes());
    hasher.update(src.as_bytes());
    hex::encode(hasher.finalize())
}

fn hsaco_cache_path(root: &Path, key: &str) -> PathBuf {
    let prefix = &key[..key.len().min(16)];
    root.join(prefix).join(format!("{key}.hsaco"))
}

fn is_valid_hsaco_elf(bytes: &[u8]) -> bool {
    bytes.len() >= HSACO_MIN_ELF_BYTES && bytes.starts_with(b"\x7fELF")
}

fn read_hsaco_cache(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    if !is_valid_hsaco_elf(&bytes) {
        let _ = std::fs::remove_file(path);
        return None;
    }
    Some(bytes)
}

fn write_hsaco_cache(root: &Path, path: &Path, bytes: &[u8]) {
    if !is_valid_hsaco_elf(bytes) {
        return;
    }
    let Some(parent) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let tmp = path.with_extension(format!("hsaco.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() {
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        } else {
            evict_hsaco_cache_lru(root, HSACO_CACHE_MAX_BYTES);
        }
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn evict_hsaco_cache_lru(root: &Path, max_bytes: u64) {
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    let Ok(subdirs) = std::fs::read_dir(root) else {
        return;
    };
    for sub in subdirs.flatten() {
        let sub_path = sub.path();
        if !sub_path.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&sub_path) else {
            continue;
        };
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("hsaco") {
                continue;
            }
            if let Ok(meta) = ent.metadata()
                && meta.is_file()
            {
                let sz = meta.len();
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total = total.saturating_add(sz);
                files.push((mtime, sz, p));
            }
        }
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    for (_, sz, p) in files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(sz);
            if let Some(parent) = p.parent() {
                let _ = std::fs::remove_dir(parent);
            }
        }
    }
}

fn load_or_compile_hsaco(
    api: &HipApi,
    arch: &str,
    strict: bool,
    src: &str,
) -> Result<(HipModule, bool), String> {
    let rocm_ver = api.rocm_version();
    let flags = if strict {
        "-std=c++17 -O3"
    } else {
        "-std=c++17 -O3 -ffast-math"
    };
    let name = if strict {
        "dubu_hiprtc_strict.cpp"
    } else {
        "dubu_hiprtc.cpp"
    };
    let cache_root = hsaco_cache_dir();
    let cache_path = cache_root.as_deref().map(|root| {
        let key = hsaco_cache_key(arch, &rocm_ver, strict, flags, src);
        hsaco_cache_path(root, &key)
    });

    if let Some(path) = cache_path.as_deref()
        && let Some(cached) = read_hsaco_cache(path)
    {
        let mut module: HipModule = std::ptr::null_mut();
        let rc =
            unsafe { (api.hip_module_load_data)(&mut module, cached.as_ptr().cast::<c_void>()) };
        if rc == HIP_SUCCESS && !module.is_null() {
            tracing::info!(
                "hiprtc cache hit arch={arch} strict={strict} bytes={}",
                cached.len()
            );
            return Ok((module, true));
        }
        tracing::warn!(
            "hiprtc cached hsaco load failed ({rc}); removing {} and recompiling",
            path.display()
        );
        let _ = std::fs::remove_file(path);
    }

    let hsaco = if strict {
        api.compile_hsaco_strict(src, name, arch)?
    } else {
        api.compile_hsaco(src, name, arch)?
    };
    let mut module: HipModule = std::ptr::null_mut();
    let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
    if rc != HIP_SUCCESS || module.is_null() {
        return Err(format!("hipModuleLoadData failed ({rc})"));
    }
    if let (Some(root), Some(path)) = (cache_root.as_deref(), cache_path.as_deref()) {
        write_hsaco_cache(root, path, &hsaco);
    }
    tracing::info!(
        "hiprtc cache miss arch={arch} strict={strict} bytes={}",
        hsaco.len()
    );
    Ok((module, false))
}

use ffi::{
    HIP_ERROR_NOT_READY, HIP_EVENT_DISABLE_TIMING, HIP_HOST_REGISTER_MAPPED,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS,
    HipApi, HipDevicePtr, HipEvent, HipFunction, HipModule, HipStream,
};

struct XdnaAuxStream {
    stream: HipStream,
    ready_ev: HipEvent,
    lock: Mutex<()>,
}

// SAFETY: `XdnaAuxStream` lives inside a process-lifetime `OnceLock`, and all event/stream reuse
// is serialized by `lock`.
unsafe impl Send for XdnaAuxStream {}
unsafe impl Sync for XdnaAuxStream {}

fn xdna_aux_stream(api: &HipApi) -> Option<&'static XdnaAuxStream> {
    static AUX: OnceLock<Option<XdnaAuxStream>> = OnceLock::new();
    AUX.get_or_init(|| {
        let create_ev = api.hip_event_create_with_flags?;
        api.hip_event_record?;
        api.hip_stream_wait_event?;
        let mut stream: HipStream = std::ptr::null_mut();
        if unsafe { (api.hip_stream_create_with_flags)(&mut stream, HIP_STREAM_NON_BLOCKING) }
            != HIP_SUCCESS
            || stream.is_null()
        {
            return None;
        }
        let mut ready_ev: HipEvent = std::ptr::null_mut();
        if unsafe { create_ev(&mut ready_ev, HIP_EVENT_DISABLE_TIMING) } != HIP_SUCCESS
            || ready_ev.is_null()
        {
            return None;
        }
        Some(XdnaAuxStream {
            stream,
            ready_ev,
            lock: Mutex::new(()),
        })
    })
    .as_ref()
}

#[repr(C, align(4096))]
struct DoorbellHost {
    done: u32,
    _pad: u32,
    seq: AtomicU64,
    out_fmt: AtomicU32,
    out_bytes: AtomicU32,
    _pad2: u64,
    wg_err: [f32; 64],
    wg_x: [f32; 64],
    _rest: [u64; 444],
}

const _: () = assert!(std::mem::size_of::<DoorbellHost>() == 4096);

struct UmaDoorbell {
    host_ptr: *mut DoorbellHost,
    dev_ptr: HipDevicePtr,
    state: Mutex<(u64, u32)>,
}

// SAFETY: `UmaDoorbell` lives inside the process-lifetime `HiprtcRuntime` singleton,
// `host_ptr` is heap-allocated and pinned via `hipHostRegister`, and `state` is mutex-guarded.
unsafe impl Send for UmaDoorbell {}
unsafe impl Sync for UmaDoorbell {}

struct HiprtcRuntime {
    api: &'static HipApi,
    _module: HipModule,
    funcs: HashMap<&'static str, HipFunction>,
    sync_event: Mutex<Option<HipEvent>>,
    doorbell: Option<UmaDoorbell>,
    is_gfx11: bool,
    is_gfx12: bool,
    is_cdna: bool,
}

// SAFETY: `HiprtcRuntime` fields are immutable after init except `sync_event` which is behind a `Mutex`.
unsafe impl Send for HiprtcRuntime {}
unsafe impl Sync for HiprtcRuntime {}

impl HiprtcRuntime {
    fn init(strict: bool) -> Result<Self, String> {
        let api = ffi::get_api().ok_or_else(|| "hiprtc disabled or unavailable".to_owned())?;
        let arch = ffi::detect_gfx_arch()
            .ok_or_else(|| "could not detect AMD gfx_target_version for hiprtc".to_owned())?;
        let is_gfx11 = arch.starts_with("gfx11");
        let is_gfx12_wmma = arch.starts_with("gfx120");
        let is_gfx12_any = arch.starts_with("gfx12");
        let is_cdna = arch.starts_with("gfx94") || arch.starts_with("gfx95");
        if !(is_gfx11 || is_gfx12_any || is_cdna) {
            return Err(format!(
                "hiprtc targets RDNA gfx11*/gfx12* or CDNA gfx94*/gfx95*, got {arch}"
            ));
        }
        let (module, _cache_hit) =
            load_or_compile_hsaco(api, &arch, strict, kernels::HIPRTC_KERNEL_SRC)?;

        let cdna_names = [
            "cvt_f32_to_f16_vec4",
            "cvt_f32_to_bf16_vec4",
            "quantize_f32_to_q8_1_w64",
            "gemm_f16_cdna_mfma_64x64_bk32",
            "gemm_bf16_cdna_mfma_64x64_bk32",
            "gemm_q8_0_soa_cdna_mfma_64x64_bk64_i8",
        ];
        let strict_names = [
            "moe_supertile_build_kernel",
            "moe_supertile_stage1_uprog24_wmma_i8",
            "moe_supertile_stage1_u3_ungated_wmma_i8",
            "moe_supertile_stage2_uprog24_wmma_i8",
            "moe_supertile_stage2_uprog24_k256_wmma_i8",
            "moe_supertile_stage2_u3_wmma_i8",
            "moe_supertile_stage1_uprog24_wmma",
            "moe_supertile_stage2_uprog24_wmma",
            "moe_supertile_stage2_u3_wmma",
            "quantize_f32_to_q8_1_w32",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu_unit",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu_unit",
            "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_unit",
            "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_scaled",
        ];
        let all_names = [
            "cvt_f32_to_f16_vec4",
            "cvt_f32_to_bf16_vec4",
            "gemm_f16_128x128_bk64",
            "gemm_bf16_128x128_bk64",
            "gemm_q8_0_soa_128x128_bk64",
            "gemm_q4k_direct_128x128_bk64",
            "gemm_q4k_direct_gate_up_swiglu_128x64_bk64",
            "gemm_q6k_soa_128x128_bk64",
            "gemm_q6k_soa_gate_up_swiglu_128x64_bk64",
            "pack_qk_wmma_f16_d64",
            "pack_qk_wmma_f16_d128",
            "pack_vt_wmma_f16_d64",
            "pack_vt_wmma_f16_d128",
            "bidirectional_flash_attn_wmma_d64",
            "bidirectional_flash_attn_wmma_d128",
            "pack_f32_to_bf16_u32_fast",
            "pack_f32_to_bf16_u32_fast_doorbell",
            "dubu_xdna_pack_x_f32_to_bfp16ebs8",
            "dubu_xdna_unpack_y_bf16_to_f32",
            "add_f32_with_bf16_u32_fast",
            "copy_u32_fast",
            "moe_stage1_u3_u2_sdot4_w32",
            "moe_stage2_u3_u2_sdot4_w32",
            "moe_stage1_uprog24_sdot4_w32",
            "moe_stage2_uprog24_sdot4_w32",
            "gemv_u3_u2_sdot4_w32",
            "gemv_u3_u2_sdot4_mw_w32",
            "gemv_uspq3_sdot4_w32",
            "dsv41_mhc_post_add_peer_bf16_w32",
            "gemv_uprog24_sdot4_w32",
            "gemv_uprog46_sdot4_w32",
            "gemv_uprog45_sdot4_w32",
            "gemv_u8_h_sdot4_w32",
            "gemv_q4k_direct_q8_1_sums_b1_sdot4_w32",
            "gemv_q4k_direct_q8_1_gate_up_swiglu_sums_b1_sdot4_w32",
            "gemv_q4k_direct_q8_1_gate_up_geglu_sums_b1_sdot4_w32",
            "gemv_q4k_direct_q8_1_qkv_sums_b1_sdot4_w32",
            "gemv_q6k_soa_q8_1_b1_sdot4_w32",
            "gemv_q8_0_q8_1_b1_sdot4_w32",
            "quantize_f32_to_q8_1_sums_w32",
            "gemv_q4k_direct_q8_1_batch_sdot4_w32",
            "gemv_uprog24_q8_1_batch_sdot4_w32",
            "gemv_rq_fmt3_q8_1_batch_sdot4_w32",
            "gemv_rq_fmt4_q8_1_batch_sdot4_w32",
            "gemv_rq_fmt5_q8_1_batch_sdot4_w32",
            "uspq3_outlier_add_f32_w32",
            "gemv_uprog24_gate_up_geglu_sdot4_w32",
            "gemv_uprog24_gate_up_swiglu_sdot4_w32",
            "gemv_uprog45_gate_up_swiglu_sdot4_w32",
            "gemv_uprog46_gate_up_swiglu_sdot4_w32",
            "gemv_uspq3_gate_up_geglu_sdot4_w32",
            "sigmoid_mul_fwht32_q8_1_blocksum_w32",
            "swiglu_fwht32_q8_1_blocksum_w32",
            "deltanet_wy_prep_c32_w32",
            "deltanet_wy_recur_c32_w32",
            "deltanet_conv1d_split_l2norm_b1_w32",
            "deltanet_step_128_norm_q8_1_b1_w32",
            "qwen4_hc_inject_grouped_rms_norm_b1_w32",
            "qwen4_hc_add2_grouped_rms_norm_b1_w32",
            "qwen4_hc_silu_scale_q8_1_b1_w32",
            "qwen4_ple_gated_norm_conv_in_b1_w32",
            "ssm_conv1d_b1_w32",
            "qwen4_hc_collapse_gated_q8_1_b1_w32",
            "gemv_f32_b1_w32",
            "moe_topk_softmax_b1_w32",
            "gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32",
            "gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32",
            "gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32",
            "gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32",
            "gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32",
            "gemv_uprog24_hc_up_collapse_b1_w32",
            "gemm_q8_0_soa_64x128_bk64",
            "gemm_q8_0_soa_64x128_bk64_i8",
            "gemm_q8_0_soa_gate_up_act_64x64_bk64",
            "gemm_q8_0_t1_128x128_bk64",
            "gemm_q8_0_t1_128x128_bk64_split",
            "gemm_q8_0_t1_128x128_bk64_diet_unit",
            "gemm_q8_0_t1_128x128_bk64_diet_scaled",
            "gemm_uprog24_64x128_bk64",
            "gemm_uprog24_128x128_bk64",
            "gemm_uprog24_gate_up_swiglu_64x64_bk64",
            "gemm_rq_fmt0_64x128_bk64",
            "gemm_rq_fmt1_64x128_bk64",
            "gemm_rq_fmt2_64x128_bk64",
            "gemm_rq_fmt3_64x128_bk64",
            "gemm_rq_fmt3_128x128_bk64",
            "gemm_rq_fmt3_gate_up_swiglu_64x64_bk64",
            "gemm_rq_fmt4_64x128_bk64",
            "gemm_rq_fmt4_128x128_bk64",
            "gemm_rq_fmt4_gate_up_swiglu_64x64_bk64",
            "gemm_rq_fmt5_64x128_bk64",
            "gemm_rq_fmt6_64x128_bk64",
            "pack_q_wmma_f16_d256",
            "pack_q_wmma_f16_d512",
            "pack_paged_kv_wmma_f16_d64",
            "pack_paged_kv_wmma_f16_d128",
            "pack_paged_kv_wmma_f16_d256",
            "pack_paged_kv_wmma_f16_d512",
            "causal_flash_attn_wmma_d64",
            "causal_flash_attn_wmma_d128",
            "causal_flash_attn_wmma_d256",
            "causal_flash_attn_wmma_d512",
            "dsv41_engram_gate_fused_w32",
            "nemochonk_wide_res_write_add_peer_bf16_w32",
            "dsv41_mhc_pre_rms_norm_fwht_q8_1_w32",
            "quantize_f32_to_q8_1_w32",
            "gemm_q8_0_soa_preq_64x128_bk64_i8",
            "gemm_q8_0_soa_preq_128x128_bk64_i8",
            "gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8",
            "gemm_uprog24_preq_64x128_bk64_i8",
            "gemm_rq_fmt0_preq_64x128_bk64_i8",
            "gemm_rq_fmt1_preq_64x128_bk64_i8",
            "gemm_rq_fmt3_preq_64x128_bk64_i8",
            "gemm_rq_fmt4_preq_64x128_bk64_i8",
            "gemm_rq_fmt5_preq_64x128_bk64_i8",
            "gemm_rq_fmt6_preq_64x128_bk64_i8",
            "gemm_uprog24_preq_128x128_bk64_i8",
            "gemm_rq_fmt0_preq_128x128_bk64_i8",
            "gemm_rq_fmt1_preq_128x128_bk64_i8",
            "gemm_rq_fmt3_preq_128x128_bk64_i8",
            "gemm_rq_fmt4_preq_128x128_bk64_i8",
            "gemm_rq_fmt5_preq_128x128_bk64_i8",
            "gemm_rq_fmt6_preq_128x128_bk64_i8",
            "causal_flash_attn_paged_wmma_d64",
            "causal_flash_attn_paged_wmma_d128",
            "causal_flash_attn_paged_wmma_d256",
            "causal_flash_attn_paged_wmma_d512",
            "moe_supertile_build_kernel",
            "moe_supertile_stage1_uprog24_wmma_i8",
            "moe_supertile_stage1_u3_ungated_wmma_i8",
            "moe_supertile_stage2_uprog24_wmma_i8",
            "moe_supertile_stage2_uprog24_k256_wmma_i8",
            "moe_supertile_stage2_u3_wmma_i8",
            "moe_supertile_stage1_uprog24_wmma",
            "moe_supertile_stage2_uprog24_wmma",
            "moe_supertile_stage2_u3_wmma",
            "pack_f32_to_bf16_u32_fast_doorbell_1wg",
            "pack_f32_to_bf16_u32_fast_doorbell_gs",
            "unpack_bf16_u32_to_f32_fast",
            "fused_add_comm_bf16_rms_norm_w32",
            "fused_post_add_comm_bf16_scale_pre_rms_norm_w32",
            "pack_fwht32_quant_prefill_doorbell_gs",
            "pack_bf16_hdr_doorbell_gs",
            "add_f32_with_peer_quant_hdr_w32",
        ];
        let has_rdna_wmma = is_gfx11 || is_gfx12_wmma;
        let names: &[&'static str] = if is_cdna {
            &cdna_names
        } else if strict {
            &strict_names
        } else {
            &all_names
        };
        let mut funcs = HashMap::with_capacity(names.len());
        for &name in names {
            if !is_cdna && !has_rdna_wmma && is_rdna_wmma_kernel_name(name) {
                continue;
            }
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: HipFunction = std::ptr::null_mut();
            let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
            if frc != HIP_SUCCESS || f.is_null() {
                return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
            }
            funcs.insert(name, f);
        }
        let sync_event = api.hip_event_create_with_flags.and_then(|create| {
            let mut ev: HipEvent = std::ptr::null_mut();
            let rc = unsafe { create(&mut ev, HIP_EVENT_DISABLE_TIMING) };
            if rc == HIP_SUCCESS && !ev.is_null() {
                Some(ev)
            } else {
                None
            }
        });
        tracing::info!("hiprtc initialized for {arch} ({} kernels)", funcs.len());
        let doorbell = if std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_none()
            && funcs.contains_key("pack_f32_to_bf16_u32_fast_doorbell")
            && let (Some(reg), Some(get_dptr)) =
                (api.hip_host_register, api.hip_host_get_device_pointer)
        {
            let host_ptr = Box::into_raw(Box::new(DoorbellHost {
                done: 0,
                _pad: 0,
                seq: AtomicU64::new(0),
                out_fmt: AtomicU32::new(0),
                out_bytes: AtomicU32::new(0),
                _pad2: 0,
                wg_err: [0.0; 64],
                wg_x: [0.0; 64],
                _rest: [0; 444],
            }));
            let rc = unsafe { reg(host_ptr.cast::<c_void>(), 4096, HIP_HOST_REGISTER_MAPPED) };
            if rc == HIP_SUCCESS {
                let mut dev_ptr: HipDevicePtr = std::ptr::null_mut();
                let grc = unsafe { get_dptr(&mut dev_ptr, host_ptr.cast::<c_void>(), 0) };
                if grc == HIP_SUCCESS && !dev_ptr.is_null() {
                    Some(UmaDoorbell {
                        host_ptr,
                        dev_ptr,
                        state: Mutex::new((0, 0)),
                    })
                } else {
                    if let Some(unreg) = api.hip_host_unregister {
                        let _ = unsafe { unreg(host_ptr.cast::<c_void>()) };
                    }
                    unsafe { drop(Box::from_raw(host_ptr)) };
                    None
                }
            } else {
                unsafe { drop(Box::from_raw(host_ptr)) };
                None
            }
        } else {
            None
        };
        Ok(Self {
            api,
            _module: module,
            funcs,
            sync_event: Mutex::new(sync_event),
            doorbell,
            is_gfx11,
            is_gfx12: is_gfx12_wmma,
            is_cdna,
        })
    }

    #[inline]
    fn has_wmma(&self) -> bool {
        self.is_gfx11 || self.is_gfx12
    }

    #[inline]
    fn has_wmma_i8(&self) -> bool {
        self.is_gfx11 || self.is_gfx12
    }

    #[inline]
    fn has_mfma(&self) -> bool {
        self.is_cdna
    }

    unsafe fn sync_stream_fast(&self, stream: HipStream) -> Result<(), ()> {
        if let (Some(record), Some(query), Some(ev_sync)) = (
            self.api.hip_event_record,
            self.api.hip_event_query,
            self.api.hip_event_synchronize,
        ) {
            let ev_guard = self.sync_event.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ev) = *ev_guard {
                let rrc = unsafe { record(ev, stream) };
                if rrc == HIP_SUCCESS {
                    let t0 = std::time::Instant::now();
                    let spin_budget = std::time::Duration::from_millis(50);
                    let mut spins = 0u32;
                    loop {
                        let qrc = unsafe { query(ev) };
                        if qrc == HIP_SUCCESS {
                            return Ok(());
                        }
                        if qrc != HIP_ERROR_NOT_READY {
                            break;
                        }
                        spins = spins.wrapping_add(1);
                        if (spins & 63) == 0 && t0.elapsed() >= spin_budget {
                            return if unsafe { ev_sync(ev) } == HIP_SUCCESS {
                                Ok(())
                            } else {
                                Err(())
                            };
                        }
                        std::hint::spin_loop();
                    }
                }
            }
        }
        if unsafe { (self.api.hip_stream_synchronize)(stream) } == HIP_SUCCESS {
            Ok(())
        } else {
            Err(())
        }
    }

    fn has_fn(&self, name: &str) -> bool {
        self.funcs.contains_key(name)
    }

    /// Pack `n_pairs` f32->bf16 pairs into UMA-mapped `send_dptr` and wait for GPU completion
    /// using the coherent UMA doorbell when available (5s hard fallback to `sync_stream_fast`).
    unsafe fn pack_bf16_and_sync(
        &self,
        stream: HipStream,
        src_ptr: HipDevicePtr,
        send_dptr: HipDevicePtr,
        n_pairs: usize,
        grid_x: u32,
    ) -> Result<(), ServerError> {
        if let Some(ref db) = self.doorbell
            && std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_none()
        {
            let use_1wg = n_pairs <= 8192
                && self
                    .funcs
                    .contains_key("pack_f32_to_bf16_u32_fast_doorbell_1wg");
            let use_gs = !use_1wg
                && self
                    .funcs
                    .contains_key("pack_f32_to_bf16_u32_fast_doorbell_gs");
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let next_seq = st.0.wrapping_add(1);
            st.0 = next_seq;
            let done_dptr = db.dev_ptr;
            let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
            if use_1wg {
                let mut p_src = src_ptr;
                let mut p_dst = send_dptr;
                let mut p_np = n_pairs as c_int;
                let mut p_db = seq_dptr;
                let mut p_seq = next_seq;
                let mut params: [*mut c_void; 5] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_dst as *mut HipDevicePtr).cast(),
                    (&mut p_np as *mut c_int).cast(),
                    (&mut p_db as *mut HipDevicePtr).cast(),
                    (&mut p_seq as *mut u64).cast(),
                ];
                unsafe {
                    self.launch_on_stream(
                        stream,
                        "pack_f32_to_bf16_u32_fast_doorbell_1wg",
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                }
                .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell_1wg failed"))?;
            } else {
                let launch_grid = if use_gs { grid_x.clamp(1, 64) } else { grid_x };
                let target_done = st.1.wrapping_add(launch_grid);
                st.1 = target_done;
                let mut p_src = src_ptr;
                let mut p_dst = send_dptr;
                let mut p_np = n_pairs as c_int;
                let mut p_done = done_dptr;
                let mut p_db = seq_dptr;
                let mut p_seq = next_seq;
                let mut p_tgt = target_done;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_dst as *mut HipDevicePtr).cast(),
                    (&mut p_np as *mut c_int).cast(),
                    (&mut p_done as *mut HipDevicePtr).cast(),
                    (&mut p_db as *mut HipDevicePtr).cast(),
                    (&mut p_seq as *mut u64).cast(),
                    (&mut p_tgt as *mut u32).cast(),
                ];
                let kname = if use_gs {
                    "pack_f32_to_bf16_u32_fast_doorbell_gs"
                } else {
                    "pack_f32_to_bf16_u32_fast_doorbell"
                };
                unsafe {
                    self.launch_on_stream(
                        stream,
                        kname,
                        (launch_grid, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                }
                .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell failed"))?;
            }
            let host = unsafe { &*db.host_ptr };
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut spins = 0u32;
            loop {
                if host.seq.load(Ordering::Acquire) >= next_seq {
                    return Ok(());
                }
                spins = spins.wrapping_add(1);
                if (spins & 255) == 0 && Instant::now() >= deadline {
                    tracing::warn!(
                        "UMA doorbell timed out at seq={next_seq}; falling back to sync_stream_fast"
                    );
                    return unsafe { self.sync_stream_fast(stream) }.map_err(|()| {
                        hiprtc_err("HIP stream sync fallback after doorbell timeout failed")
                    });
                }
                std::hint::spin_loop();
            }
        }
        let mut p_src = src_ptr;
        let mut p_dst = send_dptr;
        let mut p_np = n_pairs as c_int;
        let mut pack_params: [*mut c_void; 3] = [
            (&mut p_src as *mut HipDevicePtr).cast(),
            (&mut p_dst as *mut HipDevicePtr).cast(),
            (&mut p_np as *mut c_int).cast(),
        ];
        unsafe {
            self.launch_on_stream(
                stream,
                "pack_f32_to_bf16_u32_fast",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut pack_params,
            )
        }
        .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast failed"))?;
        unsafe { self.sync_stream_fast(stream) }
            .map_err(|()| hiprtc_err("HIP stream sync before RDMA failed"))
    }

    /// Launch `pack_f32_to_bf16_u32_fast_doorbell_gs` (or `1wg`) into `send_dptr` without
    /// waiting on the doorbell yet, returning the sequence number for Async Tile-TP overlap.
    unsafe fn pack_bf16_async_doorbell(
        &self,
        stream: HipStream,
        src_ptr: HipDevicePtr,
        send_dptr: HipDevicePtr,
        n_pairs: usize,
        grid_x: u32,
    ) -> Result<Option<u64>, ServerError> {
        let Some(ref db) = self.doorbell else {
            return Ok(None);
        };
        if std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_some() {
            return Ok(None);
        }
        let use_1wg = n_pairs <= 8192
            && self
                .funcs
                .contains_key("pack_f32_to_bf16_u32_fast_doorbell_1wg");
        let use_gs = !use_1wg
            && self
                .funcs
                .contains_key("pack_f32_to_bf16_u32_fast_doorbell_gs");
        let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
        let next_seq = st.0.wrapping_add(1);
        st.0 = next_seq;
        let done_dptr = db.dev_ptr;
        let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
        if use_1wg {
            let mut p_src = src_ptr;
            let mut p_dst = send_dptr;
            let mut p_np = n_pairs as c_int;
            let mut p_db = seq_dptr;
            let mut p_seq = next_seq;
            let mut params: [*mut c_void; 5] = [
                (&mut p_src as *mut HipDevicePtr).cast(),
                (&mut p_dst as *mut HipDevicePtr).cast(),
                (&mut p_np as *mut c_int).cast(),
                (&mut p_db as *mut HipDevicePtr).cast(),
                (&mut p_seq as *mut u64).cast(),
            ];
            unsafe {
                self.launch_on_stream(
                    stream,
                    "pack_f32_to_bf16_u32_fast_doorbell_1wg",
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
            }
            .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell_1wg failed"))?;
        } else {
            let launch_grid = if use_gs { grid_x.clamp(1, 64) } else { grid_x };
            let target_done = st.1.wrapping_add(launch_grid);
            st.1 = target_done;
            let mut p_src = src_ptr;
            let mut p_dst = send_dptr;
            let mut p_np = n_pairs as c_int;
            let mut p_done = done_dptr;
            let mut p_db = seq_dptr;
            let mut p_seq = next_seq;
            let mut p_tgt = target_done;
            let mut params: [*mut c_void; 7] = [
                (&mut p_src as *mut HipDevicePtr).cast(),
                (&mut p_dst as *mut HipDevicePtr).cast(),
                (&mut p_np as *mut c_int).cast(),
                (&mut p_done as *mut HipDevicePtr).cast(),
                (&mut p_db as *mut HipDevicePtr).cast(),
                (&mut p_seq as *mut u64).cast(),
                (&mut p_tgt as *mut u32).cast(),
            ];
            let kname = if use_gs {
                "pack_f32_to_bf16_u32_fast_doorbell_gs"
            } else {
                "pack_f32_to_bf16_u32_fast_doorbell"
            };
            unsafe {
                self.launch_on_stream(stream, kname, (launch_grid, 1, 1), (256, 1, 1), &mut params)
            }
            .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell failed"))?;
        }
        Ok(Some(next_seq))
    }

    unsafe fn wait_doorbell_seq(
        &self,
        stream: HipStream,
        target_seq: u64,
    ) -> Result<(), ServerError> {
        let Some(ref db) = self.doorbell else {
            return unsafe { self.sync_stream_fast(stream) }
                .map_err(|()| hiprtc_err("HIP stream sync fallback failed"));
        };
        let host = unsafe { &*db.host_ptr };
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut spins = 0u32;
        loop {
            if host.seq.load(Ordering::Acquire) >= target_seq {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if (spins & 255) == 0 && Instant::now() >= deadline {
                tracing::warn!(
                    "UMA doorbell timed out at seq={target_seq}; falling back to sync_stream_fast"
                );
                return unsafe { self.sync_stream_fast(stream) }.map_err(|()| {
                    hiprtc_err("HIP stream sync fallback after doorbell timeout failed")
                });
            }
            std::hint::spin_loop();
        }
    }

    /// Pack prefill activation tensor (`n_elems % 32 == 0`) with FWHT-32 INT8 (`req_fmt=1`) or
    /// INT4 (`req_fmt=2`) and a self-describing 16 B `DQW1` header. Automatically falls back to
    /// `pack_bf16_hdr_doorbell_gs` (`fmt=0`) when exact relative residual L2 error exceeds 2%.
    /// Returns the total wire bytes written to `send_dptr` (including the 16 B header).
    #[allow(clippy::too_many_arguments)]
    unsafe fn pack_quant_prefill_and_sync(
        &self,
        stream: HipStream,
        src_ptr: HipDevicePtr,
        send_dptr: HipDevicePtr,
        n_elems: usize,
        req_fmt: c_int,
        max_rel_err_sq: f32,
        bf16_grid_x: u32,
    ) -> Result<usize, ServerError> {
        let Some(ref db) = self.doorbell else {
            return Err(hiprtc_err("quant prefill pack requires UMA doorbell"));
        };
        if !self
            .funcs
            .contains_key("pack_fwht32_quant_prefill_doorbell_gs")
            || !self.funcs.contains_key("pack_bf16_hdr_doorbell_gs")
        {
            return Err(hiprtc_err("quant prefill HIPRTC kernels unavailable"));
        }
        let n_blk = n_elems / 32;
        let launch_grid = n_blk.div_ceil(8).clamp(1, 64) as u32;
        let (next_seq, target_done) = {
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let next_seq = st.0.wrapping_add(1);
            let target_done = st.1.wrapping_add(launch_grid);
            st.0 = next_seq;
            st.1 = target_done;
            (next_seq, target_done)
        };
        let done_dptr = db.dev_ptr;
        let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
        let out_fmt_dptr = unsafe { db.dev_ptr.cast::<u8>().add(16).cast::<c_void>() };
        let out_bytes_dptr = unsafe { db.dev_ptr.cast::<u8>().add(20).cast::<c_void>() };
        let wg_err_dptr = unsafe { db.dev_ptr.cast::<u8>().add(32).cast::<c_void>() };
        let wg_x_dptr = unsafe { db.dev_ptr.cast::<u8>().add(288).cast::<c_void>() };

        let mut p_src = src_ptr;
        let mut p_dst = send_dptr;
        let mut p_ne = n_elems as c_int;
        let mut p_fmt = req_fmt;
        let mut p_err = max_rel_err_sq;
        let mut p_done = done_dptr;
        let mut p_db = seq_dptr;
        let mut p_seq = next_seq;
        let mut p_tgt = target_done;
        let mut p_ofmt = out_fmt_dptr;
        let mut p_obyt = out_bytes_dptr;
        let mut p_werr = wg_err_dptr;
        let mut p_wx = wg_x_dptr;
        let mut params: [*mut c_void; 13] = [
            (&mut p_src as *mut HipDevicePtr).cast(),
            (&mut p_dst as *mut HipDevicePtr).cast(),
            (&mut p_ne as *mut c_int).cast(),
            (&mut p_fmt as *mut c_int).cast(),
            (&mut p_err as *mut f32).cast(),
            (&mut p_done as *mut HipDevicePtr).cast(),
            (&mut p_db as *mut HipDevicePtr).cast(),
            (&mut p_seq as *mut u64).cast(),
            (&mut p_tgt as *mut u32).cast(),
            (&mut p_ofmt as *mut HipDevicePtr).cast(),
            (&mut p_obyt as *mut HipDevicePtr).cast(),
            (&mut p_werr as *mut HipDevicePtr).cast(),
            (&mut p_wx as *mut HipDevicePtr).cast(),
        ];
        unsafe {
            self.launch_on_stream(
                stream,
                "pack_fwht32_quant_prefill_doorbell_gs",
                (launch_grid, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        }
        .map_err(|()| hiprtc_err("pack_fwht32_quant_prefill_doorbell_gs failed"))?;
        unsafe { self.wait_doorbell_seq(stream, next_seq)? };
        let host = unsafe { &*db.host_ptr };
        let got_fmt = host.out_fmt.load(Ordering::Acquire);
        if got_fmt != u32::MAX {
            return Ok(host.out_bytes.load(Ordering::Acquire) as usize);
        }
        // Relative residual L2 error exceeded threshold: fall back to BF16 with DQW1 header.
        let n_pairs = n_elems / 2;
        let fb_grid = bf16_grid_x.clamp(1, 64);
        let (fb_seq, fb_tgt) = {
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let fb_seq = st.0.wrapping_add(1);
            let fb_tgt = st.1.wrapping_add(fb_grid);
            st.0 = fb_seq;
            st.1 = fb_tgt;
            (fb_seq, fb_tgt)
        };
        let mut p_src2 = src_ptr;
        let mut p_dst2 = send_dptr;
        let mut p_np2 = n_pairs as c_int;
        let mut p_done2 = done_dptr;
        let mut p_db2 = seq_dptr;
        let mut p_seq2 = fb_seq;
        let mut p_tgt2 = fb_tgt;
        let mut fb_params: [*mut c_void; 7] = [
            (&mut p_src2 as *mut HipDevicePtr).cast(),
            (&mut p_dst2 as *mut HipDevicePtr).cast(),
            (&mut p_np2 as *mut c_int).cast(),
            (&mut p_done2 as *mut HipDevicePtr).cast(),
            (&mut p_db2 as *mut HipDevicePtr).cast(),
            (&mut p_seq2 as *mut u64).cast(),
            (&mut p_tgt2 as *mut u32).cast(),
        ];
        unsafe {
            self.launch_on_stream(
                stream,
                "pack_bf16_hdr_doorbell_gs",
                (fb_grid, 1, 1),
                (256, 1, 1),
                &mut fb_params,
            )
        }
        .map_err(|()| hiprtc_err("pack_bf16_hdr_doorbell_gs failed"))?;
        unsafe { self.wait_doorbell_seq(stream, fb_seq)? };
        Ok(16 + n_pairs * 4)
    }

    unsafe fn launch_on_stream(
        &self,
        stream: HipStream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), ()> {
        let &func = self.funcs.get(name).ok_or(())?;
        let rc = unsafe {
            (self.api.hip_module_launch_kernel)(
                func,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != HIP_SUCCESS {
            tracing::warn!("hipModuleLaunchKernel({name}) failed ({rc})");
            return Err(());
        }
        Ok(())
    }
}

#[inline]
fn hiprtc_err(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: Default::default(),
    }
}

fn runtime() -> Option<&'static HiprtcRuntime> {
    static RT: OnceLock<Option<HiprtcRuntime>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init(false) {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("hiprtc init skipped: {err}");
            eprintln!("dubu: hiprtc init skipped: {err}");
            None
        }
    })
    .as_ref()
}

/// Strict-IEEE HIPRTC module (`-O3`, no `-ffast-math`) for the Qwen4 super-tile MoE
/// kernels so `exp`/`fdiv`/FMA contraction match CubeCL's generated kernels.
fn runtime_strict() -> Option<&'static HiprtcRuntime> {
    static RT: OnceLock<Option<HiprtcRuntime>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init(true) {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("hiprtc strict init skipped: {err}");
            eprintln!("dubu: hiprtc strict init skipped: {err}");
            None
        }
    })
    .as_ref()
}

struct RegisteredMrEntry {
    owner: Option<Weak<dyn crate::dist::CommBackend>>,
    explicit_unreg: bool,
    unreg_fn: Option<unsafe extern "C" fn(host_ptr: *mut c_void) -> ffi::HipError>,
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
    send_dptr: Option<HipDevicePtr>,
    recv_dptr: Option<HipDevicePtr>,
}

// SAFETY: Device pointers derived from `hipHostRegister` are process-global valid pointers
// while `owner` (or the owning `Usb4Inner` before explicit `unregister_rdma_mr`) keeps the
// backing `memfd` mappings alive.
unsafe impl Send for RegisteredMrEntry {}

fn rdma_mr_cache() -> &'static Mutex<Vec<RegisteredMrEntry>> {
    static CACHE: OnceLock<Mutex<Vec<RegisteredMrEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Explicitly unregister cached `hipHostRegister` RDMA MR mappings before `memfd` unmap.
#[cfg_attr(not(feature = "usb4-rdma"), allow(dead_code))]
pub(crate) fn unregister_rdma_mr(
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
) {
    let Ok(mut entries) = rdma_mr_cache().lock() else {
        return;
    };
    let mut i = 0;
    while i < entries.len() {
        let e = &entries[i];
        if e.send_hptr == send_hptr
            && e.send_len == send_len
            && e.recv_hptr == recv_hptr
            && e.recv_len == recv_len
        {
            let removed = entries.swap_remove(i);
            if let Some(unreg) = removed.unreg_fn {
                if removed.send_dptr.is_some() {
                    let _ = unsafe { unreg(removed.send_hptr as *mut c_void) };
                }
                if removed.recv_dptr.is_some() {
                    let _ = unsafe { unreg(removed.recv_hptr as *mut c_void) };
                }
            }
        } else {
            i += 1;
        }
    }
}

fn get_or_register_rdma_mrs_inner(
    api: &HipApi,
    owner: Option<Weak<dyn crate::dist::CommBackend>>,
    explicit_unreg: bool,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    if std::env::var_os("DUBU_DEV_NO_UMA_RDMA_REG").is_some() {
        return None;
    }
    let (Some(reg), Some(get_dptr)) = (api.hip_host_register, api.hip_host_get_device_pointer)
    else {
        return None;
    };
    let mut entries = rdma_mr_cache().lock().unwrap_or_else(|e| e.into_inner());

    // Prune and unregister any entries whose CommBackend has been dropped.
    entries.retain(|e| {
        if !e.explicit_unreg && e.owner.as_ref().is_none_or(|w| w.strong_count() == 0) {
            if let Some(unreg) = e.unreg_fn.or(api.hip_host_unregister) {
                if e.send_dptr.is_some() {
                    let _ = unsafe { unreg(e.send_hptr as *mut c_void) };
                }
                if e.recv_dptr.is_some() {
                    let _ = unsafe { unreg(e.recv_hptr as *mut c_void) };
                }
            }
            false
        } else {
            true
        }
    });

    let sk = send_hptr as usize;
    let rk = recv_hptr as usize;
    if let Some(e) = entries.iter().find(|e| {
        e.send_hptr == sk && e.send_len == send_len && e.recv_hptr == rk && e.recv_len == recv_len
    }) {
        return match (e.send_dptr, e.recv_dptr) {
            (Some(s), Some(r)) => Some((s, r)),
            _ => None,
        };
    }

    let reg_one = |ptr: *mut c_void, len: usize| -> Option<HipDevicePtr> {
        let rc = unsafe { reg(ptr, len, HIP_HOST_REGISTER_MAPPED) };
        if rc != HIP_SUCCESS {
            tracing::debug!("hipHostRegister({len}) failed ({rc}); using async copy fallback");
            return None;
        }
        let mut dptr: HipDevicePtr = std::ptr::null_mut();
        let grc = unsafe { get_dptr(&mut dptr, ptr, 0) };
        if grc != HIP_SUCCESS || dptr.is_null() {
            if let Some(unreg) = api.hip_host_unregister {
                let _ = unsafe { unreg(ptr) };
            }
            tracing::debug!("hipHostGetDevicePointer({len}) failed ({grc}); using fallback");
            return None;
        }
        Some(dptr)
    };

    let send_dptr = reg_one(send_hptr.cast::<c_void>(), send_len);
    let recv_dptr = if send_dptr.is_some() {
        reg_one(recv_hptr as *mut c_void, recv_len)
    } else {
        None
    };
    if send_dptr.is_some()
        && recv_dptr.is_none()
        && let Some(unreg) = api.hip_host_unregister
    {
        let _ = unsafe { unreg(send_hptr.cast::<c_void>()) };
    }
    let out = match (send_dptr, recv_dptr) {
        (Some(s), Some(r)) => {
            tracing::info!(
                "hiprtc zero-copy UMA RDMA MRs registered (send={send_len}B, recv={recv_len}B)"
            );
            Some((s, r))
        }
        _ => None,
    };
    entries.push(RegisteredMrEntry {
        owner,
        explicit_unreg,
        unreg_fn: api.hip_host_unregister,
        send_hptr: sk,
        send_len,
        recv_hptr: rk,
        recv_len,
        send_dptr: out.map(|(s, _)| s),
        recv_dptr: out.map(|(_, r)| r),
    });
    out
}

fn get_or_register_rdma_mrs(
    api: &HipApi,
    comm: &Arc<dyn crate::dist::CommBackend>,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    get_or_register_rdma_mrs_inner(
        api,
        Some(Arc::downgrade(comm)),
        false,
        send_hptr,
        send_len,
        recv_hptr,
        recv_len,
    )
}

#[cfg(feature = "usb4-rdma")]
fn get_or_register_rdma_mrs_explicit(
    api: &HipApi,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    get_or_register_rdma_mrs_inner(api, None, true, send_hptr, send_len, recv_hptr, recv_len)
}

/// True for AMD CDNA data-center GPUs (`gfx942`/`gfx950`/Instinct MI300–MI350), which
/// execute Wave64 MFMA and must never enter RDNA Wave32 HIPRTC kernel paths.
#[inline]
fn is_amd_cdna_profile(profile: &crate::core::DeviceProfile) -> bool {
    if let Some(arch) = profile.arch_gen {
        return arch.is_amd_cdna();
    }
    let contains_ci = |hay: &str, needle: &str| {
        hay.len() >= needle.len()
            && hay
                .as_bytes()
                .windows(needle.len())
                .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
    };
    contains_ci(&profile.name, "instinct")
        || contains_ci(&profile.name, "mi300")
        || contains_ci(&profile.name, "mi325")
        || contains_ci(&profile.name, "mi350")
        || contains_ci(&profile.name, "mi355")
        || contains_ci(&profile.name, "mi250")
        || contains_ci(&profile.name, "mi210")
        || contains_ci(&profile.name, "gfx90")
        || contains_ci(&profile.name, "gfx94")
        || contains_ci(&profile.name, "gfx95")
}

/// True when `profile` + runtime plane configuration supports RDNA3/3.5/4 Wave32 HIPRTC.
#[inline]
fn profile_supports_rdna_hiprtc(
    profile: &crate::core::DeviceProfile,
    fixed_plane_32: bool,
) -> bool {
    profile.backend_name == "rocm-hip"
        && matches!(
            profile.family,
            crate::core::TargetFamily::AmdRdnaUma | crate::core::TargetFamily::AmdDiscrete
        )
        && fixed_plane_32
        && !is_amd_cdna_profile(profile)
}

/// True when `profile` + runtime plane configuration supports CDNA 3/4 Wave64 MFMA HIPRTC.
#[inline]
fn profile_supports_cdna_mfma(profile: &crate::core::DeviceProfile, fixed_plane_64: bool) -> bool {
    profile.backend_name == "rocm-hip" && is_amd_cdna_profile(profile) && fixed_plane_64
}

#[inline]
pub fn can_use_cdna_mfma(dev: &Device) -> bool {
    profile_supports_cdna_mfma(&dev.profile, dev.has_fixed_plane_dim(64)) && !dev.is_capturing()
}

#[inline]
pub fn can_use_hiprtc_in_graph(dev: &Device) -> bool {
    profile_supports_rdna_hiprtc(&dev.profile, dev.has_fixed_plane_dim(32))
}

#[inline]
pub fn can_use_hiprtc(dev: &Device) -> bool {
    profile_supports_rdna_hiprtc(&dev.profile, dev.has_fixed_plane_dim(32)) && !dev.is_capturing()
}

// Zero-scratch external launch helper safe during HIP graph capture when `allow_capture == true`.
// During CubeCL's `graph_prepare()` planning runs (`in_capture_window && !capturing`), we still
// register all buffer bindings with CubeCL so memory stays pinned, but discard the live GPU launch
// just like CubeCL's own kernels (preventing state/scratch corruption before `start_capture()`).
// SAFETY: launch may only enqueue work on the supplied stream within declared buffers.
unsafe fn enqueue_noscratch<const N: usize, const M: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    outputs: &[Handle; M],
    allow_capture: bool,
    launch: impl FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let in_capture_window = dev.is_capturing();
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if (capturing || in_capture_window) && !allow_capture {
                    return Err(hiprtc_err("HIPRTC op disallowed during graph capture"));
                }
                if in_capture_window && !capturing {
                    return Ok(());
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), ins, outs)
            },
        )
    }
    .is_ok()
}

// Dynamic-arity variant of `enqueue_noscratch` for multi-slot pointer-table kernels (`B <= 64`).
// SAFETY: launch may only enqueue work on the supplied stream within declared buffers.
unsafe fn enqueue_noscratch_dyn(
    dev: &Device,
    inputs: &[Handle],
    outputs: &[Handle],
    allow_capture: bool,
    launch: impl FnOnce(HipStream, &[HipDevicePtr], &[HipDevicePtr]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    let in_capture_window = dev.is_capturing();
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if (capturing || in_capture_window) && !allow_capture {
                    return Err(hiprtc_err("HIPRTC op disallowed during graph capture"));
                }
                if in_capture_window && !capturing {
                    return Ok(());
                }
                let ins: Vec<HipDevicePtr> = reads.iter().map(|r| r.ptr.cast::<c_void>()).collect();
                let outs: Vec<HipDevicePtr> =
                    writes.iter().map(|w| w.ptr.cast::<c_void>()).collect();
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), &ins, &outs)
            },
        )
    }
    .is_ok()
}

#[inline]
fn sync_cubecl(dev: &Device) -> bool {
    cubecl::future::block_on(dev.client.sync()).is_ok()
}

fn get_ptr(dev: &Device, handle: Handle) -> Option<(impl Sized, HipDevicePtr, u64)> {
    let res = dev.client.get_resource::<HipServer>(handle).ok()?;
    let (ptr, size) = {
        let r = res.resource();
        (r.ptr, r.size)
    };
    if ptr.is_null() {
        return None;
    }
    Some((res, ptr, size))
}

// Keep the fork-specific callback here. The caller uses the submission result
// to select a fallback. A future external_op port must check the written handles.
// SAFETY: launch may only enqueue work on the supplied stream, must stay within
// the declared buffers, and must not retain pointers after submission.
unsafe fn enqueue<const N: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    output: &GpuBuffer,
    scratch_bytes: usize,
    launch: impl FnOnce(
        HipStream,
        [HipDevicePtr; N],
        HipDevicePtr,
        HipDevicePtr,
    ) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    if scratch_bytes == 0 {
        return false;
    }
    // The host mutex serializes submissions only. Let CubeCL track scratch
    // alongside the output until the queued work on this stream has retired.
    let writes = [
        output.handle.clone(),
        dev.hiprtc_scratch_handle(scratch_bytes),
    ];
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("HIPRTC cannot run during graph capture"));
                }
                let inputs = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let out = writes[0].ptr.cast::<c_void>();
                let scratch = writes[1].ptr.cast::<c_void>();
                if inputs.iter().any(|p| p.is_null()) || out.is_null() || scratch.is_null() {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), inputs, out, scratch)
            },
        )
    }
    .is_ok()
}

fn conversion_layout(batch: usize, cols: usize) -> Option<(usize, usize)> {
    let elements = batch.checked_mul(cols)?;
    Some((elements, elements.checked_mul(2)?))
}

unsafe fn convert_x(
    rt: &HiprtcRuntime,
    stream: HipStream,
    kernel_name: &'static str,
    x_ptr: HipDevicePtr,
    x16_ptr: HipDevicePtr,
    total_elems: usize,
    scale: f32,
) -> Result<HipDevicePtr, ()> {
    let n_vec4 = u32::try_from(total_elems / 4).map_err(|_| ())?;
    let mut p_src = x_ptr;
    let mut p_dst = x16_ptr;
    let mut p_n = n_vec4;
    let mut p_scale = scale;
    let mut params: [*mut c_void; 4] = [
        (&mut p_src as *mut HipDevicePtr).cast(),
        (&mut p_dst as *mut HipDevicePtr).cast(),
        (&mut p_n as *mut u32).cast(),
        (&mut p_scale as *mut f32).cast(),
    ];
    let grid_x = n_vec4.div_ceil(256).max(1);
    unsafe {
        rt.launch_on_stream(
            stream,
            kernel_name,
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )?
    };
    Ok(x16_ptr)
}

#[inline]
fn grid_128x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(128)) as u32
}

#[inline]
fn grid_128x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(64)) as u32
}

#[inline]
fn grid_64x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(64) * rows.div_ceil(128)) as u32
}

#[inline]
fn grid_64x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(64) * rows.div_ceil(64)) as u32
}

#[inline]
pub fn hiprtc_gemm_enabled() -> bool {
    std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMM").is_none()
}

/// Zero-allocation synchronous device-to-host memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_read_bytes_into_slice(dev: &Device, buf: &GpuBuffer, dst: &mut [u8]) -> bool {
    if !can_use_hiprtc(dev) || dst.is_empty() {
        return false;
    }
    let Some(api) = ffi::get_api() else {
        return false;
    };
    if !sync_cubecl(dev) {
        return false;
    }
    let Some((_res, ptr, size)) = get_ptr(dev, buf.handle.clone()) else {
        return false;
    };
    if dst.len() as u64 > size {
        return false;
    }
    let rc = unsafe {
        (api.hip_memcpy)(
            dst.as_mut_ptr().cast::<c_void>(),
            ptr,
            dst.len(),
            HIP_MEMCPY_DEVICE_TO_HOST,
        )
    };
    rc == HIP_SUCCESS
}

/// Zero-allocation synchronous host-to-device memcpy via `libamdhip64` without re-syncing CubeCL.
/// Caller must ensure no pending GPU kernels read or write `buf`.
pub fn try_write_bytes_from_slice_nosync(dev: &Device, buf: &GpuBuffer, src: &[u8]) -> bool {
    if !can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    let Some(api) = ffi::get_api() else {
        return false;
    };
    let Some((_res, ptr, size)) = get_ptr(dev, buf.handle.clone()) else {
        return false;
    };
    if src.len() as u64 > size {
        return false;
    }
    let rc = unsafe {
        (api.hip_memcpy)(
            ptr,
            src.as_ptr().cast::<c_void>(),
            src.len(),
            HIP_MEMCPY_HOST_TO_DEVICE,
        )
    };
    rc == HIP_SUCCESS
}

/// Zero-allocation synchronous host-to-device memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_write_bytes_from_slice(dev: &Device, buf: &GpuBuffer, src: &[u8]) -> bool {
    if !can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    if !sync_cubecl(dev) {
        return false;
    }
    try_write_bytes_from_slice_nosync(dev, buf, src)
}

/// Returns `true` for RDNA HIPRTC kernel symbols whose device bodies are
/// guarded by `#if DUBU_HAS_WMMA` (`gfx11*` and `gfx1200`/`gfx1201`).
/// On forward `gfx1250+` targets (where `DUBU_HAS_WMMA == 0`), those kernels
/// compile to empty stubs and must never be loaded into `HiprtcRuntime::funcs`.
#[inline]
fn is_rdna_wmma_kernel_name(name: &str) -> bool {
    name.starts_with("gemm_")
        || name.starts_with("bidirectional_flash_attn_")
        || name.starts_with("causal_flash_attn_")
        || name.starts_with("moe_supertile_stage")
}

/// Launch GPU-side `f32 -> bfp16ebs8` packing directly from `x` into a HIP-mapped XDNA 2 BO.
/// If `outlier_stats_dev_addr != 0`, atomically accumulates `[clipped, nonzero, non_finite]` counts.
/// Synchronizes the active HIP stream before returning `true`.
#[allow(clippy::too_many_arguments)]
pub fn try_xdna_pack_x_f32_to_bfp16ebs8(
    dev: &Device,
    x: &GpuBuffer,
    dst_dev_addr: usize,
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
    outlier_stats_dev_addr: usize,
) -> bool {
    try_xdna_pack_x_f32_to_bfp16ebs8_offset(
        dev,
        x,
        dst_dev_addr,
        m,
        k,
        m_pad,
        k_pad,
        outlier_stats_dev_addr,
        0,
    )
}

/// Launch GPU-side `f32 -> bfp16ebs8` packing from row slice `x[row_offset..row_offset+m, :]`
/// into a HIP-mapped XDNA 2 BO or coherent pinned staging buffer.
/// If `outlier_stats_dev_addr != 0`, atomically accumulates `[clipped, nonzero, non_finite]` counts.
/// Synchronizes the active HIP stream before returning `true`.
#[allow(clippy::too_many_arguments)]
pub fn try_xdna_pack_x_f32_to_bfp16ebs8_offset(
    dev: &Device,
    x: &GpuBuffer,
    dst_dev_addr: usize,
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
    outlier_stats_dev_addr: usize,
    row_offset: usize,
) -> bool {
    if dst_dev_addr == 0 || m_pad == 0 || k_pad == 0 {
        return false;
    }
    let Ok(row_offset_u32) = u32::try_from(row_offset) else {
        return false;
    };
    let Some(rt) = runtime() else {
        return false;
    };
    if !rt.has_fn("dubu_xdna_pack_x_f32_to_bfp16ebs8") {
        return false;
    }
    let total = m_pad * (k_pad / 8);
    let grid_x = total.div_ceil(256) as u32;
    let ins = [x.handle.clone()];
    if let Some(aux) = xdna_aux_stream(rt.api) {
        let _guard = aux.lock.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let aux_stream = aux.stream as usize;
        let ready_ev = aux.ready_ev as usize;
        let queued = unsafe {
            enqueue_noscratch(dev, &ins, &[], false, move |stream, reads, _| {
                let Some(record) = rt.api.hip_event_record else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipEventRecord missing"));
                };
                let Some(wait_ev) = rt.api.hip_stream_wait_event else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipStreamWaitEvent missing"));
                };
                let ev = ready_ev as HipEvent;
                let astream = aux_stream as HipStream;
                if record(ev, stream) != HIP_SUCCESS || wait_ev(astream, ev, 0) != HIP_SUCCESS {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("XDNA aux stream event handoff failed"));
                }
                let mut p_x = reads[0];
                let mut p_dst = dst_dev_addr as HipDevicePtr;
                let mut p_m = m as c_int;
                let mut p_k = k as c_int;
                let mut p_mp = m_pad as c_int;
                let mut p_kp = k_pad as c_int;
                let mut p_stats = outlier_stats_dev_addr as HipDevicePtr;
                let mut p_row_off = row_offset_u32 as c_uint;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_dst as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_mp as *mut c_int).cast(),
                    (&mut p_kp as *mut c_int).cast(),
                    (&mut p_stats as *mut HipDevicePtr).cast(),
                    (&mut p_row_off as *mut c_uint).cast(),
                ];
                let ok = rt
                    .launch_on_stream(
                        astream,
                        "dubu_xdna_pack_x_f32_to_bfp16ebs8",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .is_ok();
                let _ = tx.send(ok);
                if ok {
                    Ok(())
                } else {
                    Err(hiprtc_err(
                        "dubu_xdna_pack_x_f32_to_bfp16ebs8 launch failed",
                    ))
                }
            })
        };
        if queued && rx.recv().unwrap_or(false) {
            return unsafe { rt.sync_stream_fast(aux.stream) }.is_ok();
        }
        return false;
    }
    unsafe {
        enqueue_noscratch(dev, &ins, &[], false, move |stream, reads, _| {
            let mut p_x = reads[0];
            let mut p_dst = dst_dev_addr as HipDevicePtr;
            let mut p_m = m as c_int;
            let mut p_k = k as c_int;
            let mut p_mp = m_pad as c_int;
            let mut p_kp = k_pad as c_int;
            let mut p_stats = outlier_stats_dev_addr as HipDevicePtr;
            let mut p_row_off = row_offset_u32 as c_uint;
            let mut params: [*mut c_void; 8] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_dst as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_mp as *mut c_int).cast(),
                (&mut p_kp as *mut c_int).cast(),
                (&mut p_stats as *mut HipDevicePtr).cast(),
                (&mut p_row_off as *mut c_uint).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dubu_xdna_pack_x_f32_to_bfp16ebs8",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dubu_xdna_pack_x_f32_to_bfp16ebs8 launch failed"))?;
            rt.sync_stream_fast(stream)
                .map_err(|()| hiprtc_err("dubu_xdna_pack_x_f32_to_bfp16ebs8 sync failed"))
        })
    }
}

/// Launch GPU-side `bf16 -> f32` unpacking directly from a HIP-mapped XDNA 2 output BO into `out`.
/// Synchronizes the active HIP stream before returning `true`.
pub fn try_xdna_unpack_y_bf16_to_f32(
    dev: &Device,
    src_dev_addr: usize,
    out: &GpuBuffer,
    m: usize,
    n: usize,
    n_pad: usize,
) -> bool {
    try_xdna_unpack_y_bf16_to_f32_offset(dev, src_dev_addr, out, m, n, n_pad, 0)
}

/// Launch GPU-side `bf16 -> f32` unpacking from a HIP-mapped XDNA 2 output BO or coherent pinned
/// staging buffer into row slice `out[row_offset..row_offset+m, :]`.
/// Synchronizes the active HIP stream before returning `true`.
pub fn try_xdna_unpack_y_bf16_to_f32_offset(
    dev: &Device,
    src_dev_addr: usize,
    out: &GpuBuffer,
    m: usize,
    n: usize,
    n_pad: usize,
    row_offset: usize,
) -> bool {
    if src_dev_addr == 0 || m == 0 || n == 0 {
        return false;
    }
    let Ok(row_offset_u32) = u32::try_from(row_offset) else {
        return false;
    };
    let Some(rt) = runtime() else {
        return false;
    };
    if !rt.has_fn("dubu_xdna_unpack_y_bf16_to_f32") {
        return false;
    }
    let total = m * n;
    let grid_x = total.div_ceil(256) as u32;
    let outs = [out.handle.clone()];
    if let Some(aux) = xdna_aux_stream(rt.api) {
        let _guard = aux.lock.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = std::sync::mpsc::sync_channel::<bool>(1);
        let aux_stream = aux.stream as usize;
        let ready_ev = aux.ready_ev as usize;
        let queued = unsafe {
            enqueue_noscratch(dev, &[], &outs, false, move |stream, _, writes| {
                let Some(record) = rt.api.hip_event_record else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipEventRecord missing"));
                };
                let Some(wait_ev) = rt.api.hip_stream_wait_event else {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("hipStreamWaitEvent missing"));
                };
                let ev = ready_ev as HipEvent;
                let astream = aux_stream as HipStream;
                if record(ev, stream) != HIP_SUCCESS || wait_ev(astream, ev, 0) != HIP_SUCCESS {
                    let _ = tx.send(false);
                    return Err(hiprtc_err("XDNA aux stream event handoff failed"));
                }
                let mut p_src = src_dev_addr as HipDevicePtr;
                let mut p_out = writes[0];
                let mut p_m = m as c_int;
                let mut p_n = n as c_int;
                let mut p_np = n_pad as c_int;
                let mut p_row_off = row_offset_u32 as c_uint;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_np as *mut c_int).cast(),
                    (&mut p_row_off as *mut c_uint).cast(),
                ];
                let ok = rt
                    .launch_on_stream(
                        astream,
                        "dubu_xdna_unpack_y_bf16_to_f32",
                        (grid_x, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                    .is_ok();
                let _ = tx.send(ok);
                if ok {
                    Ok(())
                } else {
                    Err(hiprtc_err("dubu_xdna_unpack_y_bf16_to_f32 launch failed"))
                }
            })
        };
        if queued && rx.recv().unwrap_or(false) {
            return unsafe { rt.sync_stream_fast(aux.stream) }.is_ok();
        }
        return false;
    }
    unsafe {
        enqueue_noscratch(dev, &[], &outs, false, move |stream, _, writes| {
            let mut p_src = src_dev_addr as HipDevicePtr;
            let mut p_out = writes[0];
            let mut p_m = m as c_int;
            let mut p_n = n as c_int;
            let mut p_np = n_pad as c_int;
            let mut p_row_off = row_offset_u32 as c_uint;
            let mut params: [*mut c_void; 6] = [
                (&mut p_src as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_np as *mut c_int).cast(),
                (&mut p_row_off as *mut c_uint).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dubu_xdna_unpack_y_bf16_to_f32",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dubu_xdna_unpack_y_bf16_to_f32 launch failed"))?;
            rt.sync_stream_fast(stream)
                .map_err(|()| hiprtc_err("dubu_xdna_unpack_y_bf16_to_f32 sync failed"))
        })
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn hsaco_cache_key_elf_and_lru() {
        let k1 = hsaco_cache_key(
            "gfx1151",
            "7.2",
            false,
            "-std=c++17 -O3 -ffast-math",
            "int x;",
        );
        let k2 = hsaco_cache_key(
            "gfx1151",
            "7.2",
            false,
            "-std=c++17 -O3 -ffast-math",
            "int x;",
        );
        let k3 = hsaco_cache_key(
            "gfx1150",
            "7.2",
            false,
            "-std=c++17 -O3 -ffast-math",
            "int x;",
        );
        let k4 = hsaco_cache_key("gfx1151", "7.2", true, "-std=c++17 -O3", "int x;");
        assert_eq!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
        assert_eq!(k1.len(), 64);

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut fake_elf = vec![0u8; 2048];
        fake_elf[..4].copy_from_slice(b"\x7fELF");

        let p1 = hsaco_cache_path(root, &k1);
        write_hsaco_cache(root, &p1, &fake_elf);
        assert_eq!(read_hsaco_cache(&p1).as_deref(), Some(fake_elf.as_slice()));

        // Reject corrupt non-ELF payload and delete it on read.
        let bad = hsaco_cache_path(root, &k3);
        std::fs::create_dir_all(bad.parent().unwrap()).unwrap();
        std::fs::write(&bad, vec![0x42u8; 2048]).unwrap();
        assert!(read_hsaco_cache(&bad).is_none());
        assert!(!bad.exists());

        // Evict oldest file when over budget.
        let p4 = hsaco_cache_path(root, &k4);
        write_hsaco_cache(root, &p4, &fake_elf);
        evict_hsaco_cache_lru(root, 2048);
        assert!(!p1.exists() || !p4.exists());
        assert!(p1.exists() || p4.exists());
    }

    #[test]
    fn rdna_hiprtc_dispatch_guards_rdna3_rdna4_and_excludes_cdna() {
        use crate::core::DeviceProfile;

        let strix_halo = DeviceProfile::detect(
            "AMD Radeon 8060S Graphics (gfx1151)",
            "rocm-hip",
            32,
            65536,
            true,
            true,
        );
        assert!(profile_supports_rdna_hiprtc(&strix_halo, true));
        assert!(!profile_supports_rdna_hiprtc(&strix_halo, false));

        let rdna3_dgpu = DeviceProfile::detect(
            "AMD Radeon RX 7900 XTX (gfx1100)",
            "rocm-hip",
            32,
            65536,
            true,
            false,
        );
        assert!(profile_supports_rdna_hiprtc(&rdna3_dgpu, true));

        let rdna4_dgpu = DeviceProfile::detect(
            "AMD Radeon RX 9070 XT (gfx1201)",
            "rocm-hip",
            32,
            65536,
            true,
            false,
        );
        assert!(profile_supports_rdna_hiprtc(&rdna4_dgpu, true));
        assert!(!profile_supports_cdna_mfma(&rdna4_dgpu, false));

        let rdna_next = DeviceProfile::detect(
            "AMD Radeon Graphics (gfx1250)",
            "rocm-hip",
            32,
            65536,
            true,
            false,
        );
        assert!(profile_supports_rdna_hiprtc(&rdna_next, true));
        assert!(!profile_supports_cdna_mfma(&rdna_next, false));

        let cdna3 = DeviceProfile::detect(
            "AMD Instinct MI300X (gfx942)",
            "rocm-hip",
            64,
            65536,
            true,
            false,
        );
        assert!(!profile_supports_rdna_hiprtc(&cdna3, false));
        assert!(!profile_supports_rdna_hiprtc(&cdna3, true));
        assert!(profile_supports_cdna_mfma(&cdna3, true));
        assert!(!profile_supports_cdna_mfma(&cdna3, false));

        let cdna4 = DeviceProfile::detect(
            "AMD Instinct MI350X (gfx950)",
            "rocm-hip",
            64,
            163840,
            true,
            false,
        );
        assert!(!profile_supports_rdna_hiprtc(&cdna4, false));
        assert!(!profile_supports_rdna_hiprtc(&cdna4, true));
        assert!(profile_supports_cdna_mfma(&cdna4, true));
        assert!(!profile_supports_cdna_mfma(&cdna4, false));
    }

    #[test]
    fn gfx1250_filters_out_wmma_stub_symbols() {
        for wmma_sym in [
            "gemm_f16_128x128_bk64",
            "gemm_bf16_128x128_bk64",
            "gemm_q8_0_soa_64x128_bk64",
            "gemm_q4k_direct_128x128_bk64",
            "gemm_q6k_soa_128x128_bk64",
            "gemm_uprog24_64x128_bk64",
            "gemm_rq_fmt0_64x128_bk64",
            "bidirectional_flash_attn_wmma_d64",
            "causal_flash_attn_wmma_d128",
            "causal_flash_attn_paged_wmma_d256",
            "moe_supertile_stage1_u3_ungated_wmma_i8",
            "moe_supertile_stage2_uprog24_k256_wmma_i8",
        ] {
            assert!(
                is_rdna_wmma_kernel_name(wmma_sym),
                "expected {wmma_sym} to be filtered on non-WMMA gfx1250+"
            );
        }
        for wave32_sym in [
            "cvt_f32_to_f16_vec4",
            "quantize_f32_to_q8_1_w32",
            "quantize_f32_to_q8_1_sums_w32",
            "gemv_q4k_direct_q8_1_sums_b1_sdot4_w32",
            "gemv_q6k_soa_q8_1_b1_sdot4_w32",
            "moe_stage1_u3_u2_sdot4_w32",
            "moe_supertile_build_kernel",
            "pack_f32_to_bf16_u32_fast",
        ] {
            assert!(
                !is_rdna_wmma_kernel_name(wave32_sym),
                "expected non-WMMA Wave32 kernel {wave32_sym} to remain available on gfx1250+"
            );
        }
    }
}
