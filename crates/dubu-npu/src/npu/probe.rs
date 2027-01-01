#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
use std::path::PathBuf;

use dubu_core::core::NpuCapability;
#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
use dubu_core::core::{DType, NpuBackendKind, NpuVendor, NpuZeroCopyKind};
#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
use sha2::{Digest, Sha256};

/// Classify Qualcomm Hexagon HTP architecture generation and estimated INT8 TOPS from driver/file hints.
pub fn classify_qualcomm_htp_arch(hint: &str) -> (&'static str, f64) {
    let lower = hint.to_ascii_lowercase();
    if lower.contains("v81") || lower.contains("8480") || lower.contains("x2") {
        ("hexagon-v81", 80.0)
    } else if lower.contains("v79") {
        ("hexagon-v79", 75.0)
    } else if lower.contains("v75") {
        ("hexagon-v75", 45.0)
    } else if lower.contains("v73") || lower.contains("8380") {
        ("hexagon-v73", 45.0)
    } else {
        ("hexagon-htp", 45.0)
    }
}

/// Classify AMD XDNA / XDNA 2 NPU PCI vendor & device IDs from `/sys/class/accel/accel*/device`.
pub fn classify_amd_xdna_pci_id(
    vendor_hex: &str,
    device_hex: &str,
) -> Option<(&'static str, &'static str, f64)> {
    let v = vendor_hex.trim().to_ascii_lowercase();
    let d = device_hex.trim().to_ascii_lowercase();
    if v != "0x1022" && v != "1022" {
        return None;
    }
    match d.trim_start_matches("0x") {
        "17f0" | "17f1" | "17f2" => Some(("AMD XDNA 2 NPU", "xdna2", 50.0)),
        "1502" => Some(("AMD XDNA NPU", "xdna1", 16.0)),
        _ => None,
    }
}

/// Classify AMD Ryzen AI / XDNA generation from Windows driver/runtime hints.
pub fn classify_amd_xdna_hint(hint: &str) -> (&'static str, &'static str, f64) {
    let lower = hint.to_ascii_lowercase();
    if lower.contains("xdna2")
        || lower.contains("strix")
        || lower.contains("gorgon")
        || lower.contains("17f0")
        || lower.contains("17f1")
        || lower.contains("17f2")
    {
        ("AMD XDNA 2 NPU", "xdna2", 50.0)
    } else {
        ("AMD XDNA NPU", "xdna1", 16.0)
    }
}

/// Classify Intel NPU (Core Ultra Meteor Lake / Arrow Lake / Lunar Lake / Panther Lake) PCI IDs
/// from Linux `drivers/accel/ivpu`.
pub fn classify_intel_npu_pci_id(
    vendor_hex: &str,
    device_hex: &str,
) -> Option<(&'static str, &'static str, f64)> {
    let v = vendor_hex.trim().to_ascii_lowercase();
    let d = device_hex.trim().to_ascii_lowercase();
    if v != "0x8086" && v != "8086" {
        return None;
    }
    match d.trim_start_matches("0x") {
        "7d1d" => Some(("Intel NPU 3720 (Meteor Lake)", "npu-3720", 11.5)),
        "ad1d" => Some(("Intel NPU 3720 (Arrow Lake)", "npu-3720-arl", 13.0)),
        "643e" => Some(("Intel NPU 4000 (Lunar Lake)", "npu-4000", 48.0)),
        "b03e" => Some(("Intel NPU 5000 (Panther Lake)", "npu-5000", 50.0)),
        _ => None,
    }
}

/// Classify Intel NPU generation from Windows DriverStore / runtime hints.
pub fn classify_intel_npu_hint(hint: &str) -> (&'static str, &'static str, f64) {
    let lower = hint.to_ascii_lowercase();
    if lower.contains("5000") || lower.contains("b03e") || lower.contains("panther") {
        ("Intel NPU 5000 (Panther Lake)", "npu-5000", 50.0)
    } else if lower.contains("4000") || lower.contains("643e") || lower.contains("lunar") {
        ("Intel NPU 4000 (Lunar Lake)", "npu-4000", 48.0)
    } else if lower.contains("ad1d") || lower.contains("arrow") {
        ("Intel NPU 3720 (Arrow Lake)", "npu-3720-arl", 13.0)
    } else {
        ("Intel NPU 3720 (Meteor Lake)", "npu-3720", 11.5)
    }
}

/// Estimate Apple Neural Engine architecture identifier and INT8/FP16 TOPS from Apple Silicon CPU brand.
pub fn estimate_apple_ane_tops(brand: &str) -> (&'static str, f64) {
    let lower = brand.to_ascii_lowercase();
    if lower.contains("m5") {
        ("apple-ane-m5", 45.0)
    } else if lower.contains("m4") {
        ("apple-ane-m4", 38.0)
    } else if lower.contains("m3") {
        ("apple-ane-m3", 18.0)
    } else if lower.contains("m2") || lower.contains("m1") {
        ("apple-ane-m1-m2", 15.8)
    } else {
        ("apple-ane", 15.8)
    }
}

#[cfg(any(target_os = "windows", target_os = "linux", target_os = "macos"))]
fn short_fingerprint(parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update(b"|");
    }
    let digest = h.finalize();
    digest[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
}

/// Probe all available on-die NPUs across Qualcomm, Apple, Intel, and AMD. Never fails or panics.
pub fn probe_all_npus() -> Vec<NpuCapability> {
    #[cfg(target_os = "windows")]
    {
        probe_windows_all_npus()
    }
    #[cfg(target_os = "linux")]
    {
        probe_linux_all_npus()
    }
    #[cfg(target_os = "macos")]
    {
        let cap = probe_macos_npu();
        if cap.available { vec![cap] } else { Vec::new() }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        Vec::new()
    }
}

/// Probe the primary on-die NPU and dynamically loadable runtime. Never fails or panics.
pub fn probe_npu() -> NpuCapability {
    #[cfg(target_os = "windows")]
    {
        probe_windows_npu()
    }
    #[cfg(target_os = "linux")]
    {
        probe_linux_npu()
    }
    #[cfg(target_os = "macos")]
    {
        probe_macos_npu()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        NpuCapability::unavailable("NPU probing is unsupported on this operating system")
    }
}

#[cfg(target_os = "windows")]
fn try_load_dll_symbol(
    path: &std::path::Path,
    symbol: &core::ffi::CStr,
) -> std::result::Result<(), u32> {
    let dll = crate::npu::win_dll::WinDll::open(path, true)?;
    if dll.symbol(symbol).is_some() {
        Ok(())
    } else {
        Err(127)
    }
}

#[cfg(target_os = "windows")]
#[derive(Clone, Debug)]
struct WindowsL0Vpu {
    device_id: u32,
    name: String,
}

#[cfg(target_os = "windows")]
fn probe_windows_intel_l0_vpu(
    path: &std::path::Path,
) -> std::result::Result<Option<WindowsL0Vpu>, String> {
    const ZE_RESULT_SUCCESS: i32 = 0;
    const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
    const ZE_DEVICE_TYPE_VPU: u32 = 5;
    const INTEL_VENDOR_ID: u32 = 0x8086;

    #[repr(C)]
    struct ZeDeviceProperties {
        stype: u32,
        p_next: *mut core::ffi::c_void,
        device_type: u32,
        vendor_id: u32,
        device_id: u32,
        flags: u32,
        subdevice_id: u32,
        core_clock_rate: u32,
        max_mem_alloc_size: u64,
        max_hardware_contexts: u32,
        max_command_queue_priority: u32,
        num_threads_per_eu: u32,
        physical_eu_simd_width: u32,
        num_eus_per_subslice: u32,
        num_subslices_per_slice: u32,
        num_slices: u32,
        timer_resolution: u64,
        timestamp_valid_bits: u32,
        kernel_timestamp_valid_bits: u32,
        uuid: [u8; 16],
        name: [u8; 256],
    }

    type ZeInitFn = unsafe extern "system" fn(u32) -> i32;
    type ZeDriverGetFn = unsafe extern "system" fn(*mut u32, *mut *mut core::ffi::c_void) -> i32;
    type ZeDeviceGetFn = unsafe extern "system" fn(
        *mut core::ffi::c_void,
        *mut u32,
        *mut *mut core::ffi::c_void,
    ) -> i32;
    type ZeDeviceGetPropsFn =
        unsafe extern "system" fn(*mut core::ffi::c_void, *mut ZeDeviceProperties) -> i32;

    let dll = crate::npu::win_dll::WinDll::open(path, true)
        .map_err(|err| format!("Win32 error {err}"))?;

    let (Some(p_init), Some(p_drv_get), Some(p_dev_get), Some(p_dev_props)) = (
        dll.symbol(c"zeInit"),
        dll.symbol(c"zeDriverGet"),
        dll.symbol(c"zeDeviceGet"),
        dll.symbol(c"zeDeviceGetProperties"),
    ) else {
        return Err("missing Level Zero enumeration exports".to_owned());
    };
    // SAFETY: function pointers match `ze_api.h` signatures in `ze_loader.dll`.
    let ze_init: ZeInitFn = unsafe { core::mem::transmute(p_init) };
    let ze_driver_get: ZeDriverGetFn = unsafe { core::mem::transmute(p_drv_get) };
    let ze_device_get: ZeDeviceGetFn = unsafe { core::mem::transmute(p_dev_get) };
    let ze_device_get_props: ZeDeviceGetPropsFn = unsafe { core::mem::transmute(p_dev_props) };

    let rc = unsafe { ze_init(0) };
    if rc != ZE_RESULT_SUCCESS {
        return Err(format!("zeInit returned 0x{:08x}", rc as u32));
    }

    let mut drv_count: u32 = 0;
    if unsafe { ze_driver_get(&raw mut drv_count, core::ptr::null_mut()) } != ZE_RESULT_SUCCESS
        || drv_count == 0
    {
        return Ok(None);
    }
    let mut drivers = vec![core::ptr::null_mut(); drv_count as usize];
    if unsafe { ze_driver_get(&raw mut drv_count, drivers.as_mut_ptr()) } != ZE_RESULT_SUCCESS {
        return Ok(None);
    }

    for drv in drivers.into_iter().take(drv_count as usize) {
        let mut dev_count: u32 = 0;
        if unsafe { ze_device_get(drv, &raw mut dev_count, core::ptr::null_mut()) }
            != ZE_RESULT_SUCCESS
            || dev_count == 0
        {
            continue;
        }
        let mut devs = vec![core::ptr::null_mut(); dev_count as usize];
        if unsafe { ze_device_get(drv, &raw mut dev_count, devs.as_mut_ptr()) } != ZE_RESULT_SUCCESS
        {
            continue;
        }
        for dev in devs.into_iter().take(dev_count as usize) {
            // SAFETY: all-zero initialized C struct with `stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES`.
            let mut props: ZeDeviceProperties = unsafe { core::mem::zeroed() };
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if unsafe { ze_device_get_props(dev, &raw mut props) } == ZE_RESULT_SUCCESS
                && props.device_type == ZE_DEVICE_TYPE_VPU
                && (props.vendor_id == INTEL_VENDOR_ID || props.vendor_id == 0)
            {
                let end = props
                    .name
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(props.name.len());
                let name = String::from_utf8_lossy(&props.name[..end])
                    .trim()
                    .to_owned();
                return Ok(Some(WindowsL0Vpu {
                    device_id: props.device_id,
                    name,
                }));
            }
        }
    }
    Ok(None)
}

#[cfg(target_os = "windows")]
struct WindowsProbeResult {
    found: Vec<NpuCapability>,
    note: String,
}

#[cfg(target_os = "windows")]
fn probe_windows_internal() -> WindowsProbeResult {
    use std::fs;

    let mut qnn_candidates: Vec<PathBuf> = Vec::new();
    let mut qnn_hints: Vec<String> = Vec::new();
    let mut intel_lz_candidates: Vec<PathBuf> = Vec::new();
    let mut intel_ov_candidates: Vec<PathBuf> = Vec::new();
    let mut intel_hints: Vec<String> = Vec::new();
    let mut amd_candidates: Vec<PathBuf> = Vec::new();
    let mut amd_hints: Vec<String> = Vec::new();

    if let Ok(sdk_root) = std::env::var("QNN_SDK_ROOT") {
        let root = PathBuf::from(sdk_root);
        for sub in [
            "lib/aarch64-windows-msvc/QnnHtp.dll",
            "lib/arm64x-windows-msvc/QnnHtp.dll",
            "lib/x86_64-windows-msvc/QnnHtp.dll",
        ] {
            let p = root.join(sub);
            if p.is_file() {
                qnn_candidates.push(p);
            }
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(NpuVendor::QualcommHexagon) {
        let p = PathBuf::from(dir.to_string_lossy().replace('/', "\\")).join("QnnHtp.dll");
        if p.is_file() {
            qnn_candidates.push(p);
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(NpuVendor::IntelNpu) {
        let p = PathBuf::from(dir.to_string_lossy().replace('/', "\\")).join("openvino_c.dll");
        if p.is_file() {
            intel_ov_candidates.push(p);
        }
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR") {
        let root = PathBuf::from(ov_dir);
        for sub in [
            "runtime/bin/intel64/Release/openvino_c.dll",
            "bin/openvino_c.dll",
            "openvino_c.dll",
        ] {
            let p = root.join(sub);
            if p.is_file() {
                intel_ov_candidates.push(p);
            }
        }
    }
    for env_key in ["XILINX_XRT", "RYZEN_AI_INSTALLATION_PATH"] {
        if let Ok(val) = std::env::var(env_key) {
            let root = PathBuf::from(val);
            for sub in [
                "xrt_coreutil.dll",
                "bin/xrt_coreutil.dll",
                "lib/xrt_coreutil.dll",
            ] {
                let p = root.join(sub);
                if p.is_file() {
                    amd_candidates.push(p);
                }
            }
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for (file, vendor_idx) in [
            ("QnnHtp.dll", 0u8),
            ("ze_intel_vpu.dll", 1),
            ("ze_loader.dll", 1),
            ("openvino_c.dll", 2),
            ("xrt_coreutil.dll", 3),
        ] {
            let p = dir.join(file);
            if p.is_file() {
                match vendor_idx {
                    0 => qnn_candidates.push(p),
                    1 => intel_lz_candidates.push(p),
                    2 => intel_ov_candidates.push(p),
                    _ => amd_candidates.push(p),
                }
            }
        }
    }

    for (sys_path, vendor_idx) in [
        (r"C:\Windows\System32\QnnHtp.dll", 0u8),
        (r"C:\Windows\System32\ze_intel_vpu.dll", 1),
        (r"C:\Windows\System32\ze_loader.dll", 1),
        (r"C:\Windows\System32\AMD\xrt_coreutil.dll", 3),
    ] {
        let p = PathBuf::from(sys_path);
        if p.is_file() {
            match vendor_idx {
                0 => qnn_candidates.push(p),
                1 => intel_lz_candidates.push(p),
                _ => amd_candidates.push(p),
            }
        }
    }

    let driver_repo = PathBuf::from(r"C:\Windows\System32\DriverStore\FileRepository");
    if let Ok(entries) = fs::read_dir(&driver_repo) {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_dir()
                    && p.file_name().and_then(|n| n.to_str()).is_some_and(|name| {
                        let l = name.to_ascii_lowercase();
                        l.starts_with("qcnspmcdm")
                            || l.starts_with("microsofteffectpack")
                            || l.starts_with("voiceassistantdriver")
                            || l.starts_with("npu")
                            || l.starts_with("ivpu")
                            || l.starts_with("intel_vpu")
                            || l.starts_with("mup")
                            || l.starts_with("amdipu")
                            || l.starts_with("amdxdna")
                    })
            })
            .collect();
        dirs.sort();
        for dir in dirs {
            let dir_name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let is_qualcomm = dir_name.starts_with("qcnspmcdm")
                || dir_name.starts_with("microsofteffectpack")
                || dir_name.starts_with("voiceassistantdriver");
            let is_intel = dir_name.starts_with("npu")
                || dir_name.starts_with("ivpu")
                || dir_name.starts_with("intel_vpu")
                || dir_name.starts_with("mup");
            let is_amd = dir_name.starts_with("amdipu") || dir_name.starts_with("amdxdna");

            if is_qualcomm {
                qnn_hints.push(dir_name.clone());
            } else if is_intel {
                intel_hints.push(dir_name.clone());
            } else if is_amd {
                amd_hints.push(dir_name.clone());
            }

            let mut scan_dirs = vec![dir.clone()];
            let htp_dir = dir.join("HTP");
            if htp_dir.is_dir() {
                scan_dirs.push(htp_dir);
            }
            for sd in scan_dirs {
                if let Ok(sub_entries) = fs::read_dir(&sd) {
                    for sub in sub_entries.filter_map(|e| e.ok().map(|e| e.path())) {
                        let Some(fname) = sub.file_name().and_then(|n| n.to_str()) else {
                            continue;
                        };
                        let lower = fname.to_ascii_lowercase();
                        if is_qualcomm {
                            if lower.contains("v81")
                                || lower.contains("v73")
                                || lower.contains("v79")
                            {
                                qnn_hints.push(fname.to_owned());
                            }
                            if lower == "qnnhtp.dll" {
                                qnn_candidates.push(sub);
                            }
                        } else if is_intel {
                            intel_hints.push(fname.to_owned());
                            if lower == "ze_intel_vpu.dll" || lower == "ze_loader.dll" {
                                intel_lz_candidates.push(sub);
                            } else if lower == "openvino_c.dll" {
                                intel_ov_candidates.push(sub);
                            }
                        } else if is_amd {
                            amd_hints.push(fname.to_owned());
                            if lower == "xrt_coreutil.dll" {
                                amd_candidates.push(sub);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut found = Vec::new();
    let mut errors = Vec::new();

    // 1. Qualcomm Hexagon
    let (qnn_arch, qnn_tops) = classify_qualcomm_htp_arch(&qnn_hints.join(" "));
    for cand in &qnn_candidates {
        match try_load_dll_symbol(cand, c"QnnInterface_getProviders") {
            Ok(()) => {
                let qnn_ver = crate::npu::backend::qnn_htp::query_qnn_provider_info(cand).ok();
                let has_ort_qnn =
                    crate::npu::backend::qnn_htp::windows_ort_qnn::discover_ort_qnn_dll(Some(cand))
                        .is_some();
                let mut device_name = if qnn_arch == "hexagon-v81" {
                    "Qualcomm Hexagon NPU (V81 / Snapdragon X2)".to_owned()
                } else {
                    format!("Qualcomm Hexagon NPU ({qnn_arch})")
                };
                if let Some(info) = qnn_ver {
                    let (cmaj, cmin, cpat) = info.core_api_version;
                    device_name = format!("{device_name} [QNN {cmaj}.{cmin}.{cpat}]");
                }
                let fp =
                    short_fingerprint(&["qualcomm-qnn-htp", qnn_arch, &cand.to_string_lossy()]);
                found.push(NpuCapability {
                    available: true,
                    vendor: NpuVendor::QualcommHexagon,
                    backend: NpuBackendKind::QualcommQnnHtp,
                    device_name,
                    arch_id: qnn_arch.to_owned(),
                    estimated_tops: qnn_tops,
                    supported_dtypes: vec![DType::F16, DType::Q8_0, DType::Q4_0],
                    supports_raw_gemm: has_ort_qnn,
                    supports_stateful_kv: true,
                    zero_copy: NpuZeroCopyKind::FastRpcSharedMem,
                    runtime_path: Some(cand.clone()),
                    unavailable_reason: None,
                    fingerprint: fp,
                });
                break;
            }
            Err(code) => errors.push(format!("Qualcomm {}: Win32 error {code}", cand.display())),
        }
    }

    // 2. Intel NPU (Level Zero VPU enumeration / OpenVINO)
    let (hint_name, hint_arch, hint_tops) = classify_intel_npu_hint(&intel_hints.join(" "));
    if let Some(ov_disc) = crate::npu::backend::intel_npu::discover_openvino_c_lib()
        && !intel_ov_candidates.iter().any(|p| p == &ov_disc)
    {
        intel_ov_candidates.insert(0, ov_disc);
    }
    let ov_live_info = intel_ov_candidates.iter().find_map(|p| {
        crate::npu::backend::intel_npu::probe_openvino_npu_device(p).map(|info| (p.clone(), info))
    });
    let mut intel_loaded = false;
    for cand in &intel_lz_candidates {
        match probe_windows_intel_l0_vpu(cand) {
            Ok(Some(vpu)) => {
                let id_hex = format!("0x{:04x}", vpu.device_id);
                let (intel_name, intel_arch, intel_tops) =
                    classify_intel_npu_pci_id("0x8086", &id_hex).unwrap_or_else(|| {
                        if !vpu.name.is_empty() {
                            let (n, a, t) = classify_intel_npu_hint(&vpu.name);
                            if intel_hints.is_empty() {
                                (n, a, t)
                            } else {
                                (hint_name, hint_arch, hint_tops)
                            }
                        } else {
                            (hint_name, hint_arch, hint_tops)
                        }
                    });
                let (backend, supports_raw_gemm, runtime_path, device_name) =
                    if let Some((ref ov_path, ref ov_info)) = ov_live_info {
                        let name = match ov_info.driver_version.as_deref() {
                            Some(drv) if !drv.is_empty() => {
                                format!("{intel_name} [{}, DRV {drv}]", ov_info.full_device_name)
                            }
                            _ => format!("{intel_name} [{}]", ov_info.full_device_name),
                        };
                        (
                            NpuBackendKind::IntelOpenVino,
                            true,
                            Some(ov_path.clone()),
                            name,
                        )
                    } else {
                        (
                            NpuBackendKind::IntelLevelZero,
                            false,
                            Some(cand.clone()),
                            intel_name.to_owned(),
                        )
                    };
                let fp = short_fingerprint(&[
                    if supports_raw_gemm {
                        "intel-ov"
                    } else {
                        "intel-l0"
                    },
                    intel_arch,
                    &id_hex,
                    &runtime_path
                        .as_deref()
                        .unwrap_or(cand.as_path())
                        .to_string_lossy(),
                ]);
                found.push(NpuCapability {
                    available: true,
                    vendor: NpuVendor::IntelNpu,
                    backend,
                    device_name,
                    arch_id: intel_arch.to_owned(),
                    estimated_tops: intel_tops,
                    supported_dtypes: vec![DType::F16, DType::Q8_0, DType::Q4_0],
                    supports_raw_gemm,
                    supports_stateful_kv: true,
                    zero_copy: NpuZeroCopyKind::LevelZeroUsm,
                    runtime_path,
                    unavailable_reason: None,
                    fingerprint: fp,
                });
                intel_loaded = true;
                break;
            }
            Ok(None) => errors.push(format!(
                "Intel L0 {}: initialized with no active ZE_DEVICE_TYPE_VPU (NPU) device",
                cand.display()
            )),
            Err(reason) => errors.push(format!("Intel L0 {}: {reason}", cand.display())),
        }
    }
    if !intel_loaded && let Some((ov_path, ov_info)) = ov_live_info {
        let (ov_name, ov_arch, ov_tops) = if !intel_hints.is_empty() {
            (hint_name, hint_arch, hint_tops)
        } else {
            classify_intel_npu_hint(&ov_info.full_device_name)
        };
        let device_name = match ov_info.driver_version.as_deref() {
            Some(drv) if !drv.is_empty() => {
                format!("{ov_name} [{}, DRV {drv}]", ov_info.full_device_name)
            }
            _ => format!("{ov_name} [{}]", ov_info.full_device_name),
        };
        let fp = short_fingerprint(&["intel-ov", ov_arch, &ov_path.to_string_lossy()]);
        found.push(NpuCapability {
            available: true,
            vendor: NpuVendor::IntelNpu,
            backend: NpuBackendKind::IntelOpenVino,
            device_name,
            arch_id: ov_arch.to_owned(),
            estimated_tops: ov_tops,
            supported_dtypes: vec![DType::F16, DType::Q8_0, DType::Q4_0],
            supports_raw_gemm: true,
            supports_stateful_kv: true,
            zero_copy: NpuZeroCopyKind::LevelZeroUsm,
            runtime_path: Some(ov_path),
            unavailable_reason: None,
            fingerprint: fp,
        });
    }

    // 3. AMD XDNA (Windows XRT)
    let (amd_name, amd_arch, amd_tops) = classify_amd_xdna_hint(&amd_hints.join(" "));
    for cand in &amd_candidates {
        match try_load_dll_symbol(cand, c"xrtDeviceOpen") {
            Ok(()) => {
                let fp = short_fingerprint(&["amd-xrt-win", amd_arch, &cand.to_string_lossy()]);
                found.push(NpuCapability {
                    available: true,
                    vendor: NpuVendor::AmdXdna,
                    backend: NpuBackendKind::AmdXrt,
                    device_name: amd_name.to_owned(),
                    arch_id: amd_arch.to_owned(),
                    estimated_tops: amd_tops,
                    supported_dtypes: vec![DType::Q8_0, DType::Q4_0, DType::BF16, DType::F16],
                    supports_raw_gemm: true,
                    supports_stateful_kv: false,
                    zero_copy: NpuZeroCopyKind::DmaBufSva,
                    runtime_path: Some(cand.clone()),
                    unavailable_reason: None,
                    fingerprint: fp,
                });
                break;
            }
            Err(code) => errors.push(format!("AMD XRT {}: Win32 error {code}", cand.display())),
        }
    }

    let note = if errors.is_empty() {
        "no Qualcomm QnnHtp.dll, Intel Level Zero / OpenVINO NPU, or AMD xrt_coreutil.dll runtime found on Windows"
            .to_owned()
    } else {
        format!("NPU runtime probe failed: {}", errors.join("; "))
    };
    WindowsProbeResult { found, note }
}

#[cfg(target_os = "windows")]
fn probe_windows_all_npus() -> Vec<NpuCapability> {
    probe_windows_internal().found
}

#[cfg(target_os = "windows")]
fn probe_windows_npu() -> NpuCapability {
    let res = probe_windows_internal();
    res.found
        .into_iter()
        .next()
        .unwrap_or_else(|| NpuCapability::unavailable(res.note))
}

#[cfg(target_os = "linux")]
fn linux_dlopen_any(candidates: &[&str]) -> Option<PathBuf> {
    use std::ffi::CString;

    for candidate in candidates {
        let Ok(cstr) = CString::new(*candidate) else {
            continue;
        };
        // SAFETY: `cstr` is a valid NUL-terminated path/soname.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            unsafe {
                libc::dlclose(handle);
            }
            return Some(PathBuf::from(candidate));
        }
    }
    None
}

#[cfg(target_os = "linux")]
struct LinuxProbeResult {
    found: Vec<NpuCapability>,
    note: String,
}

#[cfg(target_os = "linux")]
fn probe_linux_internal() -> LinuxProbeResult {
    use std::fs;
    use std::os::unix::fs::OpenOptionsExt;

    let accel_dir = PathBuf::from("/sys/class/accel");
    if !accel_dir.is_dir() {
        return LinuxProbeResult {
            found: Vec::new(),
            note: "/sys/class/accel not present (amdxdna / intel_vpu driver not loaded)".to_owned(),
        };
    }

    let mut found = Vec::new();
    let mut denied_nodes = Vec::new();
    let mut matched_devices = 0usize;

    if let Ok(entries) = fs::read_dir(&accel_dir) {
        let mut nodes: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        nodes.sort();
        for sys_node in nodes {
            let Some(node_name) = sys_node.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let vendor = fs::read_to_string(sys_node.join("device/vendor")).unwrap_or_default();
            let device = fs::read_to_string(sys_node.join("device/device")).unwrap_or_default();
            let dev_path = PathBuf::from("/dev/accel").join(node_name);

            if let Some((dev_name, arch_id, tops)) = classify_amd_xdna_pci_id(&vendor, &device) {
                matched_devices += 1;
                if let Ok(xdna_dev) =
                    crate::npu::backend::amd_xdna::linux_xdna::AmdXdnaDevice::open(&dev_path)
                {
                    let summary = xdna_dev.query_summary().ok();
                    let real_tops = summary
                        .as_ref()
                        .filter(|s| s.npu_tops_max > 0)
                        .map_or(tops, |s| s.npu_tops_max as f64);
                    let real_name = match &summary {
                        Some(s) => format!(
                            "{dev_name} ({}x{} AIE{}.{}, FW {}.{}.{}.{}, {} MHz)",
                            s.aie_cols,
                            s.aie_core_rows,
                            s.aie_version.0,
                            s.aie_version.1,
                            s.firmware_version.0,
                            s.firmware_version.1,
                            s.firmware_version.2,
                            s.firmware_version.3,
                            s.npu_clk_max_mhz
                        ),
                        None => dev_name.to_owned(),
                    };
                    let xrt_path = linux_dlopen_any(&[
                        "/opt/xilinx/xrt/lib/libxrt_coreutil.so.2",
                        "/opt/xilinx/xrt/lib/libxrt_coreutil.so",
                        "/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2",
                        "/usr/lib/libxrt_coreutil.so",
                        "libxrt_coreutil.so.2",
                        "libxrt_coreutil.so",
                    ]);
                    let backend = if xrt_path.is_some() {
                        NpuBackendKind::AmdXrt
                    } else {
                        NpuBackendKind::AmdXdnaIoctl
                    };
                    let xclbin_dir = crate::npu::backend::amd_xdna::find_xdna_xclbin_dir();
                    let has_xclbin = xclbin_dir.as_deref().is_some_and(|d| {
                        crate::npu::backend::amd_xdna::find_xdna_gemm_xclbin(d).is_some()
                            && crate::npu::backend::amd_xdna::find_xrt_bridge_lib(Some(d)).is_some()
                    });
                    let fp = short_fingerprint(&["amd-xdna", arch_id, &dev_path.to_string_lossy()]);
                    found.push(NpuCapability {
                        available: true,
                        vendor: NpuVendor::AmdXdna,
                        backend,
                        device_name: real_name,
                        arch_id: arch_id.to_owned(),
                        estimated_tops: real_tops,
                        supported_dtypes: vec![DType::Q8_0, DType::Q4_0, DType::BF16, DType::F16],
                        supports_raw_gemm: has_xclbin,
                        supports_stateful_kv: false,
                        zero_copy: NpuZeroCopyKind::DmaBufSva,
                        runtime_path: xrt_path.or(Some(dev_path)),
                        unavailable_reason: None,
                        fingerprint: fp,
                    });
                } else {
                    denied_nodes.push(format!("AMD XDNA {}", dev_path.display()));
                }
            } else if let Some((dev_name, arch_id, tops)) =
                classify_intel_npu_pci_id(&vendor, &device)
            {
                matched_devices += 1;
                if fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok()
                {
                    let ov_live = crate::npu::backend::intel_npu::discover_openvino_c_lib()
                        .and_then(|p| {
                            crate::npu::backend::intel_npu::probe_openvino_npu_device(&p)
                                .map(|info| (p, info))
                        });
                    let l0_path = linux_dlopen_any(&[
                        "libze_intel_vpu.so.1",
                        "libze_intel_vpu.so",
                        "/usr/lib/x86_64-linux-gnu/libze_intel_vpu.so.1",
                        "libze_loader.so.1",
                        "libze_loader.so",
                    ]);
                    let (backend, supports_raw_gemm, runtime_path, full_name) =
                        if let Some((ov_path, ov_info)) = ov_live {
                            let label = match ov_info.driver_version.as_deref() {
                                Some(drv) if !drv.is_empty() => {
                                    format!("{dev_name} [{}, DRV {drv}]", ov_info.full_device_name)
                                }
                                _ => format!("{dev_name} [{}]", ov_info.full_device_name),
                            };
                            (NpuBackendKind::IntelOpenVino, true, Some(ov_path), label)
                        } else if let Some(p) = l0_path {
                            (
                                NpuBackendKind::IntelLevelZero,
                                false,
                                Some(p),
                                dev_name.to_owned(),
                            )
                        } else {
                            (
                                NpuBackendKind::IntelLevelZero,
                                false,
                                Some(dev_path),
                                dev_name.to_owned(),
                            )
                        };
                    let fp = short_fingerprint(&["intel-npu", arch_id, node_name]);
                    found.push(NpuCapability {
                        available: true,
                        vendor: NpuVendor::IntelNpu,
                        backend,
                        device_name: full_name,
                        arch_id: arch_id.to_owned(),
                        estimated_tops: tops,
                        supported_dtypes: vec![DType::F16, DType::Q8_0, DType::Q4_0],
                        supports_raw_gemm,
                        supports_stateful_kv: true,
                        zero_copy: NpuZeroCopyKind::DmaBufSva,
                        runtime_path,
                        unavailable_reason: None,
                        fingerprint: fp,
                    });
                } else {
                    denied_nodes.push(format!("Intel NPU {}", dev_path.display()));
                }
            }
        }
    }

    let note = if !denied_nodes.is_empty() {
        format!(
            "detected {} but lacked read/write permissions (add user to the 'render' group)",
            denied_nodes.join(", ")
        )
    } else if matched_devices == 0 {
        "no AMD XDNA or Intel NPU (/dev/accel/accel*) device detected".to_owned()
    } else {
        "Linux NPU probe did not find an accessible device".to_owned()
    };
    LinuxProbeResult { found, note }
}

#[cfg(target_os = "linux")]
fn probe_linux_all_npus() -> Vec<NpuCapability> {
    probe_linux_internal().found
}

#[cfg(target_os = "linux")]
fn probe_linux_npu() -> NpuCapability {
    let res = probe_linux_internal();
    res.found
        .into_iter()
        .next()
        .unwrap_or_else(|| NpuCapability::unavailable(res.note))
}

#[cfg(target_os = "macos")]
fn probe_macos_npu() -> NpuCapability {
    use std::ffi::CString;

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> core::ffi::c_int;
    }

    fn sysctl_string(name: &str) -> Option<String> {
        let cname = CString::new(name).ok()?;
        let mut len: usize = 0;
        let rc = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                core::ptr::null_mut(),
                &raw mut len,
                core::ptr::null(),
                0,
            )
        };
        if rc != 0 || len == 0 {
            return None;
        }
        let mut buf = vec![0u8; len];
        let rc2 = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                buf.as_mut_ptr().cast(),
                &raw mut len,
                core::ptr::null(),
                0,
            )
        };
        if rc2 != 0 {
            return None;
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8(buf).ok()
    }

    let brand = sysctl_string("machdep.cpu.brand_string").unwrap_or_default();
    let is_apple_silicon =
        brand.to_ascii_lowercase().contains("apple") || cfg!(target_arch = "aarch64");
    if !is_apple_silicon {
        return NpuCapability::unavailable("Apple Neural Engine requires Apple Silicon");
    }

    let fw = "/System/Library/Frameworks/CoreML.framework/CoreML";
    let cfw = CString::new(fw).unwrap();
    // SAFETY: valid framework path.
    let handle = unsafe { libc::dlopen(cfw.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return NpuCapability::unavailable(
            "failed to load CoreML.framework for Apple Neural Engine",
        );
    }
    unsafe {
        libc::dlclose(handle);
    }

    let (arch_id, tops) = estimate_apple_ane_tops(&brand);
    let fp = short_fingerprint(&["apple-ane", arch_id, &brand]);
    NpuCapability {
        available: true,
        vendor: NpuVendor::AppleAne,
        backend: NpuBackendKind::AppleCoreMl,
        device_name: if brand.is_empty() {
            "Apple Neural Engine".to_owned()
        } else {
            format!("Apple Neural Engine ({brand})")
        },
        arch_id: arch_id.to_owned(),
        estimated_tops: tops,
        supported_dtypes: vec![DType::F16, DType::Q4_0, DType::Q8_0],
        supports_raw_gemm: true,
        supports_stateful_kv: true,
        zero_copy: NpuZeroCopyKind::IoSurface,
        runtime_path: Some(PathBuf::from(fw)),
        unavailable_reason: None,
        fingerprint: fp,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifiers_cover_all_four_vendors() {
        // Qualcomm
        assert_eq!(
            classify_qualcomm_htp_arch("qcnspmcdm8480 QnnHtpV81StubDrv.dll"),
            ("hexagon-v81", 80.0)
        );
        assert_eq!(
            classify_qualcomm_htp_arch("QnnHtpV73StubDrv.dll"),
            ("hexagon-v73", 45.0)
        );
        // AMD
        assert_eq!(
            classify_amd_xdna_pci_id("0x1022", "0x17f0"),
            Some(("AMD XDNA 2 NPU", "xdna2", 50.0))
        );
        assert_eq!(
            classify_amd_xdna_pci_id("0x1022", "0x1502"),
            Some(("AMD XDNA NPU", "xdna1", 16.0))
        );
        assert_eq!(
            classify_amd_xdna_hint("amdxdna_strix"),
            ("AMD XDNA 2 NPU", "xdna2", 50.0)
        );
        assert_eq!(classify_amd_xdna_pci_id("0x8086", "0x17f0"), None);
        // Intel
        assert_eq!(
            classify_intel_npu_pci_id("0x8086", "0x7d1d"),
            Some(("Intel NPU 3720 (Meteor Lake)", "npu-3720", 11.5))
        );
        assert_eq!(
            classify_intel_npu_pci_id("0x8086", "0xad1d"),
            Some(("Intel NPU 3720 (Arrow Lake)", "npu-3720-arl", 13.0))
        );
        assert_eq!(
            classify_intel_npu_pci_id("0x8086", "0x643e"),
            Some(("Intel NPU 4000 (Lunar Lake)", "npu-4000", 48.0))
        );
        assert_eq!(
            classify_intel_npu_pci_id("0x8086", "0xb03e"),
            Some(("Intel NPU 5000 (Panther Lake)", "npu-5000", 50.0))
        );
        assert_eq!(
            classify_intel_npu_hint("npu_4000_lunar"),
            ("Intel NPU 4000 (Lunar Lake)", "npu-4000", 48.0)
        );
        assert_eq!(classify_intel_npu_pci_id("0x1022", "0x643e"), None);
        // Apple
        assert_eq!(
            estimate_apple_ane_tops("Apple M4 Max"),
            ("apple-ane-m4", 38.0)
        );
        assert_eq!(
            estimate_apple_ane_tops("Apple M3 Pro"),
            ("apple-ane-m3", 18.0)
        );
        assert_eq!(
            estimate_apple_ane_tops("Apple M2"),
            ("apple-ane-m1-m2", 15.8)
        );
    }

    #[test]
    fn probe_npu_never_panics() {
        let cap = probe_npu();
        assert!(!cap.fingerprint.is_empty());
        if !cap.available {
            assert!(cap.unavailable_reason.is_some());
        }
        let all = probe_all_npus();
        if cap.available {
            assert!(!all.is_empty());
        }
    }
}
