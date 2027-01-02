use std::fs;
use std::path::{Path, PathBuf};

#[cfg(any(target_os = "windows", target_os = "macos"))]
use dubu_core::core::NpuVendor;

use super::artifacts::managed_npu_runtime_root;
use super::fix::load_auto_deps_state;
use super::{
    DepCheck, DepStatus, DependencyReport, StackDependencyReport, XDNA_MIN_MEMLOCK_BYTES,
    auto_deps_allowed,
};

fn command_exists(name: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| {
        let candidate = dir.join(name);
        #[cfg(target_os = "windows")]
        {
            if candidate.is_file() || dir.join(format!("{name}.exe")).is_file() {
                return true;
            }
            false
        }
        #[cfg(not(target_os = "windows"))]
        {
            candidate.is_file()
        }
    })
}

fn collect_gpu_checks() -> Vec<DepCheck> {
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "macos", target_os = "windows")),
        allow(unused_mut)
    )]
    let mut checks = Vec::new();
    #[cfg(target_os = "linux")]
    {
        if Path::new("/dev/kfd").exists() {
            let rw = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/kfd")
                .is_ok();
            checks.push(DepCheck {
                vendor: "amd".to_owned(),
                name: "/dev/kfd".to_owned(),
                status: if rw { DepStatus::Ok } else { DepStatus::Warn },
                detail: if rw {
                    "accessible".to_owned()
                } else {
                    "exists but not read/write accessible".to_owned()
                },
                hint: if rw {
                    None
                } else {
                    Some("sudo usermod -aG render,video \"$USER\"".to_owned())
                },
            });
        }
        let mut render_ok = false;
        let mut render_seen = false;
        if let Ok(entries) = fs::read_dir("/dev/dri") {
            for e in entries.filter_map(|e| e.ok()) {
                let name = e.file_name();
                if name.to_string_lossy().starts_with("renderD") {
                    render_seen = true;
                    if fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(e.path())
                        .is_ok()
                    {
                        render_ok = true;
                    }
                }
            }
        }
        if render_seen {
            checks.push(DepCheck {
                vendor: "linux".to_owned(),
                name: "/dev/dri/renderD*".to_owned(),
                status: if render_ok {
                    DepStatus::Ok
                } else {
                    DepStatus::Warn
                },
                detail: if render_ok {
                    "accessible".to_owned()
                } else {
                    "exists but not read/write accessible".to_owned()
                },
                hint: if render_ok {
                    None
                } else {
                    Some("sudo usermod -aG render,video \"$USER\"".to_owned())
                },
            });
        }
        for (label, candidates) in [
            (
                "Vulkan loader",
                &[
                    "libvulkan.so.1",
                    "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
                    "/usr/lib64/libvulkan.so.1",
                ][..],
            ),
            (
                "ROCm HIP runtime",
                &[
                    "libamdhip64.so.7",
                    "libamdhip64.so.6",
                    "libamdhip64.so",
                    "/opt/rocm/lib/libamdhip64.so",
                    "/usr/lib64/libamdhip64.so.7",
                ][..],
            ),
            (
                "ROCm HIPRTC compiler",
                &[
                    "libhiprtc.so",
                    "/opt/rocm/lib/libhiprtc.so",
                    "/usr/lib64/libhiprtc.so",
                ][..],
            ),
            (
                "CUDA runtime",
                &["libcudart.so.13", "libcudart.so.12", "libcudart.so"][..],
            ),
        ] {
            if let Some(lib) = linux_dlopen_any(candidates) {
                checks.push(DepCheck {
                    vendor: "linux".to_owned(),
                    name: label.to_owned(),
                    status: DepStatus::Ok,
                    detail: format!("loaded {lib}"),
                    hint: None,
                });
            }
        }
        if let Ok(dlp) = std::env::var("HIP_DEVICE_LIB_PATH")
            && !dlp.trim().is_empty()
        {
            let ok = Path::new(dlp.trim()).is_dir();
            checks.push(DepCheck {
                vendor: "amd".to_owned(),
                name: "HIP_DEVICE_LIB_PATH".to_owned(),
                status: if ok { DepStatus::Ok } else { DepStatus::Warn },
                detail: dlp,
                hint: (!ok).then(|| "Set HIP_DEVICE_LIB_PATH to ROCm bitcode directory".to_owned()),
            });
        }
    }
    #[cfg(target_os = "macos")]
    {
        // macOS dyld shared cache omits loose binaries under /System/Library/Frameworks,
        // so probe the framework bundle directory and fall back to dlopen().
        let metal_path = "/System/Library/Frameworks/Metal.framework/Metal";
        let metal = std::path::Path::new("/System/Library/Frameworks/Metal.framework").is_dir()
            || std::path::Path::new(metal_path).exists()
            || linux_dlopen_any(&[metal_path]).is_some();
        checks.push(DepCheck {
            vendor: "apple".to_owned(),
            name: "Metal.framework".to_owned(),
            status: if metal {
                DepStatus::Ok
            } else {
                DepStatus::Warn
            },
            detail: if metal {
                "available".to_owned()
            } else {
                "not found".to_owned()
            },
            hint: None,
        });
    }
    #[cfg(target_os = "windows")]
    {
        let dx12 = Path::new(r"C:\Windows\System32\d3d12.dll").is_file();
        let vk = Path::new(r"C:\Windows\System32\vulkan-1.dll").is_file();
        checks.push(DepCheck {
            vendor: "windows".to_owned(),
            name: "Direct3D 12".to_owned(),
            status: if dx12 { DepStatus::Ok } else { DepStatus::Warn },
            detail: if dx12 {
                "d3d12.dll available".to_owned()
            } else {
                "d3d12.dll missing".to_owned()
            },
            hint: None,
        });
        checks.push(DepCheck {
            vendor: "windows".to_owned(),
            name: "Vulkan loader".to_owned(),
            status: if vk { DepStatus::Ok } else { DepStatus::Warn },
            detail: if vk {
                "vulkan-1.dll available".to_owned()
            } else {
                "vulkan-1.dll missing".to_owned()
            },
            hint: None,
        });
        let dxc_dir = managed_npu_runtime_root().join("dxc");
        let has_dxc = find_windows_dll_pair("dxcompiler.dll", "dxil.dll", &dxc_dir);
        checks.push(DepCheck {
            vendor: "dxc".to_owned(),
            name: "DirectX Shader Compiler (SM 6.x)".to_owned(),
            status: if has_dxc.is_some() {
                DepStatus::Ok
            } else {
                DepStatus::Warn
            },
            detail: has_dxc.as_ref().map_or_else(
                || "dxcompiler.dll / dxil.dll not found (DX12 falls back to FXC SM 5.1)".to_owned(),
                |p| format!("available at {}", p.display()),
            ),
            hint: has_dxc
                .is_none()
                .then(|| "Run 'dubu deps install dxc'".to_owned()),
        });
        let ndprov = find_windows_ndprov();
        checks.push(DepCheck {
            vendor: "rdma".to_owned(),
            name: "Windows USB4 RDMA (ndprov.dll)".to_owned(),
            status: if ndprov.is_some() {
                DepStatus::Ok
            } else {
                DepStatus::Warn
            },
            detail: ndprov.as_ref().map_or_else(
                || "ndprov.dll not found (optional for USB4 P2P NDv2 RDMA)".to_owned(),
                |p| format!("available at {}", p.display()),
            ),
            hint: ndprov
                .is_none()
                .then(|| "Run 'dubu deps install rdma'".to_owned()),
        });
        for (vendor, name, dlls) in [
            ("nvidia", "CUDA runtime", &["nvcuda.dll"][..]),
            (
                "amd",
                "ROCm HIP runtime",
                &["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"][..],
            ),
        ] {
            if let Some(found) = dlls.iter().find_map(|d| find_on_system_or_path(d)) {
                checks.push(DepCheck {
                    vendor: vendor.to_owned(),
                    name: name.to_owned(),
                    status: DepStatus::Ok,
                    detail: format!("available at {}", found.display()),
                    hint: None,
                });
            }
        }
    }
    checks
}

#[cfg(target_os = "windows")]
fn find_on_system_or_path(name: &str) -> Option<PathBuf> {
    let sys = Path::new(r"C:\Windows\System32").join(name);
    if sys.is_file() {
        return Some(sys);
    }
    let path_var = std::env::var_os("PATH")?;
    std::env::split_paths(&path_var)
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

#[cfg(target_os = "windows")]
fn find_windows_dll_pair(a: &str, b: &str, managed_dir: &Path) -> Option<PathBuf> {
    if managed_dir.join(a).is_file() && managed_dir.join(b).is_file() {
        return Some(managed_dir.join(a));
    }
    let sys_a = Path::new(r"C:\Windows\System32").join(a);
    let sys_b = Path::new(r"C:\Windows\System32").join(b);
    if sys_a.is_file() && sys_b.is_file() {
        return Some(sys_a);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.join(a).is_file() && dir.join(b).is_file() {
            return Some(dir.join(a));
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn find_windows_ndprov() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("DUBU_NDPROV_PATH")
        && !env_p.trim().is_empty()
    {
        let p = PathBuf::from(env_p.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let managed = managed_npu_runtime_root().join("rdma").join("ndprov.dll");
    if managed.is_file() {
        return Some(managed);
    }
    let default_tools = PathBuf::from(r"C:\Tools\windows-usb4-rdma\ndprov.dll");
    if default_tools.is_file() {
        return Some(default_tools);
    }
    find_on_system_or_path("ndprov.dll")
}

/// Pure helper returning boot-parameter guidance when runtime `ttm.pages_limit` exceeds
/// the active `amdgpu` `mem_info_gtt_total` window by more than 1 GiB.
pub fn evaluate_ttm_gtt_mismatch(pages_limit: u64, gtt_total_bytes: u64) -> Option<String> {
    if pages_limit == 0 || gtt_total_bytes == 0 {
        return None;
    }
    let requested_bytes = pages_limit.saturating_mul(4096);
    if requested_bytes <= gtt_total_bytes.saturating_add(1024 * 1024 * 1024) {
        return None;
    }
    let gtt_mib = requested_bytes / (1024 * 1024);
    Some(format!(
        "ttm.pages_limit={pages_limit} (~{gtt_mib} MiB) exceeds active amdgpu mem_info_gtt_total ({} MiB); add kernel cmdline args: amdgpu.gttsize={gtt_mib} ttm.pages_limit={pages_limit}",
        gtt_total_bytes / (1024 * 1024)
    ))
}

fn collect_host_checks() -> Vec<DepCheck> {
    let mut checks = Vec::new();
    #[cfg(target_os = "linux")]
    {
        let has_rdmad = command_exists("usb4-rdmad");
        let has_tb_cfg = Path::new("/sys/kernel/config/thunderbolt/stream").is_dir();
        if has_rdmad || has_tb_cfg {
            let busy_poll =
                fs::read_to_string("/sys/module/thunderbolt_stream/parameters/busy_poll")
                    .ok()
                    .map(|s| s.trim().to_owned());
            let bp_note = busy_poll
                .as_deref()
                .map(|v| format!(", busy_poll={v}"))
                .unwrap_or_default();
            checks.push(DepCheck {
                vendor: "rdma".to_owned(),
                name: "USB4 RDMA (usb4-rdmad)".to_owned(),
                status: if has_rdmad && has_tb_cfg {
                    DepStatus::Ok
                } else {
                    DepStatus::Warn
                },
                detail: format!("usb4-rdmad={has_rdmad}, configfs_stream={has_tb_cfg}{bp_note}"),
                hint: (!has_tb_cfg).then(|| {
                    "Mount configfs / load thunderbolt_stream kernel module for USB4 RDMA"
                        .to_owned()
                }),
            });
        }
        if let Ok(raw_pages) = fs::read_to_string("/sys/module/ttm/parameters/pages_limit")
            && let Ok(pages_limit) = raw_pages.trim().parse::<u64>()
        {
            let mut max_gtt = 0u64;
            if let Ok(entries) = fs::read_dir("/sys/class/drm") {
                for e in entries.filter_map(|e| e.ok()) {
                    let name = e.file_name();
                    if !name.to_string_lossy().starts_with("card") {
                        continue;
                    }
                    if let Ok(raw_gtt) =
                        fs::read_to_string(e.path().join("device/mem_info_gtt_total"))
                        && let Ok(gtt) = raw_gtt.trim().parse::<u64>()
                    {
                        max_gtt = max_gtt.max(gtt);
                    }
                }
            }
            if let Some(warn) = evaluate_ttm_gtt_mismatch(pages_limit, max_gtt) {
                checks.push(DepCheck {
                    vendor: "amd".to_owned(),
                    name: "AMDGPU GTT / TTM pages_limit".to_owned(),
                    status: DepStatus::Warn,
                    detail: warn,
                    hint: Some(
                        "Apply amdgpu.gttsize and ttm.pages_limit on the kernel command line and reboot"
                            .to_owned(),
                    ),
                });
            }
        }
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: valid writable `rlimit` pointer.
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rl) } == 0 {
            let soft = if rl.rlim_cur == libc::RLIM_INFINITY {
                u64::MAX
            } else {
                rl.rlim_cur
            };
            let hard = if rl.rlim_max == libc::RLIM_INFINITY {
                u64::MAX
            } else {
                rl.rlim_max
            };
            let fmt_lim = |v: u64| {
                if v == u64::MAX {
                    "unlimited".to_owned()
                } else {
                    format!("{} MiB", v / (1024 * 1024))
                }
            };
            let ok = soft >= XDNA_MIN_MEMLOCK_BYTES;
            checks.push(DepCheck {
                vendor: "linux".to_owned(),
                name: "RLIMIT_MEMLOCK".to_owned(),
                status: if ok { DepStatus::Ok } else { DepStatus::Warn },
                detail: format!("soft={}, hard={}", fmt_lim(soft), fmt_lim(hard)),
                hint: if ok {
                    None
                } else {
                    Some(
                        "Run 'dubu doctor --fix deps' or set '* - memlock unlimited' in /etc/security/limits.d/99-dubu-xdna.conf"
                            .to_owned(),
                    )
                },
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        checks.push(DepCheck {
            vendor: std::env::consts::OS.to_owned(),
            name: "Host limits".to_owned(),
            status: DepStatus::Ok,
            detail: "managed by OS".to_owned(),
            hint: None,
        });
    }
    checks
}

/// Produce a unified dependency report across GPU, host limits, NPU runtimes, and optional media tools.
pub fn check_stack_dependencies(media_enabled: bool) -> StackDependencyReport {
    let root = managed_npu_runtime_root();
    let media_checks = if media_enabled {
        let has_ffmpeg = command_exists("ffmpeg");
        vec![DepCheck {
            vendor: "media".to_owned(),
            name: "ffmpeg".to_owned(),
            status: if has_ffmpeg {
                DepStatus::Ok
            } else {
                DepStatus::Warn
            },
            detail: if has_ffmpeg {
                "found on PATH".to_owned()
            } else {
                "not found on PATH (optional for audio/video transcoding)".to_owned()
            },
            hint: if has_ffmpeg {
                None
            } else {
                Some("Install ffmpeg with your OS package manager".to_owned())
            },
        }]
    } else {
        Vec::new()
    };
    StackDependencyReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        auto_deps_enabled: auto_deps_allowed(),
        managed_state: load_auto_deps_state(&root),
        managed_runtime_root: root,
        gpu_checks: collect_gpu_checks(),
        host_checks: collect_host_checks(),
        npu: check_npu_dependencies(),
        media_checks,
    }
}

/// Current soft `RLIMIT_MEMLOCK` in bytes on Linux (`u64::MAX` when unlimited).
#[cfg(target_os = "linux")]
pub fn current_memlock_limit_bytes() -> Option<u64> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid writable `rlimit` pointer.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rl) };
    if rc != 0 {
        return None;
    }
    if rl.rlim_cur == libc::RLIM_INFINITY {
        Some(u64::MAX)
    } else {
        Some(rl.rlim_cur)
    }
}

/// Inspect OS drivers, device permissions, and vendor NPU runtimes used by `dubu-npu`.
pub fn check_npu_dependencies() -> DependencyReport {
    let npus = crate::npu::probe_all_npus();
    let ready = !npus.is_empty();
    let mut checks = Vec::new();

    #[cfg(target_os = "linux")]
    collect_linux_checks(&npus, &mut checks);

    #[cfg(target_os = "windows")]
    collect_windows_checks(&npus, &mut checks);

    #[cfg(target_os = "macos")]
    collect_macos_checks(&npus, &mut checks);

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    checks.push(DepCheck {
        vendor: "platform".to_owned(),
        name: "NPU runtime".to_owned(),
        status: DepStatus::Warn,
        detail: "NPU offload is not supported on this OS; GPU inference remains available"
            .to_owned(),
        hint: None,
    });

    DependencyReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        ready,
        detected_npus: npus.len(),
        checks,
    }
}

#[cfg(unix)]
fn linux_dlopen_any(candidates: &[&str]) -> Option<String> {
    use std::ffi::CString;

    for candidate in candidates {
        let Ok(cstr) = CString::new(*candidate) else {
            continue;
        };
        // SAFETY: `cstr` is a valid NUL-terminated path or soname.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            unsafe {
                libc::dlclose(handle);
            }
            return Some((*candidate).to_owned());
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn collect_linux_checks(npus: &[dubu_core::core::NpuCapability], checks: &mut Vec<DepCheck>) {
    use std::os::unix::fs::OpenOptionsExt;

    let accel_dir = PathBuf::from("/sys/class/accel");
    if !accel_dir.is_dir() {
        checks.push(DepCheck {
            vendor: "linux".to_owned(),
            name: "Kernel accel subsystem".to_owned(),
            status: DepStatus::Warn,
            detail: "/sys/class/accel not present".to_owned(),
            hint: Some(
                "Load amdxdna (Linux 6.14+) or intel_vpu (Linux 6.10+) kernel driver for NPU offload"
                    .to_owned(),
            ),
        });
        return;
    }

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

            if let Some((dev_name, _, _)) = crate::npu::classify_amd_xdna_pci_id(&vendor, &device) {
                matched_devices += 1;
                let rw_ok = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok();
                if !rw_ok {
                    checks.push(DepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} device node"),
                        status: DepStatus::Missing,
                        detail: format!("cannot open {} read/write", dev_path.display()),
                        hint: Some(
                            "Add user to the render group: sudo usermod -aG render \"$USER\" && newgrp render"
                                .to_owned(),
                        ),
                    });
                    continue;
                }

                if let Some(memlock) = current_memlock_limit_bytes()
                    && memlock < XDNA_MIN_MEMLOCK_BYTES
                {
                    checks.push(DepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} memlock limit"),
                        status: DepStatus::Warn,
                        detail: format!(
                            "RLIMIT_MEMLOCK is {} MiB (< 64 MiB required for XRT ring mmap)",
                            memlock / (1024 * 1024)
                        ),
                        hint: Some(
                            "Run 'ulimit -l unlimited' or add '* - memlock unlimited' to /etc/security/limits.d/99-dubu-xdna.conf"
                                .to_owned(),
                        ),
                    });
                }

                if let Some(xrt) = linux_dlopen_any(&[
                    "/opt/xilinx/xrt/lib/libxrt_coreutil.so.2",
                    "/opt/xilinx/xrt/lib/libxrt_coreutil.so",
                    "/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2",
                    "/usr/lib64/libxrt_coreutil.so.2",
                    "/usr/lib64/libxrt_coreutil.so",
                    "/usr/lib/libxrt_coreutil.so",
                    "libxrt_coreutil.so.2",
                    "libxrt_coreutil.so",
                ]) {
                    let has_xclbin = crate::npu::backend::amd_xdna::find_xdna_xclbin_dir()
                        .as_deref()
                        .is_some_and(|d| {
                            crate::npu::backend::amd_xdna::find_xdna_gemm_xclbin(d).is_some()
                        });
                    let has_bridge =
                        crate::npu::backend::amd_xdna::find_xrt_bridge_lib(None).is_some();
                    if has_xclbin && has_bridge {
                        checks.push(DepCheck {
                            vendor: "amd".to_owned(),
                            name: format!("{dev_name} (XRT)"),
                            status: DepStatus::Ok,
                            detail: format!(
                                "{} accessible, runtime {xrt}, audio_gemm.xclbin + bridge ready",
                                dev_path.display()
                            ),
                            hint: None,
                        });
                    } else {
                        checks.push(DepCheck {
                            vendor: "amd".to_owned(),
                            name: format!("{dev_name} (XRT artifacts)"),
                            status: DepStatus::Warn,
                            detail: format!(
                                "{} accessible ({xrt}); xclbin={has_xclbin}, bridge={has_bridge}",
                                dev_path.display()
                            ),
                            hint: Some(
                                "Run 'dubu doctor --fix npu' for audio_gemm.xclbin and 'crates/dubu-npu/native/build-xrt-bridge.sh' to build libdubu_xrt_bridge.so"
                                    .to_owned(),
                            ),
                        });
                    }
                } else {
                    checks.push(DepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} (ioctl fallback)"),
                        status: DepStatus::Warn,
                        detail: format!(
                            "{} accessible; libxrt_coreutil.so not found (using direct amdxdna ioctl fallback)",
                            dev_path.display()
                        ),
                        hint: Some(
                            "Install AMD XRT or set XILINX_XRT, then run 'dubu doctor --fix npu'"
                                .to_owned(),
                        ),
                    });
                }
            } else if let Some((dev_name, _, _)) =
                crate::npu::classify_intel_npu_pci_id(&vendor, &device)
            {
                matched_devices += 1;
                let rw_ok = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok();
                if !rw_ok {
                    checks.push(DepCheck {
                        vendor: "intel".to_owned(),
                        name: format!("{dev_name} device node"),
                        status: DepStatus::Missing,
                        detail: format!("cannot open {} read/write", dev_path.display()),
                        hint: Some(
                            "Add user to the render group: sudo usermod -aG render \"$USER\" && newgrp render"
                                .to_owned(),
                        ),
                    });
                    continue;
                }

                let l0 = linux_dlopen_any(&[
                    "libze_intel_vpu.so.1",
                    "libze_intel_vpu.so",
                    "/usr/lib/x86_64-linux-gnu/libze_intel_vpu.so.1",
                    "/usr/lib64/libze_intel_vpu.so.1",
                    "/usr/lib64/libze_loader.so.1",
                    "libze_loader.so.1",
                    "libze_loader.so",
                ]);
                let ov = if l0.is_none() {
                    crate::npu::backend::intel_npu::discover_openvino_c_lib()
                        .map(|p| p.display().to_string())
                } else {
                    None
                };

                if let Some(rt) = l0.or(ov) {
                    checks.push(DepCheck {
                        vendor: "intel".to_owned(),
                        name: dev_name.to_owned(),
                        status: DepStatus::Ok,
                        detail: format!("{} accessible, runtime {rt}", dev_path.display()),
                        hint: None,
                    });
                } else {
                    checks.push(DepCheck {
                        vendor: "intel".to_owned(),
                        name: format!("{dev_name} runtime"),
                        status: DepStatus::Warn,
                        detail: format!(
                            "{} accessible, but Level Zero / OpenVINO library was not loaded",
                            dev_path.display()
                        ),
                        hint: Some(
                            "Run 'dubu doctor --fix npu' to install minimal OpenVINO runtime"
                                .to_owned(),
                        ),
                    });
                }
            }
        }
    }

    if matched_devices == 0 && npus.is_empty() {
        checks.push(DepCheck {
            vendor: "linux".to_owned(),
            name: "NPU hardware".to_owned(),
            status: DepStatus::Warn,
            detail: "no AMD XDNA or Intel NPU device detected; GPU inference will run without NPU offload"
                .to_owned(),
            hint: None,
        });
    }
}

#[cfg(target_os = "windows")]
fn collect_windows_checks(npus: &[dubu_core::core::NpuCapability], checks: &mut Vec<DepCheck>) {
    let mut qnn_hint_seen = std::env::var_os("QNN_SDK_ROOT").is_some();
    let mut intel_hint_seen = std::env::var_os("OPENVINO_DIR").is_some();
    let mut amd_hint_seen = std::env::var_os("XILINX_XRT").is_some()
        || std::env::var_os("RYZEN_AI_INSTALLATION_PATH").is_some();

    for sys in [
        r"C:\Windows\System32\QnnHtp.dll",
        r"C:\Windows\System32\ze_intel_vpu.dll",
        r"C:\Windows\System32\ze_loader.dll",
        r"C:\Windows\System32\AMD\xrt_coreutil.dll",
    ] {
        let p = PathBuf::from(sys);
        if p.is_file() {
            if sys.contains("QnnHtp") {
                qnn_hint_seen = true;
            } else if sys.contains("ze_") {
                intel_hint_seen = true;
            } else {
                amd_hint_seen = true;
            }
        }
    }

    if let Ok(entries) = fs::read_dir(r"C:\Windows\System32\DriverStore\FileRepository") {
        for entry in entries.filter_map(|e| e.ok()) {
            let Some(name) = entry.file_name().to_str().map(str::to_ascii_lowercase) else {
                continue;
            };
            if name.starts_with("qcnspmcdm")
                || name.starts_with("microsofteffectpack")
                || name.starts_with("voiceassistantdriver")
            {
                qnn_hint_seen = true;
            } else if name.starts_with("npu")
                || name.starts_with("ivpu")
                || name.starts_with("intel_vpu")
                || name.starts_with("mup")
            {
                intel_hint_seen = true;
            } else if name.starts_with("amdipu") || name.starts_with("amdxdna") {
                amd_hint_seen = true;
            }
        }
    }

    let has_qnn = npus
        .iter()
        .any(|n| n.vendor == NpuVendor::QualcommHexagon && n.available);
    let has_intel = npus
        .iter()
        .any(|n| n.vendor == NpuVendor::IntelNpu && n.available);
    let has_amd = npus
        .iter()
        .any(|n| n.vendor == NpuVendor::AmdXdna && n.available);

    for cap in npus.iter().filter(|n| n.available) {
        let vendor = match cap.vendor {
            NpuVendor::QualcommHexagon => "qualcomm",
            NpuVendor::IntelNpu => "intel",
            NpuVendor::AmdXdna => "amd",
            NpuVendor::AppleAne => "apple",
            NpuVendor::None => "none",
        };
        let rt = cap
            .runtime_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "loaded".to_owned());
        checks.push(DepCheck {
            vendor: vendor.to_owned(),
            name: cap.device_name.clone(),
            status: DepStatus::Ok,
            detail: format!("runtime {rt}"),
            hint: None,
        });
    }

    if !has_qnn && (qnn_hint_seen || std::env::consts::ARCH == "aarch64") {
        checks.push(DepCheck {
            vendor: "qualcomm".to_owned(),
            name: "Qualcomm Hexagon HTP runtime".to_owned(),
            status: if qnn_hint_seen {
                DepStatus::Missing
            } else {
                DepStatus::Warn
            },
            detail: "QnnHtp.dll not loaded".to_owned(),
            hint: Some(
                "Run 'dubu doctor --fix npu' to install verified ORT QNN HTP runtime, or set QNN_SDK_ROOT"
                    .to_owned(),
            ),
        });
    }

    if !has_intel && intel_hint_seen {
        checks.push(DepCheck {
            vendor: "intel".to_owned(),
            name: "Intel NPU runtime".to_owned(),
            status: DepStatus::Missing,
            detail: "ze_intel_vpu.dll / openvino_c.dll did not initialize an active VPU device"
                .to_owned(),
            hint: Some(
                "Run 'dubu doctor --fix npu' to install minimal OpenVINO runtime or install Intel NPU WHQL driver"
                    .to_owned(),
            ),
        });
    }

    if !has_amd && amd_hint_seen {
        checks.push(DepCheck {
            vendor: "amd".to_owned(),
            name: "AMD XDNA XRT runtime".to_owned(),
            status: DepStatus::Missing,
            detail: "xrt_coreutil.dll not loaded".to_owned(),
            hint: Some(
                "Install AMD Ryzen AI / XDNA NPU driver or set RYZEN_AI_INSTALLATION_PATH / XILINX_XRT (xrt_coreutil.dll)"
                    .to_owned(),
            ),
        });
    }

    if checks.is_empty() {
        checks.push(DepCheck {
            vendor: "windows".to_owned(),
            name: "NPU hardware".to_owned(),
            status: DepStatus::Warn,
            detail: "no Windows NPU hardware or runtime detected; GPU inference will run without NPU offload"
                .to_owned(),
            hint: None,
        });
    }
}

#[cfg(target_os = "macos")]
fn collect_macos_checks(npus: &[dubu_core::core::NpuCapability], checks: &mut Vec<DepCheck>) {
    if let Some(cap) = npus
        .iter()
        .find(|n| n.vendor == NpuVendor::AppleAne && n.available)
    {
        checks.push(DepCheck {
            vendor: "apple".to_owned(),
            name: cap.device_name.clone(),
            status: DepStatus::Ok,
            detail: "/System/Library/Frameworks/CoreML.framework/CoreML loaded".to_owned(),
            hint: None,
        });
    } else {
        checks.push(DepCheck {
            vendor: "apple".to_owned(),
            name: "Apple Neural Engine".to_owned(),
            status: DepStatus::Warn,
            detail: "Apple Neural Engine requires Apple Silicon with CoreML.framework".to_owned(),
            hint: Some("Verify CoreML.framework is available on an Apple Silicon Mac".to_owned()),
        });
    }
}
