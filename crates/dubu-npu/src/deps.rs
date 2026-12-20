#[cfg(any(target_os = "windows", target_os = "macos"))]
use dubu_core::NpuVendor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuDepStatus {
    Ok,
    Warn,
    Missing,
}

impl NpuDepStatus {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Missing => "missing",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuDepCheck {
    pub vendor: String,
    pub name: String,
    pub status: NpuDepStatus,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuDependencyReport {
    pub os: String,
    pub arch: String,
    pub ready: bool,
    pub detected_npus: usize,
    pub checks: Vec<NpuDepCheck>,
}

/// Inspect OS drivers, device permissions, and vendor NPU runtimes used by `dubu-npu`.
pub fn check_npu_dependencies() -> NpuDependencyReport {
    let npus = crate::probe_all_npus();
    let ready = !npus.is_empty();
    let mut checks = Vec::new();

    #[cfg(target_os = "linux")]
    collect_linux_checks(&npus, &mut checks);

    #[cfg(target_os = "windows")]
    collect_windows_checks(&npus, &mut checks);

    #[cfg(target_os = "macos")]
    collect_macos_checks(&npus, &mut checks);

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    checks.push(NpuDepCheck {
        vendor: "platform".to_owned(),
        name: "NPU runtime".to_owned(),
        status: NpuDepStatus::Warn,
        detail: "NPU offload is not supported on this OS; GPU inference remains available"
            .to_owned(),
        hint: None,
    });

    NpuDependencyReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        ready,
        detected_npus: npus.len(),
        checks,
    }
}

#[cfg(target_os = "linux")]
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
fn collect_linux_checks(npus: &[dubu_core::NpuCapability], checks: &mut Vec<NpuDepCheck>) {
    use std::fs;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::PathBuf;

    let accel_dir = PathBuf::from("/sys/class/accel");
    if !accel_dir.is_dir() {
        checks.push(NpuDepCheck {
            vendor: "linux".to_owned(),
            name: "Kernel accel subsystem".to_owned(),
            status: NpuDepStatus::Warn,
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

            if let Some((dev_name, _, _)) = crate::classify_amd_xdna_pci_id(&vendor, &device) {
                matched_devices += 1;
                let rw_ok = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok();
                if !rw_ok {
                    checks.push(NpuDepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} device node"),
                        status: NpuDepStatus::Missing,
                        detail: format!("cannot open {} read/write", dev_path.display()),
                        hint: Some(
                            "Add user to the render group: sudo usermod -aG render \"$USER\" && newgrp render"
                                .to_owned(),
                        ),
                    });
                    continue;
                }

                if let Some(xrt) = linux_dlopen_any(&[
                    "/opt/xilinx/xrt/lib/libxrt_coreutil.so.2",
                    "/opt/xilinx/xrt/lib/libxrt_coreutil.so",
                    "/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2",
                    "/usr/lib/libxrt_coreutil.so",
                    "libxrt_coreutil.so.2",
                    "libxrt_coreutil.so",
                ]) {
                    checks.push(NpuDepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} (XRT)"),
                        status: NpuDepStatus::Ok,
                        detail: format!("{} accessible, runtime {xrt}", dev_path.display()),
                        hint: None,
                    });
                } else {
                    checks.push(NpuDepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} (ioctl fallback)"),
                        status: NpuDepStatus::Warn,
                        detail: format!(
                            "{} accessible; libxrt_coreutil.so not found (using direct amdxdna ioctl fallback)",
                            dev_path.display()
                        ),
                        hint: Some(
                            "Install AMD XRT or set XILINX_XRT for full XRT support".to_owned(),
                        ),
                    });
                }
            } else if let Some((dev_name, _, _)) =
                crate::classify_intel_npu_pci_id(&vendor, &device)
            {
                matched_devices += 1;
                let rw_ok = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok();
                if !rw_ok {
                    checks.push(NpuDepCheck {
                        vendor: "intel".to_owned(),
                        name: format!("{dev_name} device node"),
                        status: NpuDepStatus::Missing,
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
                    "libze_loader.so.1",
                    "libze_loader.so",
                ]);
                let ov = if l0.is_none() {
                    linux_dlopen_any(&["libopenvino_c.so", "libopenvino.so"])
                } else {
                    None
                };

                if let Some(rt) = l0.or(ov) {
                    checks.push(NpuDepCheck {
                        vendor: "intel".to_owned(),
                        name: dev_name.to_owned(),
                        status: NpuDepStatus::Ok,
                        detail: format!("{} accessible, runtime {rt}", dev_path.display()),
                        hint: None,
                    });
                } else {
                    checks.push(NpuDepCheck {
                        vendor: "intel".to_owned(),
                        name: format!("{dev_name} runtime"),
                        status: NpuDepStatus::Warn,
                        detail: format!(
                            "{} accessible, but Level Zero / OpenVINO library was not loaded",
                            dev_path.display()
                        ),
                        hint: Some(
                            "Install Intel NPU Level Zero driver (libze_intel_vpu / libze_loader) or OpenVINO runtime"
                                .to_owned(),
                        ),
                    });
                }
            }
        }
    }

    if matched_devices == 0 && npus.is_empty() {
        checks.push(NpuDepCheck {
            vendor: "linux".to_owned(),
            name: "NPU hardware".to_owned(),
            status: NpuDepStatus::Warn,
            detail: "no AMD XDNA or Intel NPU device detected; GPU inference will run without NPU offload"
                .to_owned(),
            hint: None,
        });
    }
}

#[cfg(target_os = "windows")]
fn collect_windows_checks(npus: &[dubu_core::NpuCapability], checks: &mut Vec<NpuDepCheck>) {
    use std::fs;
    use std::path::PathBuf;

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
        checks.push(NpuDepCheck {
            vendor: vendor.to_owned(),
            name: cap.device_name.clone(),
            status: NpuDepStatus::Ok,
            detail: format!("runtime {rt}"),
            hint: None,
        });
    }

    if !has_qnn && (qnn_hint_seen || std::env::consts::ARCH == "aarch64") {
        checks.push(NpuDepCheck {
            vendor: "qualcomm".to_owned(),
            name: "Qualcomm Hexagon HTP runtime".to_owned(),
            status: if qnn_hint_seen {
                NpuDepStatus::Missing
            } else {
                NpuDepStatus::Warn
            },
            detail: "QnnHtp.dll not loaded".to_owned(),
            hint: Some(
                "Install Qualcomm NPU driver via Windows Update or set QNN_SDK_ROOT to the Qualcomm AI Engine Direct SDK (QnnHtp.dll)"
                    .to_owned(),
            ),
        });
    }

    if !has_intel && intel_hint_seen {
        checks.push(NpuDepCheck {
            vendor: "intel".to_owned(),
            name: "Intel NPU runtime".to_owned(),
            status: NpuDepStatus::Missing,
            detail: "ze_intel_vpu.dll / openvino_c.dll did not initialize an active VPU device"
                .to_owned(),
            hint: Some(
                "Install Intel NPU Driver with Level Zero (ze_loader.dll / ze_intel_vpu.dll) or set OPENVINO_DIR (openvino_c.dll)"
                    .to_owned(),
            ),
        });
    }

    if !has_amd && amd_hint_seen {
        checks.push(NpuDepCheck {
            vendor: "amd".to_owned(),
            name: "AMD XDNA XRT runtime".to_owned(),
            status: NpuDepStatus::Missing,
            detail: "xrt_coreutil.dll not loaded".to_owned(),
            hint: Some(
                "Install AMD Ryzen AI / XDNA NPU driver or set RYZEN_AI_INSTALLATION_PATH / XILINX_XRT (xrt_coreutil.dll)"
                    .to_owned(),
            ),
        });
    }

    if checks.is_empty() {
        checks.push(NpuDepCheck {
            vendor: "windows".to_owned(),
            name: "NPU hardware".to_owned(),
            status: NpuDepStatus::Warn,
            detail: "no Windows NPU hardware or runtime detected; GPU inference will run without NPU offload"
                .to_owned(),
            hint: None,
        });
    }
}

#[cfg(target_os = "macos")]
fn collect_macos_checks(npus: &[dubu_core::NpuCapability], checks: &mut Vec<NpuDepCheck>) {
    if let Some(cap) = npus
        .iter()
        .find(|n| n.vendor == NpuVendor::AppleAne && n.available)
    {
        checks.push(NpuDepCheck {
            vendor: "apple".to_owned(),
            name: cap.device_name.clone(),
            status: NpuDepStatus::Ok,
            detail: "/System/Library/Frameworks/CoreML.framework/CoreML loaded".to_owned(),
            hint: None,
        });
    } else {
        checks.push(NpuDepCheck {
            vendor: "apple".to_owned(),
            name: "Apple Neural Engine".to_owned(),
            status: NpuDepStatus::Warn,
            detail: "Apple Neural Engine requires Apple Silicon with CoreML.framework".to_owned(),
            hint: Some("Verify CoreML.framework is available on an Apple Silicon Mac".to_owned()),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_npu_dependencies_never_panics_and_roundtrips_json() {
        let report = check_npu_dependencies();
        assert!(!report.os.is_empty());
        assert!(!report.arch.is_empty());
        assert!(!report.checks.is_empty());

        let json = serde_json::to_string(&report).expect("serialize NpuDependencyReport");
        let parsed: NpuDependencyReport =
            serde_json::from_str(&json).expect("deserialize NpuDependencyReport");
        assert_eq!(parsed, report);
    }

    #[test]
    fn dep_status_labels_are_stable() {
        assert_eq!(NpuDepStatus::Ok.as_str(), "ok");
        assert_eq!(NpuDepStatus::Warn.as_str(), "warn");
        assert_eq!(NpuDepStatus::Missing.as_str(), "missing");
    }
}
