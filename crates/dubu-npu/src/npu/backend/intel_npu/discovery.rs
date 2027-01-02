use std::path::{Path, PathBuf};

/// Probed OpenVINO `"NPU"` device properties reported by `openvino_c`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelOpenVinoDeviceInfo {
    pub full_device_name: String,
    pub driver_version: Option<String>,
    pub total_mem_bytes: Option<u64>,
    /// `true` when the loaded OpenVINO C library exposes Level Zero USM remote-context symbols.
    pub has_remote_context_usm: bool,
}

/// Reusable host FP16 scratch buffers shared across Intel NPU calls to eliminate per-matmul heap churn.
#[allow(dead_code)]
#[derive(Default)]
pub(crate) struct IntelScratchBuffers {
    pub(crate) x_f16: Vec<u16>,
    pub(crate) x_padded: Vec<u16>,
    pub(crate) y_f16: Vec<u16>,
    pub(crate) x_tile_f16: Vec<u16>,
    pub(crate) w_tile_f16: Vec<u16>,
}

#[allow(dead_code)]
impl IntelScratchBuffers {
    pub(crate) fn ensure_x_f16(&mut self, len: usize) -> &mut [u16] {
        if self.x_f16.len() < len {
            self.x_f16.resize(len, 0);
        }
        &mut self.x_f16[..len]
    }

    pub(crate) fn ensure_x_padded(&mut self, len: usize) -> &mut [u16] {
        if self.x_padded.len() < len {
            self.x_padded.resize(len, 0);
        }
        &mut self.x_padded[..len]
    }

    pub(crate) fn ensure_y_f16(&mut self, len: usize) -> &mut [u16] {
        if self.y_f16.len() < len {
            self.y_f16.resize(len, 0);
        }
        &mut self.y_f16[..len]
    }

    pub(crate) fn ensure_x_tile_f16(&mut self, len: usize) -> &mut [u16] {
        if self.x_tile_f16.len() < len {
            self.x_tile_f16.resize(len, 0);
        }
        &mut self.x_tile_f16[..len]
    }

    pub(crate) fn ensure_w_tile_f16(&mut self, len: usize) -> &mut [u16] {
        if self.w_tile_f16.len() < len {
            self.w_tile_f16.resize(len, 0);
        }
        &mut self.w_tile_f16[..len]
    }
}

/// Discover a dynamically loadable OpenVINO C runtime (`openvino_c.dll` on Windows,
/// `libopenvino_c.so` on Linux) from standard environment variables and install locations.
pub fn discover_openvino_c_lib() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        discover_openvino_c_lib_windows()
    }
    #[cfg(target_os = "linux")]
    {
        discover_openvino_c_lib_linux()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "windows")]
pub(super) fn normalize_win_path(path: &Path) -> PathBuf {
    // `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)` rejects forward slashes on Windows.
    PathBuf::from(path.to_string_lossy().replace('/', "\\"))
}

#[cfg(target_os = "windows")]
fn discover_openvino_c_lib_windows() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["DUBU_OPENVINO_C_DLL", "DUBU_OPENVINO_C_LIB"] {
        if let Ok(val) = std::env::var(env_key)
            && !val.is_empty()
        {
            candidates.push(normalize_win_path(Path::new(&val)));
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::IntelNpu) {
        let d = normalize_win_path(&dir);
        candidates.push(d.join("openvino_c.dll"));
        candidates.push(d.join(r"runtime\bin\intel64\Release\openvino_c.dll"));
        candidates.push(d.join(r"Lib\site-packages\openvino\libs\openvino_c.dll"));
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR")
        && !ov_dir.is_empty()
    {
        let root = normalize_win_path(Path::new(&ov_dir));
        for sub in [
            r"runtime\bin\intel64\Release\openvino_c.dll",
            r"runtime\bin\intel64\openvino_c.dll",
            r"bin\intel64\Release\openvino_c.dll",
            r"bin\openvino_c.dll",
            "openvino_c.dll",
        ] {
            candidates.push(root.join(sub));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("openvino_c.dll"));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let p = dir.join("openvino_c.dll");
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    for base in [
        PathBuf::from(r"C:\Program Files (x86)\Intel"),
        PathBuf::from(r"C:\Program Files\Intel"),
    ] {
        if let Ok(entries) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().contains("openvino"))
                })
                .collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                candidates.push(d.join(r"runtime\bin\intel64\Release\openvino_c.dll"));
                candidates.push(d.join(r"bin\openvino_c.dll"));
            }
        }
    }
    for fixed in [
        r"C:\tools\ov\Lib\site-packages\openvino\libs\openvino_c.dll",
        r"C:\tools\ov\runtime\bin\intel64\Release\openvino_c.dll",
        r"C:\tools\openvino\runtime\bin\intel64\Release\openvino_c.dll",
    ] {
        candidates.push(PathBuf::from(fixed));
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        let local_p = PathBuf::from(&local);
        candidates.push(local_p.join(r"dubu\openvino\runtime\bin\intel64\Release\openvino_c.dll"));
        candidates
            .push(local_p.join(r"Programs\OpenVINO\runtime\bin\intel64\Release\openvino_c.dll"));
        let py_base = local_p.join(r"Programs\Python");
        if let Ok(entries) = std::fs::read_dir(&py_base) {
            for e in entries.filter_map(|e| e.ok()) {
                candidates.push(
                    e.path()
                        .join(r"Lib\site-packages\openvino\libs\openvino_c.dll"),
                );
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(target_os = "linux")]
fn discover_openvino_c_lib_linux() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["DUBU_OPENVINO_C_LIB", "DUBU_OPENVINO_C_DLL"] {
        if let Ok(val) = std::env::var(env_key)
            && !val.is_empty()
        {
            candidates.push(PathBuf::from(val));
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::IntelNpu) {
        candidates.push(dir.join("libopenvino_c.so"));
        candidates.push(dir.join("runtime/lib/intel64/libopenvino_c.so"));
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR")
        && !ov_dir.is_empty()
    {
        let root = PathBuf::from(ov_dir);
        for sub in [
            "runtime/lib/intel64/libopenvino_c.so",
            "lib/intel64/libopenvino_c.so",
            "lib/libopenvino_c.so",
            "libopenvino_c.so",
        ] {
            candidates.push(root.join(sub));
        }
    }
    for sys in [
        "/opt/intel/openvino/runtime/lib/intel64/libopenvino_c.so",
        "/usr/lib64/openvino/libopenvino_c.so",
        "/usr/local/lib64/libopenvino_c.so",
        "/usr/lib/libopenvino_c.so",
        "/usr/lib/x86_64-linux-gnu/libopenvino_c.so",
        "/usr/lib64/libopenvino_c.so",
        "/usr/local/lib/libopenvino_c.so",
    ] {
        candidates.push(PathBuf::from(sys));
    }
    if let Ok(entries) = std::fs::read_dir("/opt/intel") {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with("openvino"))
            })
            .collect();
        dirs.sort();
        dirs.reverse();
        for dir in dirs {
            candidates.push(dir.join("runtime/lib/intel64/libopenvino_c.so"));
        }
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        candidates.push(
            PathBuf::from(home)
                .join(".local/share/dubu/npu-runtime/intel/runtime/lib/intel64/libopenvino_c.so"),
        );
    }
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    // Check default dynamic linker search path for system-installed `libopenvino_c.so`.
    for soname in [
        "libopenvino_c.so",
        "libopenvino_c.so.2026",
        "libopenvino_c.so.2025",
    ] {
        if let Ok(cstr) = std::ffi::CString::new(soname) {
            // SAFETY: `cstr` is a valid NUL-terminated library name.
            let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !h.is_null() {
                unsafe {
                    libc::dlclose(h);
                }
                return Some(PathBuf::from(soname));
            }
        }
    }
    None
}

/// Probe whether `lib_path` exposes a live OpenVINO `"NPU"` device. Never panics.
pub fn probe_openvino_npu_device(lib_path: &Path) -> Option<IntelOpenVinoDeviceInfo> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        super::openvino_npu::probe_live_npu_device(lib_path)
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = lib_path;
        None
    }
}

/// Locate the Intel Level Zero loader library (`libze_loader.so` / `ze_loader.dll`)
/// for direct-graph execution readiness checks on Linux (Ubuntu/Fedora) and Windows.
pub fn discover_level_zero_loader() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        for key in ["DUBU_ZE_LOADER_DLL", "ZE_LOADER_PATH"] {
            if let Ok(val) = std::env::var(key)
                && !val.is_empty()
            {
                let p = normalize_win_path(Path::new(&val));
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        if let Ok(sysroot) = std::env::var("SystemRoot") {
            let p = PathBuf::from(sysroot).join(r"System32\ze_loader.dll");
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(path_env) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_env) {
                let p = dir.join("ze_loader.dll");
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        for key in ["DUBU_ZE_LOADER_LIB", "ZE_LOADER_PATH"] {
            if let Ok(val) = std::env::var(key)
                && !val.is_empty()
            {
                let p = PathBuf::from(val);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        for sys in [
            "/usr/lib/x86_64-linux-gnu/libze_loader.so.1",
            "/usr/lib/x86_64-linux-gnu/libze_loader.so",
            "/usr/lib64/libze_loader.so.1",
            "/usr/lib64/libze_loader.so",
            "/usr/local/lib/libze_loader.so.1",
            "/usr/local/lib/libze_loader.so",
            "/usr/local/lib64/libze_loader.so.1",
        ] {
            let p = PathBuf::from(sys);
            if p.is_file() {
                return Some(p);
            }
        }
        for soname in ["libze_loader.so.1", "libze_loader.so"] {
            if let Ok(cstr) = std::ffi::CString::new(soname) {
                // SAFETY: `cstr` is a valid NUL-terminated library name.
                let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
                if !h.is_null() {
                    unsafe {
                        libc::dlclose(h);
                    }
                    return Some(PathBuf::from(soname));
                }
            }
        }
        None
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}
