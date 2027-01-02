//! Stable C ABI (`DUBU_ACCEL_ABI_V1`) and dynamic loader for out-of-tree
//! accelerator plugins (future NPUs, neural tiles, or custom GEMM engines).

use std::ffi::{CStr, OsStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::npu::backend::GemmExecutor;
use crate::npu::error::{NpuError, Result};
use crate::npu::registry::Provider;
use dubu_core::core::{
    DType, NpuBackendKind, NpuCapability, NpuVendor, NpuZeroCopyKind, f16_bits_to_f32,
    f32_to_f16_bits,
};

/// Current C ABI version for dynamic accelerator plugins.
pub const DUBU_ACCEL_ABI_VERSION: u32 = 1;

/// Exported entry symbol convention required of every `DUBU_ACCEL_ABI_V1` plugin.
pub const DUBU_ACCEL_V1_SYMBOL: &CStr = c"dubu_accel_v1_get_ops";

/// Environment variable listing explicit plugin shared-library paths
/// (`:`-separated on Unix, `;`-separated on Windows).
pub const DUBU_ACCEL_PLUGINS_ENV: &str = "DUBU_ACCEL_PLUGINS";

/// Static descriptor filled by a plugin's `probe` entrypoint.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DubuAccelV1Info {
    pub abi_version: u32,
    pub struct_size: u32,
    pub name: [c_char; 64],
    pub vendor_tag: [c_char; 32],
    pub arch_id: [c_char; 32],
    pub estimated_tops: f32,
    pub supports_f16: u8,
    pub supports_q4: u8,
    pub supports_q8: u8,
    pub supports_dmabuf: u8,
}

impl Default for DubuAccelV1Info {
    fn default() -> Self {
        Self {
            abi_version: DUBU_ACCEL_ABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            name: [0; 64],
            vendor_tag: [0; 32],
            arch_id: [0; 32],
            estimated_tops: 0.0,
            supports_f16: 0,
            supports_q4: 0,
            supports_q8: 0,
            supports_dmabuf: 0,
        }
    }
}

/// Function pointer table returned by `dubu_accel_v1_get_ops`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DubuAccelV1Ops {
    pub abi_version: u32,
    pub struct_size: u32,
    pub probe: unsafe extern "C" fn(out_info: *mut DubuAccelV1Info) -> i32,
    pub create: unsafe extern "C" fn() -> *mut c_void,
    pub destroy: unsafe extern "C" fn(handle: *mut c_void),
    pub gemm_f16: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x_f16: *const u16,
            w_kn_f16: *const u16,
            out_f16: *mut u16,
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> i32,
    >,
    pub gemm_q4: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x_f32: *const f32,
            w_q4_packed: *const u8,
            w_scales_f16: *const u16,
            out_f32: *mut f32,
            batch: usize,
            cols: usize,
            rows: usize,
            block_size: usize,
        ) -> i32,
    >,
    pub gemm_q8: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x_f32: *const f32,
            w_q8: *const i8,
            w_scales_f16: *const u16,
            out_f32: *mut f32,
            batch: usize,
            cols: usize,
            rows: usize,
            block_size: usize,
        ) -> i32,
    >,
    pub gemm_dmabuf: Option<
        unsafe extern "C" fn(
            handle: *mut c_void,
            x_fd: i32,
            w_fd: i32,
            out_fd: i32,
            batch: usize,
            cols: usize,
            rows: usize,
            dtype_tag: u32,
        ) -> i32,
    >,
}

/// Optional extended capability ABI version (`DUBU_ACCEL_V1_EXT_SYMBOL`).
pub const DUBU_ACCEL_EXT_ABI_VERSION: u32 = 2;

/// Optional exported symbol allowing plugins to advertise extended scheduling metadata
/// (`native_dtypes`, `max_direct_gemm_dim`, `vtcm_bytes`, `dma-buf`/`USM`, `P1_audio`).
pub const DUBU_ACCEL_V1_EXT_SYMBOL: &CStr = c"dubu_accel_v1_get_ext_info";

/// Optional extended capability descriptor queried without breaking `DUBU_ACCEL_ABI_V1` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DubuAccelExtInfo {
    pub abi_version: u32,
    pub struct_size: u32,
    /// Bitmask of `AccelNativeDType::BIT_*` flags.
    pub native_dtype_mask: u32,
    /// Maximum single-dispatch static GEMM dimension (`0` = unbounded).
    pub max_direct_gemm_dim: u32,
    /// On-die VTCM/scratchpad capacity in bytes (`0` = unknown / UMA).
    pub vtcm_bytes: u64,
    pub supports_zero_copy_dmabuf: u8,
    pub supports_usm: u8,
    pub persistent_audio_session: u8,
    pub _reserved: u8,
    pub recommended_align_m: u32,
    pub max_chunk_m: u32,
}

impl Default for DubuAccelExtInfo {
    fn default() -> Self {
        Self {
            abi_version: DUBU_ACCEL_EXT_ABI_VERSION,
            struct_size: std::mem::size_of::<Self>() as u32,
            native_dtype_mask: 0,
            max_direct_gemm_dim: 0,
            vtcm_bytes: 0,
            supports_zero_copy_dmabuf: 0,
            supports_usm: 0,
            persistent_audio_session: 0,
            _reserved: 0,
            recommended_align_m: 16,
            max_chunk_m: 0,
        }
    }
}

/// Optional entrypoint function signature exported as `dubu_accel_v1_get_ext_info`.
pub type DubuAccelV1GetExtInfoFn = unsafe extern "C" fn(out_ext: *mut DubuAccelExtInfo) -> i32;

/// Validate `DubuAccelExtInfo` header version and minimum struct size.
pub fn validate_ext_info(ext: &DubuAccelExtInfo) -> Result<()> {
    if ext.abi_version != DUBU_ACCEL_EXT_ABI_VERSION {
        return Err(NpuError::RuntimeLoad(format!(
            "plugin ext info ABI version mismatch: expected {DUBU_ACCEL_EXT_ABI_VERSION}, got {}",
            ext.abi_version
        )));
    }
    let min_size = std::mem::size_of::<DubuAccelExtInfo>();
    if (ext.struct_size as usize) < min_size {
        return Err(NpuError::RuntimeLoad(format!(
            "plugin DubuAccelExtInfo struct_size too small: expected >= {min_size}, got {}",
            ext.struct_size
        )));
    }
    Ok(())
}

/// Entrypoint function signature exported as `dubu_accel_v1_get_ops`.
pub type DubuAccelV1GetOpsFn = unsafe extern "C" fn() -> *const DubuAccelV1Ops;

/// Validate `DubuAccelV1Ops` header version and minimum struct size.
pub fn validate_v1_ops(ops: &DubuAccelV1Ops) -> Result<()> {
    if ops.abi_version != DUBU_ACCEL_ABI_VERSION {
        return Err(NpuError::RuntimeLoad(format!(
            "plugin ABI version mismatch: expected {DUBU_ACCEL_ABI_VERSION}, got {}",
            ops.abi_version
        )));
    }
    let min_size = std::mem::size_of::<DubuAccelV1Ops>();
    if (ops.struct_size as usize) < min_size {
        return Err(NpuError::RuntimeLoad(format!(
            "plugin DubuAccelV1Ops struct_size too small: expected >= {min_size}, got {}",
            ops.struct_size
        )));
    }
    Ok(())
}

/// Validate `DubuAccelV1Info` header version and minimum struct size.
pub fn validate_v1_info(info: &DubuAccelV1Info) -> Result<()> {
    if info.abi_version != DUBU_ACCEL_ABI_VERSION {
        return Err(NpuError::RuntimeLoad(format!(
            "plugin info ABI version mismatch: expected {DUBU_ACCEL_ABI_VERSION}, got {}",
            info.abi_version
        )));
    }
    let min_size = std::mem::size_of::<DubuAccelV1Info>();
    if (info.struct_size as usize) < min_size {
        return Err(NpuError::RuntimeLoad(format!(
            "plugin DubuAccelV1Info struct_size too small: expected >= {min_size}, got {}",
            info.struct_size
        )));
    }
    Ok(())
}

fn cbuf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_owned()
}

fn map_vendor_tag(tag: &str) -> NpuVendor {
    match tag.to_ascii_lowercase().as_str() {
        "qualcomm" | "hexagon" | "qnn" => NpuVendor::QualcommHexagon,
        "amd" | "xdna" | "xdna2" => NpuVendor::AmdXdna,
        "intel" | "ivpu" | "openvino" => NpuVendor::IntelNpu,
        "apple" | "ane" | "coreml" => NpuVendor::AppleAne,
        _ => NpuVendor::None,
    }
}

fn is_plugin_library(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    #[cfg(target_os = "windows")]
    {
        ext.eq_ignore_ascii_case("dll")
    }
    #[cfg(target_os = "macos")]
    {
        ext.eq_ignore_ascii_case("dylib") || ext.eq_ignore_ascii_case("so")
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        ext.eq_ignore_ascii_case("so")
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = ext;
        false
    }
}

/// Default per-user plugin directory (`~/.local/share/dubu/plugins` on Unix,
/// `%LOCALAPPDATA%\dubu\plugins` on Windows).
pub fn default_plugin_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(|root| PathBuf::from(root).join("dubu").join("plugins"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            return Some(PathBuf::from(xdg).join("dubu").join("plugins"));
        }
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("dubu")
                .join("plugins")
        })
    }
}

fn discover_plugin_paths_from(env_val: Option<&OsStr>, default_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let sep = if cfg!(windows) { ';' } else { ':' };

    if let Some(raw) = env_val.and_then(|s| s.to_str()) {
        for entry in raw.split(sep) {
            let trimmed = entry.trim();
            if trimmed.is_empty() {
                continue;
            }
            let p = PathBuf::from(trimmed);
            if p.is_file() && !out.contains(&p) {
                out.push(p);
            }
        }
    }

    if let Some(dir) = default_dir
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        let mut dir_paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.is_file() && is_plugin_library(p))
            .collect();
        dir_paths.sort();
        for p in dir_paths {
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }

    out
}

/// Discover dynamic accelerator plugin paths from `DUBU_ACCEL_PLUGINS` and
/// the default per-user plugin directory. Non-fatal if missing or empty.
pub fn discover_plugin_paths() -> Vec<PathBuf> {
    let env_val = std::env::var_os(DUBU_ACCEL_PLUGINS_ENV);
    let default_dir = default_plugin_dir();
    discover_plugin_paths_from(env_val.as_deref(), default_dir.as_deref())
}

#[cfg(unix)]
struct DynLib {
    handle: *mut c_void,
}

#[cfg(unix)]
impl DynLib {
    fn open(path: &Path) -> Result<Self> {
        use std::ffi::CString;
        let cstr = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| NpuError::RuntimeLoad("invalid plugin path".into()))?;
        // SAFETY: `cstr` is a valid NUL-terminated path string.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let msg = unsafe {
                let err = libc::dlerror();
                if err.is_null() {
                    "dlopen failed".to_owned()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                }
            };
            return Err(NpuError::RuntimeLoad(format!(
                "failed to load plugin {}: {msg}",
                path.display()
            )));
        }
        Ok(Self { handle })
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: `self.handle` is a valid dlopen handle and `name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(self.handle, name.as_ptr()) };
        (!sym.is_null()).then_some(sym)
    }
}

#[cfg(unix)]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned non-null by `dlopen`.
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

#[cfg(windows)]
struct DynLib {
    dll: crate::npu::win_dll::WinDll,
}

#[cfg(windows)]
impl DynLib {
    fn open(path: &Path) -> Result<Self> {
        let dll = crate::npu::win_dll::WinDll::open(path, true).map_err(|code| {
            NpuError::RuntimeLoad(format!(
                "failed to load plugin {} (Win32 error {code})",
                path.display()
            ))
        })?;
        Ok(Self { dll })
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        self.dll.symbol(name)
    }
}

#[cfg(not(any(unix, windows)))]
struct DynLib;

#[cfg(not(any(unix, windows)))]
impl DynLib {
    fn open(path: &Path) -> Result<Self> {
        Err(NpuError::RuntimeLoad(format!(
            "dynamic accelerator plugins unsupported on this platform ({})",
            path.display()
        )))
    }

    fn symbol(&self, _name: &CStr) -> Option<*mut c_void> {
        None
    }
}

// SAFETY: `DynLib` owns an immutable OS module handle closed only when the last `Arc` drops.
unsafe impl Send for DynLib {}
// SAFETY: symbol resolution is read-only and happens during construction before sharing.
unsafe impl Sync for DynLib {}

struct LoadedPlugin {
    _lib: DynLib,
    path: PathBuf,
    ops: DubuAccelV1Ops,
    info: DubuAccelV1Info,
    ext: Option<DubuAccelExtInfo>,
    name: String,
    vendor_tag: String,
    arch_id: String,
}

impl LoadedPlugin {
    fn load(path: &Path) -> Result<Self> {
        let lib = DynLib::open(path)?;
        let raw_sym = lib.symbol(DUBU_ACCEL_V1_SYMBOL).ok_or_else(|| {
            NpuError::RuntimeLoad(format!(
                "plugin {} missing required symbol {}",
                path.display(),
                DUBU_ACCEL_V1_SYMBOL.to_string_lossy()
            ))
        })?;
        // SAFETY: Symbol matches the `DUBU_ACCEL_ABI_V1` entrypoint signature by contract.
        let get_ops: DubuAccelV1GetOpsFn = unsafe { std::mem::transmute(raw_sym) };
        let ops_ptr = unsafe { get_ops() };
        if ops_ptr.is_null() {
            return Err(NpuError::RuntimeLoad(format!(
                "plugin {} returned null DubuAccelV1Ops",
                path.display()
            )));
        }
        // SAFETY: `ops_ptr` is non-null and validated immediately for ABI version and size.
        let ops = unsafe { *ops_ptr };
        validate_v1_ops(&ops)?;

        let mut info = DubuAccelV1Info::default();
        let rc = unsafe { (ops.probe)(&mut info) };
        if rc != 0 {
            return Err(NpuError::RuntimeLoad(format!(
                "plugin {} probe returned status {rc}",
                path.display()
            )));
        }
        validate_v1_info(&info)?;

        let ext = lib.symbol(DUBU_ACCEL_V1_EXT_SYMBOL).and_then(|sym| {
            // SAFETY: Optional symbol matches `DubuAccelV1GetExtInfoFn` by contract.
            let get_ext: DubuAccelV1GetExtInfoFn = unsafe { std::mem::transmute(sym) };
            let mut ext_info = DubuAccelExtInfo::default();
            let ext_rc = unsafe { get_ext(&mut ext_info) };
            if ext_rc == 0 && validate_ext_info(&ext_info).is_ok() {
                Some(ext_info)
            } else {
                None
            }
        });

        let name = cbuf_to_string(&info.name);
        let vendor_tag = cbuf_to_string(&info.vendor_tag);
        let arch_id = cbuf_to_string(&info.arch_id);
        Ok(Self {
            _lib: lib,
            path: path.to_path_buf(),
            ops,
            info,
            ext,
            name: if name.is_empty() {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("plugin")
                    .to_owned()
            } else {
                name
            },
            vendor_tag,
            arch_id,
        })
    }
}

/// `Provider` implementation wrapping a dynamically loaded `DUBU_ACCEL_ABI_V1` plugin.
pub struct DynamicPluginProvider {
    plugin: Arc<LoadedPlugin>,
    descriptor: crate::npu::accel::AcceleratorDescriptor,
}

impl DynamicPluginProvider {
    pub fn load(path: &Path) -> Result<Self> {
        let plugin = Arc::new(LoadedPlugin::load(path)?);
        let descriptor = build_plugin_descriptor(&plugin);
        Ok(Self { plugin, descriptor })
    }

    pub fn plugin_path(&self) -> &Path {
        &self.plugin.path
    }

    /// Return the capability-driven [`crate::npu::AcceleratorDescriptor`] derived from V1 + optional ext info.
    pub fn accelerator_descriptor(&self) -> &crate::npu::accel::AcceleratorDescriptor {
        &self.descriptor
    }
}

impl crate::npu::accel::AcceleratorBackend for DynamicPluginProvider {
    fn descriptor(&self) -> &crate::npu::accel::AcceleratorDescriptor {
        &self.descriptor
    }

    fn gemm_executor(&self) -> Option<Arc<dyn GemmExecutor>> {
        let cap = self.probe()?;
        self.create_gemm_executor(&cap)
    }
}

fn build_plugin_descriptor(plugin: &LoadedPlugin) -> crate::npu::accel::AcceleratorDescriptor {
    use crate::npu::accel::{AccelNativeDType, AcceleratorDescriptor};
    let mut dtypes = Vec::new();
    if let Some(ext) = plugin.ext {
        dtypes = AccelNativeDType::from_mask(ext.native_dtype_mask);
    }
    if dtypes.is_empty() {
        if plugin.info.supports_f16 != 0 {
            dtypes.push(AccelNativeDType::F16);
        }
        if plugin.info.supports_q4 != 0 {
            dtypes.push(AccelNativeDType::Q4_0);
        }
        if plugin.info.supports_q8 != 0 {
            dtypes.push(AccelNativeDType::Q8_0);
        }
    }
    let tops = if plugin.info.estimated_tops.is_finite() && plugin.info.estimated_tops > 0.0 {
        f64::from(plugin.info.estimated_tops)
    } else {
        0.0
    };
    let (
        max_direct_gemm_dim,
        vtcm_bytes,
        supports_dmabuf,
        supports_usm,
        persistent_audio,
        align_m,
        max_chunk_m,
    ) = if let Some(ext) = plugin.ext {
        (
            ext.max_direct_gemm_dim as usize,
            ext.vtcm_bytes as usize,
            ext.supports_zero_copy_dmabuf != 0 || plugin.info.supports_dmabuf != 0,
            ext.supports_usm != 0,
            ext.persistent_audio_session != 0,
            (ext.recommended_align_m as usize).max(1),
            ext.max_chunk_m as usize,
        )
    } else {
        (0, 0, plugin.info.supports_dmabuf != 0, false, false, 16, 0)
    };
    AcceleratorDescriptor {
        backend_id: plugin.name.clone(),
        vendor_tag: plugin.vendor_tag.clone(),
        arch_id: plugin.arch_id.clone(),
        estimated_tops: tops,
        native_dtypes: dtypes,
        max_direct_gemm_dim,
        supports_zero_copy_dmabuf: supports_dmabuf,
        supports_usm,
        vtcm_bytes,
        persistent_audio_session: persistent_audio,
        recommended_align_m: align_m,
        large_batch_align_m: align_m,
        max_chunk_m,
        ..AcceleratorDescriptor::default()
    }
}

impl Provider for DynamicPluginProvider {
    fn vendor(&self) -> NpuVendor {
        map_vendor_tag(&self.plugin.vendor_tag)
    }

    fn name(&self) -> &'static str {
        "dynamic-plugin"
    }

    fn probe(&self) -> Option<NpuCapability> {
        let mut supported_dtypes = Vec::new();
        if self.plugin.info.supports_f16 != 0 && self.plugin.ops.gemm_f16.is_some() {
            supported_dtypes.push(DType::F16);
        }
        if self.plugin.info.supports_q4 != 0 && self.plugin.ops.gemm_q4.is_some() {
            supported_dtypes.push(DType::Q4_0);
        }
        if self.plugin.info.supports_q8 != 0 && self.plugin.ops.gemm_q8.is_some() {
            supported_dtypes.push(DType::Q8_0);
        }
        let supports_raw_gemm = !supported_dtypes.is_empty();
        let zero_copy =
            if self.plugin.info.supports_dmabuf != 0 && self.plugin.ops.gemm_dmabuf.is_some() {
                NpuZeroCopyKind::DmaBufSva
            } else {
                NpuZeroCopyKind::None
            };
        let tops = if self.plugin.info.estimated_tops.is_finite()
            && self.plugin.info.estimated_tops > 0.0
        {
            f64::from(self.plugin.info.estimated_tops)
        } else {
            0.0
        };
        Some(NpuCapability {
            available: true,
            vendor: self.vendor(),
            backend: NpuBackendKind::None,
            device_name: self.plugin.name.clone(),
            arch_id: self.plugin.arch_id.clone(),
            estimated_tops: tops,
            supported_dtypes,
            supports_raw_gemm,
            supports_stateful_kv: false,
            zero_copy,
            runtime_path: Some(self.plugin.path.clone()),
            unavailable_reason: None,
            fingerprint: format!("plugin:{}:{}", self.plugin.vendor_tag, self.plugin.arch_id),
        })
    }

    fn create_gemm_executor(&self, _cap: &NpuCapability) -> Option<Arc<dyn GemmExecutor>> {
        // SAFETY: `create` returns an opaque handle owned by `DynamicPluginExecutor`.
        let handle = unsafe { (self.plugin.ops.create)() };
        if handle.is_null() {
            tracing::warn!(
                plugin = %self.plugin.path.display(),
                "dynamic accelerator plugin create() returned null"
            );
            return None;
        }
        Some(Arc::new(DynamicPluginExecutor {
            plugin: Arc::clone(&self.plugin),
            handle: Mutex::new(handle),
        }))
    }
}

/// `GemmExecutor` backed by a `DUBU_ACCEL_ABI_V1` dynamic plugin instance.
pub struct DynamicPluginExecutor {
    plugin: Arc<LoadedPlugin>,
    handle: Mutex<*mut c_void>,
}

// SAFETY: `handle` is exclusively accessed under `self.handle` mutex and destroyed while
// `self.plugin` keeps the backing shared library loaded.
unsafe impl Send for DynamicPluginExecutor {}
// SAFETY: all calls into the plugin instance are serialized by `self.handle`.
unsafe impl Sync for DynamicPluginExecutor {}

impl Drop for DynamicPluginExecutor {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.handle.lock()
            && !guard.is_null()
        {
            let h = *guard;
            *guard = std::ptr::null_mut();
            // SAFETY: `h` was returned non-null by `create` and is destroyed exactly once.
            unsafe {
                (self.plugin.ops.destroy)(h);
            }
        }
    }
}

impl GemmExecutor for DynamicPluginExecutor {
    fn name(&self) -> &'static str {
        "dynamic-plugin"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        match dtype {
            DType::F16 => self.plugin.info.supports_f16 != 0 && self.plugin.ops.gemm_f16.is_some(),
            DType::Q4_0 => self.plugin.info.supports_q4 != 0 && self.plugin.ops.gemm_q4.is_some(),
            DType::Q8_0 => self.plugin.info.supports_q8 != 0 && self.plugin.ops.gemm_q8.is_some(),
            _ => false,
        }
    }

    fn supports_f16_gemm(&self) -> bool {
        self.supports_dtype(DType::F16)
    }

    fn supports_quantized_gemm(&self, dtype: DType) -> bool {
        matches!(dtype, DType::Q4_0 | DType::Q8_0) && self.supports_dtype(dtype)
    }

    fn gemm_f16(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<u16>> {
        let Some(f) = self.plugin.ops.gemm_f16 else {
            return Err(NpuError::UnsupportedDType(
                "plugin does not implement gemm_f16".into(),
            ));
        };
        let x_len = batch
            .checked_mul(cols)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_f16 x overflow".into()))?;
        let w_len = cols
            .checked_mul(rows)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_f16 w overflow".into()))?;
        let out_len = batch
            .checked_mul(rows)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_f16 out overflow".into()))?;
        if x_f16.len() < x_len || w_kn_f16.len() < w_len {
            return Err(NpuError::ShapeMismatch(format!(
                "plugin gemm_f16 buffer too small for [{batch}x{cols}x{rows}]"
            )));
        }
        let mut out = vec![0u16; out_len];
        let guard = self
            .handle
            .lock()
            .map_err(|_| NpuError::RuntimeLoad("plugin handle mutex poisoned".into()))?;
        // SAFETY: buffers are checked to hold at least `batch*cols`, `cols*rows`, and `batch*rows`
        // elements; handle is valid and exclusively locked.
        let rc = unsafe {
            f(
                *guard,
                x_f16.as_ptr(),
                w_kn_f16.as_ptr(),
                out.as_mut_ptr(),
                batch,
                cols,
                rows,
            )
        };
        if rc != 0 {
            return Err(NpuError::ExecutionFailed(format!(
                "plugin {} gemm_f16 failed with status {rc}",
                self.plugin.name
            )));
        }
        Ok(out)
    }

    fn gemm_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let x_len = batch
            .checked_mul(cols)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_f32 x overflow".into()))?;
        if x_f32.len() < x_len {
            return Err(NpuError::ShapeMismatch(format!(
                "plugin gemm_f32 buffer too small for [{batch}x{cols}]"
            )));
        }
        let x_f16: Vec<u16> = x_f32[..x_len].iter().map(|&v| f32_to_f16_bits(v)).collect();
        let out_f16 = self.gemm_f16(&x_f16, w_kn_f16, batch, cols, rows)?;
        Ok(out_f16.into_iter().map(f16_bits_to_f32).collect())
    }

    fn gemm_f32_with_q4_weights(
        &self,
        x_f32: &[f32],
        w_q4_packed: &[u8],
        w_scales_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
        block_size: usize,
    ) -> Result<Vec<f32>> {
        let Some(f) = self.plugin.ops.gemm_q4 else {
            return Err(NpuError::UnsupportedDType(
                "plugin does not implement gemm_q4".into(),
            ));
        };
        if block_size == 0 {
            return Err(NpuError::ShapeMismatch(
                "block_size must be non-zero for plugin gemm_q4".into(),
            ));
        }
        let x_len = batch
            .checked_mul(cols)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q4 x overflow".into()))?;
        let w_elems = cols
            .checked_mul(rows)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q4 w overflow".into()))?;
        let out_len = batch
            .checked_mul(rows)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q4 out overflow".into()))?;
        let sc_len = rows
            .checked_mul(cols.div_ceil(block_size))
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q4 scale overflow".into()))?;
        if x_f32.len() < x_len
            || w_q4_packed.len() < w_elems.div_ceil(2)
            || w_scales_f16.len() < sc_len
        {
            return Err(NpuError::ShapeMismatch(format!(
                "plugin gemm_q4 buffer too small for [{batch}x{cols}x{rows}] bs={block_size}"
            )));
        }
        let mut out = vec![0.0f32; out_len];
        let guard = self
            .handle
            .lock()
            .map_err(|_| NpuError::RuntimeLoad("plugin handle mutex poisoned".into()))?;
        // SAFETY: pointers are valid slices sized for the declared GEMM dimensions.
        let rc = unsafe {
            f(
                *guard,
                x_f32.as_ptr(),
                w_q4_packed.as_ptr(),
                w_scales_f16.as_ptr(),
                out.as_mut_ptr(),
                batch,
                cols,
                rows,
                block_size,
            )
        };
        if rc != 0 {
            return Err(NpuError::ExecutionFailed(format!(
                "plugin {} gemm_q4 failed with status {rc}",
                self.plugin.name
            )));
        }
        Ok(out)
    }

    fn gemm_f32_with_q8_weights(
        &self,
        x_f32: &[f32],
        w_q8: &[i8],
        w_scales_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
        block_size: usize,
    ) -> Result<Vec<f32>> {
        let Some(f) = self.plugin.ops.gemm_q8 else {
            return Err(NpuError::UnsupportedDType(
                "plugin does not implement gemm_q8".into(),
            ));
        };
        if block_size == 0 {
            return Err(NpuError::ShapeMismatch(
                "block_size must be non-zero for plugin gemm_q8".into(),
            ));
        }
        let x_len = batch
            .checked_mul(cols)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q8 x overflow".into()))?;
        let w_elems = cols
            .checked_mul(rows)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q8 w overflow".into()))?;
        let out_len = batch
            .checked_mul(rows)
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q8 out overflow".into()))?;
        let sc_len = rows
            .checked_mul(cols.div_ceil(block_size))
            .ok_or_else(|| NpuError::ShapeMismatch("plugin gemm_q8 scale overflow".into()))?;
        if x_f32.len() < x_len || w_q8.len() < w_elems || w_scales_f16.len() < sc_len {
            return Err(NpuError::ShapeMismatch(format!(
                "plugin gemm_q8 buffer too small for [{batch}x{cols}x{rows}] bs={block_size}"
            )));
        }
        let mut out = vec![0.0f32; out_len];
        let guard = self
            .handle
            .lock()
            .map_err(|_| NpuError::RuntimeLoad("plugin handle mutex poisoned".into()))?;
        // SAFETY: pointers are valid slices sized for the declared GEMM dimensions.
        let rc = unsafe {
            f(
                *guard,
                x_f32.as_ptr(),
                w_q8.as_ptr(),
                w_scales_f16.as_ptr(),
                out.as_mut_ptr(),
                batch,
                cols,
                rows,
                block_size,
            )
        };
        if rc != 0 {
            return Err(NpuError::ExecutionFailed(format!(
                "plugin {} gemm_q8 failed with status {rc}",
                self.plugin.name
            )));
        }
        Ok(out)
    }

    fn gemm_q8_0_soa(
        &self,
        _qs_u32: &[u32],
        _scales_u32: &[u32],
        _x_f32: &[f32],
        _batch: usize,
        _rows: usize,
        _cols: usize,
        _qs_row_stride_u32: usize,
        _scales_per_row_u32: usize,
    ) -> Result<Vec<f32>> {
        Err(NpuError::UnsupportedDType(
            "SoA Q8_0 GEMM not directly exposed by DUBU_ACCEL_ABI_V1".into(),
        ))
    }

    fn gemm_q4_0_soa(
        &self,
        _qs_u32: &[u32],
        _scales_u32: &[u32],
        _x_f32: &[f32],
        _batch: usize,
        _rows: usize,
        _cols: usize,
        _scales_per_row_u32: usize,
    ) -> Result<Vec<f32>> {
        Err(NpuError::UnsupportedDType(
            "SoA Q4_0 GEMM not directly exposed by DUBU_ACCEL_ABI_V1".into(),
        ))
    }
}

/// Load all valid `DUBU_ACCEL_ABI_V1` plugins found via `discover_plugin_paths()`.
/// Invalid or ABI-mismatched plugins are logged and skipped without failing startup.
pub fn load_discovered_plugins() -> Vec<Arc<DynamicPluginProvider>> {
    let mut loaded = Vec::new();
    for path in discover_plugin_paths() {
        match DynamicPluginProvider::load(&path) {
            Ok(provider) => {
                tracing::info!(
                    plugin = %path.display(),
                    name = %provider.plugin.name,
                    vendor_tag = %provider.plugin.vendor_tag,
                    arch_id = %provider.plugin.arch_id,
                    "loaded DUBU_ACCEL_ABI_V1 accelerator plugin"
                );
                loaded.push(Arc::new(provider));
            }
            Err(e) => {
                tracing::warn!(
                    plugin = %path.display(),
                    error = %e,
                    "skipping invalid accelerator plugin"
                );
            }
        }
    }
    loaded
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn stub_probe(out: *mut DubuAccelV1Info) -> i32 {
        if out.is_null() {
            return -1;
        }
        unsafe {
            *out = DubuAccelV1Info::default();
        }
        0
    }

    unsafe extern "C" fn stub_create() -> *mut c_void {
        std::ptr::null_mut()
    }

    unsafe extern "C" fn stub_destroy(_handle: *mut c_void) {}

    fn valid_ops() -> DubuAccelV1Ops {
        DubuAccelV1Ops {
            abi_version: DUBU_ACCEL_ABI_VERSION,
            struct_size: std::mem::size_of::<DubuAccelV1Ops>() as u32,
            probe: stub_probe,
            create: stub_create,
            destroy: stub_destroy,
            gemm_f16: None,
            gemm_q4: None,
            gemm_q8: None,
            gemm_dmabuf: None,
        }
    }

    #[test]
    fn abi_v1_struct_layout_and_validation() {
        // Stable header prefix offsets: abi_version @ 0, struct_size @ 4.
        assert_eq!(std::mem::offset_of!(DubuAccelV1Info, abi_version), 0);
        assert_eq!(std::mem::offset_of!(DubuAccelV1Info, struct_size), 4);
        assert_eq!(std::mem::offset_of!(DubuAccelV1Ops, abi_version), 0);
        assert_eq!(std::mem::offset_of!(DubuAccelV1Ops, struct_size), 4);
        assert_eq!(
            std::mem::size_of::<DubuAccelV1Info>(),
            4 + 4 + 64 + 32 + 32 + 4 + 4
        );

        let ops = valid_ops();
        assert!(validate_v1_ops(&ops).is_ok());

        let mut bad_ver = ops;
        bad_ver.abi_version = 99;
        assert!(validate_v1_ops(&bad_ver).is_err());

        let mut bad_size = ops;
        bad_size.struct_size = 8;
        assert!(validate_v1_ops(&bad_size).is_err());

        let info = DubuAccelV1Info::default();
        assert!(validate_v1_info(&info).is_ok());

        let mut bad_info = info;
        bad_info.abi_version = 0;
        assert!(validate_v1_info(&bad_info).is_err());
    }

    #[test]
    fn discovery_handles_missing_and_empty_dirs() {
        let missing = Path::new("/nonexistent/dubu/plugins/dir/for/test");
        assert!(discover_plugin_paths_from(None, Some(missing)).is_empty());
        assert!(discover_plugin_paths_from(Some(OsStr::new("")), Some(missing)).is_empty());

        let tmp = tempfile::tempdir().expect("tempdir");
        assert!(discover_plugin_paths_from(None, Some(tmp.path())).is_empty());
    }
}
