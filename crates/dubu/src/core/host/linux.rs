use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::net::Ipv4Addr;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

use super::admission::MemorySnapshot;
use crate::core::dtype::{CoreError, Result};

const GIB: u64 = 1024 * 1024 * 1024;

fn err(msg: impl Into<String>) -> CoreError {
    CoreError::CacheError(msg.into())
}

pub fn render_path(name: &str) -> Result<PathBuf> {
    let minor = name
        .strip_prefix("/dev/dri/renderD")
        .ok_or_else(|| err("invalid render device path"))?;
    if minor.is_empty() || !minor.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err("invalid render device path"));
    }
    Ok(PathBuf::from(name))
}

pub fn device_group(path: &Path) -> Result<u32> {
    let metadata =
        fs::metadata(path).map_err(|e| err(format!("access {}: {e}", path.display())))?;
    if !metadata.file_type().is_char_device() {
        return Err(err(format!("{} is not a character device", path.display())));
    }
    Ok(metadata.gid())
}

pub fn kfd_topology(render: &Path) -> Result<Vec<String>> {
    let minor = render
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("renderD"))
        .ok_or_else(|| err("invalid render device path"))?;
    let nodes = Path::new("/sys/class/kfd/kfd/topology/nodes");
    if !nodes.exists() {
        return Ok(Vec::new());
    }
    let mut matches = Vec::new();
    for entry in nodes.read_dir().map_err(|e| err(e.to_string()))? {
        let entry = entry.map_err(|e| err(e.to_string()))?;
        match fs::read_to_string(entry.path().join("properties")) {
            Ok(properties)
                if properties
                    .lines()
                    .any(|line| property(line, "drm_render_minor") == Some(minor)) =>
            {
                matches.push(properties)
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(err(error.to_string())),
        }
    }
    Ok(matches)
}

pub fn property<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let (key, value) = line.split_once(char::is_whitespace)?;
    (key == name).then_some(value.trim())
}

pub fn gpu_sysfs(render: &Path) -> Result<PathBuf> {
    Ok(Path::new("/sys/class/drm")
        .join(
            render
                .file_name()
                .ok_or_else(|| err("missing render device name"))?,
        )
        .join("device"))
}

pub fn parse_meminfo_bytes(info: &str, key: &str) -> Result<u64> {
    let kib = info
        .lines()
        .find_map(|line| property(line, key))
        .and_then(|value| value.split_whitespace().next())
        .ok_or_else(|| err(format!("missing {key} in meminfo")))?
        .parse::<u64>()
        .map_err(|e| err(e.to_string()))?;
    kib.checked_mul(1024)
        .ok_or_else(|| err("host memory exceeds range"))
}

pub fn memory_bytes() -> Result<u64> {
    let info = fs::read_to_string("/proc/meminfo").map_err(|e| err(e.to_string()))?;
    parse_meminfo_bytes(&info, "MemTotal:")
}

pub fn gtt_bytes(render: &Path) -> Result<u64> {
    fs::read_to_string(gpu_sysfs(render)?.join("mem_info_gtt_total"))
        .map_err(|e| err(e.to_string()))?
        .trim()
        .parse()
        .map_err(|e: std::num::ParseIntError| err(e.to_string()))
}

pub fn gtt_used_bytes(render: &Path) -> Result<u64> {
    fs::read_to_string(gpu_sysfs(render)?.join("mem_info_gtt_used"))
        .map_err(|e| err(e.to_string()))?
        .trim()
        .parse()
        .map_err(|e: std::num::ParseIntError| err(e.to_string()))
}

pub fn gpu_junction_temp_c(render: &Path) -> Option<f32> {
    let hwmon_dir = gpu_sysfs(render).ok()?.join("hwmon");
    let entries = fs::read_dir(hwmon_dir).ok()?;
    for entry in entries.flatten() {
        let dir = entry.path();
        if fs::read_to_string(dir.join("name"))
            .ok()
            .is_some_and(|name| name.trim() == "amdgpu")
        {
            for sensor in ["temp2_input", "temp1_input"] {
                if let Ok(raw) = fs::read_to_string(dir.join(sensor))
                    && let Ok(millideg) = raw.trim().parse::<u64>()
                {
                    return Some(millideg as f32 / 1000.0);
                }
            }
        }
    }
    None
}

pub fn sample_memory_snapshot(render: &Path) -> Result<MemorySnapshot> {
    let info = fs::read_to_string("/proc/meminfo").map_err(|e| err(e.to_string()))?;
    Ok(MemorySnapshot {
        total_bytes: parse_meminfo_bytes(&info, "MemTotal:")?,
        available_bytes: parse_meminfo_bytes(&info, "MemAvailable:")?,
        gtt_total_bytes: gtt_bytes(render)?,
        gtt_used_bytes: gtt_used_bytes(render)?,
        junction_temp_c: gpu_junction_temp_c(render),
    })
}

pub fn uid() -> u32 {
    // SAFETY: geteuid takes no arguments and returns effective UID.
    unsafe { libc::geteuid() }
}

pub fn require_device_access(path: &Path) -> Result<()> {
    let name =
        std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|e| err(e.to_string()))?;
    // SAFETY: name is a valid NUL-terminated path.
    let rc = unsafe {
        libc::faccessat(
            libc::AT_FDCWD,
            name.as_ptr(),
            libc::R_OK | libc::W_OK,
            libc::AT_EACCESS,
        )
    };
    if rc != 0 {
        return Err(err(format!(
            "{}: {}",
            path.display(),
            io::Error::last_os_error()
        )));
    }
    Ok(())
}

pub fn validate_device_capacity(render: &Path) -> Result<u64> {
    require_device_access(Path::new("/tmp"))?;
    for path in [Path::new("/dev/kfd"), render] {
        device_group(path)?;
        require_device_access(path)?;
    }
    let mut limit = std::mem::MaybeUninit::<libc::rlimit>::uninit();
    // SAFETY: getrlimit initializes `limit` on success.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, limit.as_mut_ptr()) } != 0 {
        return Err(err(format!(
            "read memlock limit: {}",
            io::Error::last_os_error()
        )));
    }
    // SAFETY: getrlimit succeeded.
    if unsafe { limit.assume_init() }.rlim_cur != libc::RLIM_INFINITY {
        return Err(err("memlock must be unlimited"));
    }
    let topo = kfd_topology(render)?;
    let ok = topo.len() == 1
        && topo[0].lines().any(|line| {
            property(line, "gfx_target_version")
                .and_then(|v| v.parse::<u64>().ok())
                .is_some_and(|v| v > 0)
        })
        && topo[0].lines().any(|line| {
            property(line, "cwsr_size")
                .and_then(|v| v.parse::<u64>().ok())
                .is_some_and(|v| v > 0)
        });
    if !ok {
        return Err(err(
            "render device must report a valid KFD gfx_target_version and a positive CWSR size",
        ));
    }
    let gtt = gtt_bytes(render)?;
    let ram = memory_bytes()?;
    if u128::from(gtt) * 100 < u128::from(ram) * 85 {
        eprintln!(
            "GTT is {} GiB across {} GiB RAM. Check host TTM before large model loads.",
            gtt / GIB,
            ram / GIB
        );
    }
    Ok(gtt / GIB)
}

pub fn private_address(value: &str) -> Result<Ipv4Addr> {
    let address = value
        .parse::<Ipv4Addr>()
        .map_err(|e| err(format!("invalid IPv4 address: {e}")))?;
    if !address.is_private() && !address.is_loopback() {
        return Err(err(
            "bind and peer addresses must be private IPv4 or loopback",
        ));
    }
    Ok(address)
}

pub fn check_and_optionally_write_ttm(render_dev: &str, write_ttm: bool) -> Result<()> {
    let render = render_path(render_dev)?;
    let kfd_gid = device_group(Path::new("/dev/kfd"))?;
    let render_gid = device_group(&render)?;
    let device = gpu_sysfs(&render)?;
    let vendor = fs::read_to_string(device.join("vendor")).map_err(|e| err(e.to_string()))?;
    let driver = fs::read_link(device.join("driver")).map_err(|e| err(e.to_string()))?;
    if vendor.trim() != "0x1002" || driver.file_name() != Some(OsStr::new("amdgpu")) {
        return Err(err("expected the AMD amdgpu driver"));
    }
    let module = Command::new("modinfo")
        .args(["-n", "amdgpu"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();
    if module.contains("/updates/dkms/") || module.contains("/extra/") {
        return Err(err("use the distribution inbox amdgpu driver"));
    }
    // SAFETY: sysconf only reads page size.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .map_err(|e| err(e.to_string()))?;
    if page == 0 {
        return Err(err("invalid system page size"));
    }
    let memory = u128::from(memory_bytes()?);
    let gtt = u128::from(gtt_bytes(&render)?);
    let target = memory * 88 / 100 / u128::from(page);
    println!("GPU device {}\nInbox driver {module}", render.display());
    println!("KFD_GID={kfd_gid}\nRENDER_GID={render_gid}");
    println!("GTT bytes {gtt}, {}% of OS-visible RAM", gtt * 100 / memory);
    println!("TTM pages_limit preview {target} ({page}-byte pages)");
    if write_ttm {
        if uid() != 0 {
            return Err(err("--fix ttm requires root"));
        }
        let config = "/etc/modprobe.d/90-dubu-llm-ttm.conf";
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(config)
            .map_err(|e| err(format!("create {config}: {e}")))?;
        writeln!(file, "options ttm pages_limit={target}").map_err(|e| err(e.to_string()))?;
        file.sync_all().map_err(|e| err(e.to_string()))?;
        println!("Wrote {config}. Regenerate initramfs and reboot separately.");
    }
    Ok(())
}

/// Suggest transparent huge pages (`MADV_HUGEPAGE`) for page-aligned Linux
/// allocations at or above `1 GiB` to cut TLB misses on UMA/GTT backing slabs.
pub fn advise_hugepage_if_large(ptr: *mut u8, len: usize) -> bool {
    if ptr.is_null() || len < GIB as usize || !(ptr as usize).is_multiple_of(4096) {
        return false;
    }
    // SAFETY: `ptr` is non-null, 4 KiB-aligned, and valid for `len` bytes as guaranteed by caller.
    let rc = unsafe { libc::madvise(ptr.cast::<libc::c_void>(), len, libc::MADV_HUGEPAGE) };
    rc == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SclkStatus {
    pub active_mhz: u32,
    pub max_mhz: u32,
}

impl SclkStatus {
    pub fn is_low(&self) -> bool {
        self.max_mhz > 0 && u64::from(self.active_mhz) * 100 < u64::from(self.max_mhz) * 80
    }
}

/// Parse AMD sysfs `pp_dpm_sclk` text into `(active_mhz, max_mhz)`.
pub fn parse_pp_dpm_sclk(text: &str) -> Option<(u32, u32)> {
    let mut active = None;
    let mut max_mhz = 0u32;
    for line in text.lines() {
        let Some((_, rest)) = line.split_once(':') else {
            continue;
        };
        let is_active = rest.contains('*');
        let mhz_str = rest.split_whitespace().next()?.trim_end_matches('*');
        let mhz = mhz_str
            .trim_end_matches("Mhz")
            .trim_end_matches("MHz")
            .parse::<u32>()
            .ok()?;
        max_mhz = max_mhz.max(mhz);
        if is_active {
            active = Some(mhz);
        }
    }
    let active_mhz = active?;
    (max_mhz > 0).then_some((active_mhz, max_mhz))
}

/// Read current vs maximum `sclk` for an AMD render device, returning `None` if unavailable.
pub fn check_amdgpu_sclk(render: &Path) -> Option<SclkStatus> {
    let raw = fs::read_to_string(gpu_sysfs(render).ok()?.join("pp_dpm_sclk")).ok()?;
    let (active_mhz, max_mhz) = parse_pp_dpm_sclk(&raw)?;
    Some(SclkStatus {
        active_mhz,
        max_mhz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pp_dpm_sclk_detects_active_and_max() {
        let low = "0: 800Mhz *\n1: 2200Mhz\n2: 2900Mhz\n";
        assert_eq!(parse_pp_dpm_sclk(low), Some((800, 2900)));
        assert!(
            SclkStatus {
                active_mhz: 800,
                max_mhz: 2900
            }
            .is_low()
        );
        let high = "0: 800Mhz\n1: 2200Mhz\n2: 2900Mhz *\n";
        assert_eq!(parse_pp_dpm_sclk(high), Some((2900, 2900)));
        assert!(
            !SclkStatus {
                active_mhz: 2900,
                max_mhz: 2900
            }
            .is_low()
        );
        assert_eq!(parse_pp_dpm_sclk(""), None);
    }

    #[test]
    fn advise_hugepage_skips_small_or_null() {
        assert!(!advise_hugepage_if_large(
            std::ptr::null_mut(),
            2 * GIB as usize
        ));
        let mut tiny = [0u8; 64];
        assert!(!advise_hugepage_if_large(tiny.as_mut_ptr(), tiny.len()));
    }
}
