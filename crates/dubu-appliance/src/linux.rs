use std::env;
use std::fs;
use std::io;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

use crate::catalog::GIB;

pub fn setting(name: &str, fallback: &str) -> String {
    env::var(name).unwrap_or_else(|_| fallback.to_owned())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Local,
    Tcp,
    Usb4,
}

impl Transport {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "local" | "" => Ok(Self::Local),
            "tcp" => Ok(Self::Tcp),
            "usb4" => Ok(Self::Usb4),
            _ => anyhow::bail!("DUBU_RPC_TRANSPORT must be local, tcp, or usb4"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Tcp => "tcp",
            Self::Usb4 => "usb4",
        }
    }
}

pub fn render_path(name: &str) -> Result<PathBuf> {
    let minor = name
        .strip_prefix("/dev/dri/renderD")
        .context("invalid render device path")?;
    ensure!(
        !minor.is_empty() && minor.bytes().all(|b| b.is_ascii_digit()),
        "invalid render device path"
    );
    Ok(PathBuf::from(name))
}

pub fn device_group(path: &Path) -> Result<u32> {
    let metadata = fs::metadata(path).with_context(|| format!("access {}", path.display()))?;
    ensure!(
        metadata.file_type().is_char_device(),
        "{} is not a character device",
        path.display()
    );
    Ok(metadata.gid())
}

pub fn topology(render: &Path) -> Result<Vec<String>> {
    let minor = render
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("renderD"))
        .context("invalid render device path")?;
    let nodes = Path::new("/sys/class/kfd/kfd/topology/nodes");
    if !nodes.exists() {
        return Ok(Vec::new());
    }
    let mut matches = Vec::new();
    for entry in nodes.read_dir()? {
        match fs::read_to_string(entry?.path().join("properties")) {
            Ok(properties)
                if properties
                    .lines()
                    .any(|line| property(line, "drm_render_minor") == Some(minor)) =>
            {
                matches.push(properties)
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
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
        .join(render.file_name().context("missing render device name")?)
        .join("device"))
}

pub fn parse_meminfo_bytes(info: &str, key: &str) -> Result<u64> {
    let kib = info
        .lines()
        .find_map(|line| property(line, key))
        .and_then(|value| value.split_whitespace().next())
        .with_context(|| format!("missing {key} in meminfo"))?
        .parse::<u64>()?;
    kib.checked_mul(1024).context("host memory exceeds range")
}

pub fn memory_bytes() -> Result<u64> {
    let info = fs::read_to_string("/proc/meminfo")?;
    parse_meminfo_bytes(&info, "MemTotal:")
}

pub fn available_memory_bytes() -> Result<u64> {
    let info = fs::read_to_string("/proc/meminfo")?;
    parse_meminfo_bytes(&info, "MemAvailable:")
}

pub fn gtt_bytes(render: &Path) -> Result<u64> {
    Ok(
        fs::read_to_string(gpu_sysfs(render)?.join("mem_info_gtt_total"))?
            .trim()
            .parse()?,
    )
}

pub fn gtt_used_bytes(render: &Path) -> Result<u64> {
    Ok(
        fs::read_to_string(gpu_sysfs(render)?.join("mem_info_gtt_used"))?
            .trim()
            .parse()?,
    )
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

pub fn sample_memory_snapshot(render: &Path) -> Result<crate::admission::MemorySnapshot> {
    let info = fs::read_to_string("/proc/meminfo")?;
    Ok(crate::admission::MemorySnapshot {
        total_bytes: parse_meminfo_bytes(&info, "MemTotal:")?,
        available_bytes: parse_meminfo_bytes(&info, "MemAvailable:")?,
        gtt_total_bytes: gtt_bytes(render)?,
        gtt_used_bytes: gtt_used_bytes(render)?,
        junction_temp_c: gpu_junction_temp_c(render),
    })
}

pub fn uid() -> u32 {
    // SAFETY: geteuid has no arguments and returns the caller's effective user ID.
    unsafe { libc::geteuid() }
}

pub fn require_device_access(path: &Path) -> Result<()> {
    let name = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: name is a live NUL-terminated path and faccessat writes no caller memory.
    let result = unsafe {
        libc::faccessat(
            libc::AT_FDCWD,
            name.as_ptr(),
            libc::R_OK | libc::W_OK,
            libc::AT_EACCESS,
        )
    };
    ensure!(
        result == 0,
        "{}: {}",
        path.display(),
        io::Error::last_os_error()
    );
    Ok(())
}

pub fn validate_device_capacity(render: &Path) -> Result<u64> {
    require_device_access(Path::new("/tmp"))
        .context("ROCm needs a writable /tmp during model loading. For a read-only root, mount /tmp as tmpfs for the runtime user")?;
    for path in [Path::new("/dev/kfd"), render] {
        device_group(path)?;
        require_device_access(path)
            .with_context(|| format!("grant access to {} and its numeric group", path.display()))?;
    }
    let mut limit = std::mem::MaybeUninit::<libc::rlimit>::uninit();
    // SAFETY: getrlimit writes one rlimit into a valid pointer on successful return.
    ensure!(
        unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, limit.as_mut_ptr()) } == 0,
        "read memlock limit: {}",
        io::Error::last_os_error()
    );
    // SAFETY: getrlimit succeeded and initialized the output.
    ensure!(
        unsafe { limit.assume_init() }.rlim_cur == libc::RLIM_INFINITY,
        "memlock must be unlimited"
    );
    let topology = topology(render)?;
    ensure!(
        topology.len() == 1
            && topology[0]
                .lines()
                .any(|line| property(line, "gfx_target_version") == Some("110501"))
            && topology[0].lines().any(|line| property(line, "cwsr_size")
                .and_then(|value| value.parse::<u64>().ok())
                .is_some_and(|v| v > 0)),
        "render device must report gfx1151 and a positive CWSR size"
    );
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
    let address = value.parse::<Ipv4Addr>().context("invalid IPv4 address")?;
    ensure!(
        address.is_private() || address.is_loopback(),
        "bind and peer addresses must be private IPv4 or loopback"
    );
    Ok(address)
}

pub fn peers(value: &str) -> Result<Vec<String>> {
    if value.is_empty() {
        return Ok(Vec::new());
    }
    let mut peers = Vec::new();
    for peer in value.split(',') {
        let address = peer.parse::<SocketAddrV4>().context("invalid RPC peer")?;
        private_address(&address.ip().to_string())?;
        let peer = address.to_string();
        ensure!(
            address.port() > 0 && peers.len() < 3 && !peers.contains(&peer),
            "invalid or duplicate RPC peers"
        );
        peers.push(peer);
    }
    Ok(peers)
}

pub fn worker_arguments(bind: &str, port: &str, transport: Transport) -> Result<Vec<String>> {
    ensure!(
        transport != Transport::Local,
        "workers require an explicit cluster transport"
    );
    let bind = private_address(bind)?.to_string();
    let port = port.parse::<u16>().context("invalid worker port")?;
    ensure!(port > 0, "invalid worker port");
    Ok(vec![
        "--host".into(),
        bind,
        "--port".into(),
        port.to_string(),
        "--device".into(),
        "ROCm0".into(),
        "-c".into(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_rpc_workers_only() -> Result<()> {
        assert!(worker_arguments("10.2.0.2", "50052", Transport::Local).is_err());
        assert!(worker_arguments("8.8.8.8", "50052", Transport::Tcp).is_err());
        assert!(worker_arguments("10.2.0.2", "0", Transport::Usb4).is_err());
        assert_eq!(
            worker_arguments("10.2.0.2", "50052", Transport::Usb4)?[5],
            "ROCm0"
        );
        assert!(peers("10.0.0.1:42,10.0.0.1:42").is_err());
        Ok(())
    }

    #[test]
    fn parses_meminfo_total_and_available() -> Result<()> {
        let sample = "MemTotal:       131072000 kB\nMemAvailable:   100663296 kB\n";
        assert_eq!(
            parse_meminfo_bytes(sample, "MemTotal:")?,
            131_072_000 * 1024
        );
        assert_eq!(
            parse_meminfo_bytes(sample, "MemAvailable:")?,
            100_663_296 * 1024
        );
        assert!(parse_meminfo_bytes(sample, "MemFree:").is_err());
        Ok(())
    }
}
