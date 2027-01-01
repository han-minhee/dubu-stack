use std::net::{IpAddr, Ipv4Addr, TcpStream};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use socket2::SockRef;

/// Origin/driver family of a discovered direct USB4 / Thunderbolt P2P IP interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Usb4LinkKind {
    WindowsUsb4Net,
    MacOsThunderboltBridge,
    LinuxThunderboltNet,
    EnvOverride,
}

impl Usb4LinkKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WindowsUsb4Net => "windows-usb4net",
            Self::MacOsThunderboltBridge => "macos-tb-bridge",
            Self::LinuxThunderboltNet => "linux-tb-net",
            Self::EnvOverride => "env-override",
        }
    }
}

/// Discovered local USB4 / Thunderbolt P2P IPv4 interface suitable for direct host-to-host transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Usb4Interface {
    pub name: String,
    pub description: String,
    pub ipv4: Ipv4Addr,
    pub mtu: u32,
    pub link_speed_gbps: f64,
    pub kind: Usb4LinkKind,
    pub is_link_local: bool,
    pub advisory: Option<String>,
}

/// Active transport kind for a connected peer edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeerLinkKind {
    Usb4Rdma,
    Usb4Ip,
    Tcp,
    InProcess,
}

impl PeerLinkKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Usb4Rdma => "usb4-rdma",
            Self::Usb4Ip => "usb4-ip",
            Self::Tcp => "tcp",
            Self::InProcess => "in-process",
        }
    }
}

/// Runtime telemetry describing a single peer link inside an initialized `CommBackend`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerLinkInfo {
    pub peer_rank: usize,
    pub kind: PeerLinkKind,
    pub local_addr: String,
    pub remote_addr: String,
    pub stripes: usize,
    pub link_speed_gbps: f64,
}

/// Returns `true` when `ip` is an IPv4 link-local (`169.254.0.0/16`) address.
#[inline]
pub fn is_link_local_ipv4(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(_) => false,
    }
}

/// Find the matching local `Usb4Interface` for `ip`, if any.
pub fn is_local_usb4_ip(ip: IpAddr, ifaces: &[Usb4Interface]) -> Option<&Usb4Interface> {
    let IpAddr::V4(v4) = ip else {
        return None;
    };
    ifaces.iter().find(|i| i.ipv4 == v4)
}

/// Order discovered USB4/Thunderbolt interfaces with the active direct P2P link first:
/// link-local (`169.254.0.0/16`) before other addresses, then higher link speed, then name/IP.
pub(crate) fn sort_usb4_interfaces(ifaces: &mut [Usb4Interface]) {
    ifaces.sort_by(|a, b| {
        b.is_link_local
            .cmp(&a.is_link_local)
            .then_with(|| b.link_speed_gbps.total_cmp(&a.link_speed_gbps))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.ipv4.cmp(&b.ipv4))
    });
}

/// Parse an explicit override (`--usb4-addr` or `DUBU_USB4_IP`) into `Usb4Interface` entries.
///
/// Returns `Some(vec![])` when the override explicitly disables USB4-IP discovery
/// (`"off"`, `"none"`, `"0"`, `"false"`), `Some(ifaces)` when valid IPv4 entries are parsed,
/// or `None` when no override is active.
pub fn parse_usb4_override(spec: &str) -> Option<Vec<Usb4Interface>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "off" | "none" | "0" | "false" | "disable" | "disabled"
    ) {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for (idx, part) in trimmed.split([',', ';']).enumerate() {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        let host = tok.split(':').next().unwrap_or(tok).trim();
        if let Ok(ipv4) = host.parse::<Ipv4Addr>()
            && !ipv4.is_unspecified()
        {
            out.push(Usb4Interface {
                name: format!("usb4-override-{idx}"),
                description: "Explicit USB4-IP override".to_owned(),
                ipv4,
                mtu: 1500,
                link_speed_gbps: 40.0,
                kind: Usb4LinkKind::EnvOverride,
                is_link_local: ipv4.is_link_local(),
                advisory: None,
            });
        }
    }
    Some(out)
}

/// Discover active local USB4 / Thunderbolt P2P IPv4 interfaces on the current OS,
/// honoring an explicit address or `DUBU_USB4_IP` environment variable when set.
pub fn discover_usb4_interfaces_with_override(explicit_addr: Option<&str>) -> Vec<Usb4Interface> {
    if let Some(spec) = explicit_addr
        && let Some(overridden) = parse_usb4_override(spec)
    {
        return overridden;
    }
    if let Ok(env_spec) = std::env::var("DUBU_USB4_IP")
        && let Some(overridden) = parse_usb4_override(&env_spec)
    {
        return overridden;
    }
    discover_os_usb4_interfaces()
}

/// Discover active local USB4 / Thunderbolt P2P IPv4 interfaces on the current OS.
pub fn discover_usb4_interfaces() -> Vec<Usb4Interface> {
    discover_usb4_interfaces_with_override(None)
}

fn discover_os_usb4_interfaces() -> Vec<Usb4Interface> {
    #[cfg(target_os = "windows")]
    {
        discover_windows_usb4()
    }
    #[cfg(target_os = "macos")]
    {
        discover_macos_usb4()
    }
    #[cfg(target_os = "linux")]
    {
        discover_linux_usb4()
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Apply low-latency, high-bandwidth socket options (`TCP_NODELAY`, keepalive, stepped buffer sizes).
pub fn tune_tcp_stream(stream: &TcpStream, high_speed: bool) {
    let _ = stream.set_nodelay(true);
    let sock = SockRef::from(stream);
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(15))
        .with_interval(Duration::from_secs(5));
    let _ = sock.set_tcp_keepalive(&keepalive);

    let candidates: &[usize] = if high_speed {
        &[4 * 1024 * 1024, 2 * 1024 * 1024, 1024 * 1024]
    } else {
        &[2 * 1024 * 1024, 1024 * 1024, 512 * 1024]
    };
    for &sz in candidates {
        if sock.set_send_buffer_size(sz).is_ok() {
            break;
        }
    }
    for &sz in candidates {
        if sock.set_recv_buffer_size(sz).is_ok() {
            break;
        }
    }
}

/// Default parallel TCP stream count (`1..=8`) for bulk transfers.
pub fn default_stripe_count(is_usb4_ip: bool) -> usize {
    if let Ok(val) = std::env::var("DUBU_TCP_STREAMS")
        && let Ok(n) = val.trim().parse::<usize>()
    {
        return n.clamp(1, 8);
    }
    if is_usb4_ip { 4 } else { 1 }
}

/// Resolve the local host's human-readable node name (`DUBU_NODE_NAME`, `COMPUTERNAME`,
/// `HOSTNAME`, or POSIX `gethostname`), falling back to `fallback` if unavailable.
pub fn local_hostname(fallback: &str) -> String {
    for var in ["DUBU_NODE_NAME", "COMPUTERNAME", "HOSTNAME"] {
        if let Ok(v) = std::env::var(var) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        // SAFETY: `buf` is a writable 256-byte buffer passed to POSIX `gethostname`.
        if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } == 0 {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            if let Ok(s) = std::str::from_utf8(&buf[..end]) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
        }
    }
    fallback.to_owned()
}

#[cfg(target_os = "windows")]
unsafe fn wide_ptr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    // SAFETY: Caller passes a valid NUL-terminated UTF-16 string inside Win32 adapter table.
    unsafe {
        while len < 512 && *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        String::from_utf16_lossy(slice)
    }
}

#[cfg(target_os = "windows")]
fn discover_windows_usb4() -> Vec<Usb4Interface> {
    use windows_sys::Win32::Foundation::{ERROR_BUFFER_OVERFLOW, ERROR_SUCCESS};
    use windows_sys::Win32::NetworkManagement::IpHelper::{
        GAA_FLAG_INCLUDE_PREFIX, GetAdaptersAddresses, IP_ADAPTER_ADDRESSES_LH,
    };
    use windows_sys::Win32::Networking::WinSock::{AF_INET, SOCKADDR_IN};

    const IF_OPER_STATUS_UP: i32 = 1;

    let mut buf_len: u32 = 32 * 1024;
    let mut buf = vec![0u8; buf_len as usize];
    // SAFETY: Query adapter table size and populate `buf` with Win32 `GetAdaptersAddresses`.
    let mut ret = unsafe {
        GetAdaptersAddresses(
            AF_INET as u32,
            GAA_FLAG_INCLUDE_PREFIX,
            std::ptr::null(),
            buf.as_mut_ptr().cast::<IP_ADAPTER_ADDRESSES_LH>(),
            &mut buf_len,
        )
    };
    if ret == ERROR_BUFFER_OVERFLOW && buf_len > 0 && buf_len <= 16 * 1024 * 1024 {
        buf.resize(buf_len as usize, 0);
        // SAFETY: `buf` has been resized to at least `buf_len` bytes reported by Win32.
        ret = unsafe {
            GetAdaptersAddresses(
                AF_INET as u32,
                GAA_FLAG_INCLUDE_PREFIX,
                std::ptr::null(),
                buf.as_mut_ptr().cast::<IP_ADAPTER_ADDRESSES_LH>(),
                &mut buf_len,
            )
        };
    }
    if ret != ERROR_SUCCESS {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut cur = buf.as_ptr().cast::<IP_ADAPTER_ADDRESSES_LH>();
    while !cur.is_null() {
        // SAFETY: `cur` points inside `buf` to a valid `IP_ADAPTER_ADDRESSES_LH` node.
        let adapter = unsafe { &*cur };
        if adapter.OperStatus == IF_OPER_STATUS_UP {
            // SAFETY: Win32 populates `FriendlyName` and `Description` with NUL-terminated UTF-16.
            let name = unsafe { wide_ptr_to_string(adapter.FriendlyName) };
            // SAFETY: See above.
            let desc = unsafe { wide_ptr_to_string(adapter.Description) };
            let combined = format!("{name} {desc}").to_ascii_lowercase();
            if combined.contains("usb4") || combined.contains("thunderbolt") {
                let raw_bps = adapter.TransmitLinkSpeed.max(adapter.ReceiveLinkSpeed);
                let link_speed_gbps = if raw_bps > 0 && raw_bps != u64::MAX {
                    (raw_bps as f64) / 1e9
                } else {
                    20.0
                };
                let mtu = adapter.Mtu;
                let advisory = if mtu > 9000 {
                    Some(format!(
                        "Windows USB4NET MTU is {mtu} (macOS Thunderbolt Bridge defaults to 1500); TCP MSS clamps automatically, and ensure Windows Firewall allows dubu on Public/Private profiles if hosting rank 0"
                    ))
                } else {
                    None
                };

                let mut u_ptr = adapter.FirstUnicastAddress;
                while !u_ptr.is_null() {
                    // SAFETY: `u_ptr` walks the Win32 `FirstUnicastAddress` linked list inside `buf`.
                    let u = unsafe { &*u_ptr };
                    let sa = u.Address.lpSockaddr;
                    if !sa.is_null() {
                        // SAFETY: `sa` points to a valid sockaddr with `sa_family` populated.
                        let family = unsafe { (*sa).sa_family };
                        if family == AF_INET {
                            // SAFETY: `family == AF_INET` guarantees `SOCKADDR_IN` layout.
                            let sin = unsafe { &*(sa.cast::<SOCKADDR_IN>()) };
                            // SAFETY: `S_un.S_addr` is the 32-bit big-endian IPv4 address.
                            let s_addr = unsafe { sin.sin_addr.S_un.S_addr };
                            let ip = Ipv4Addr::from(u32::from_be(s_addr));
                            if !ip.is_unspecified() && !ip.is_loopback() {
                                out.push(Usb4Interface {
                                    name: name.clone(),
                                    description: desc.clone(),
                                    ipv4: ip,
                                    mtu,
                                    link_speed_gbps,
                                    kind: Usb4LinkKind::WindowsUsb4Net,
                                    is_link_local: ip.is_link_local(),
                                    advisory: advisory.clone(),
                                });
                            }
                        }
                    }
                    u_ptr = u.Next;
                }
            }
        }
        cur = adapter.Next;
    }

    sort_usb4_interfaces(&mut out);
    out
}

/// Parse `networksetup -listallhardwareports` output into `(port_name, device_name)` pairs
/// for Thunderbolt / USB4 ports.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn parse_macos_hardware_ports(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur_port: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Hardware Port:") {
            cur_port = Some(rest.trim().to_owned());
        } else if let Some(rest) = trimmed.strip_prefix("Device:") {
            let dev = rest.trim().to_owned();
            if let Some(port) = cur_port.take() {
                let lower = port.to_ascii_lowercase();
                if lower.contains("thunderbolt") || lower.contains("usb4") {
                    out.push((port, dev));
                }
            }
        }
    }
    out
}

/// Parse `ifconfig <dev>` output for `(is_active, mtu)`.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn parse_macos_ifconfig_status_mtu(text: &str) -> (bool, u32) {
    let mut mtu = 1500u32;
    let mut active = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(pos) = trimmed.find("mtu ") {
            let after = &trimmed[pos + 4..];
            let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(val) = digits.parse::<u32>() {
                mtu = val;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("status:")
            && rest.trim().eq_ignore_ascii_case("active")
        {
            active = true;
        }
    }
    (active, mtu)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn unix_ipv4_addrs() -> Vec<(String, Ipv4Addr)> {
    use std::ffi::CStr;

    let mut ifap: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: `getifaddrs` allocates a linked list of interface addresses freed below.
    if unsafe { libc::getifaddrs(&mut ifap) } != 0 || ifap.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = ifap;
    while !cur.is_null() {
        // SAFETY: `cur` walks the valid `getifaddrs` list until null.
        let ifa = unsafe { &*cur };
        let flags = ifa.ifa_flags as i32;
        let up_running = (flags & libc::IFF_UP) != 0 && (flags & libc::IFF_RUNNING) != 0;
        let is_loopback = (flags & libc::IFF_LOOPBACK) != 0;
        if up_running && !is_loopback && !ifa.ifa_name.is_null() && !ifa.ifa_addr.is_null() {
            // SAFETY: `ifa_addr` is non-null and holds a valid `sockaddr` header.
            let family = unsafe { (*ifa.ifa_addr).sa_family as i32 };
            if family == libc::AF_INET {
                // SAFETY: `ifa_name` is a valid NUL-terminated C string.
                let name = unsafe { CStr::from_ptr(ifa.ifa_name) }
                    .to_string_lossy()
                    .into_owned();
                // SAFETY: `family == AF_INET` guarantees `sockaddr_in` layout.
                let sin = unsafe { &*(ifa.ifa_addr.cast::<libc::sockaddr_in>()) };
                let ip = Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
                if !ip.is_unspecified() && !ip.is_loopback() {
                    out.push((name, ip));
                }
            }
        }
        cur = ifa.ifa_next;
    }
    // SAFETY: `ifap` was returned by `getifaddrs` above.
    unsafe { libc::freeifaddrs(ifap) };
    out
}

/// Parse `system_profiler SPThunderboltDataType` output and return the best negotiated
/// speed (in Gb/s) among connected Thunderbolt/USB4 receptacles.
///
/// Disconnected receptacles often still advertise `Speed: Up to 40 Gb/s`; those are ignored.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(crate) fn parse_macos_thunderbolt_speed_gbps(text: &str) -> Option<f64> {
    #[derive(Default)]
    struct Block {
        connected: bool,
        speed_gbps: Option<f64>,
    }
    fn parse_speed(line: &str) -> Option<f64> {
        let rest = line.strip_prefix("Speed:")?.trim();
        let lower = rest.to_ascii_lowercase();
        if !lower.contains("gb/s") {
            return None;
        }
        let val = rest
            .split_whitespace()
            .find_map(|tok| tok.parse::<f64>().ok())?;
        (val.is_finite() && val > 0.0).then_some(val)
    }

    let mut best: Option<f64> = None;
    let mut current = Block::default();
    let flush = |block: &mut Block, best: &mut Option<f64>| {
        if block.connected
            && let Some(speed) = block.speed_gbps
        {
            *best = Some(best.map_or(speed, |cur| cur.max(speed)));
        }
        *block = Block::default();
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "Port:" || trimmed.starts_with("Receptacle") {
            flush(&mut current, &mut best);
            continue;
        }
        if let Some(status) = trimmed.strip_prefix("Status:") {
            let lower = status.trim().to_ascii_lowercase();
            current.connected = lower == "device connected"
                || (lower.contains("connected")
                    && !lower.contains("disconnected")
                    && !lower.contains("no device"));
        } else if let Some(speed) = parse_speed(trimmed) {
            current.speed_gbps = Some(speed);
        }
    }
    flush(&mut current, &mut best);
    best
}

#[cfg(target_os = "macos")]
fn discover_macos_usb4() -> Vec<Usb4Interface> {
    let addrs = unix_ipv4_addrs();
    if addrs.is_empty() {
        return Vec::new();
    }

    let hw_ports = std::process::Command::new("networksetup")
        .arg("-listallhardwareports")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_macos_hardware_ports(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default();

    let link_speed_gbps = std::process::Command::new("system_profiler")
        .arg("SPThunderboltDataType")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| parse_macos_thunderbolt_speed_gbps(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or(40.0);

    let mut out = Vec::new();
    for (ifname, ip) in addrs {
        let port_match = hw_ports.iter().find(|(_, dev)| dev == &ifname);
        // Fall back to bridge* link-local interfaces only when `networksetup` is unavailable;
        // avoid matching unrelated link-local `en*` devices or virtual bridges when hardware
        // ports were already reported.
        let fallback_bridge =
            hw_ports.is_empty() && ip.is_link_local() && ifname.starts_with("bridge");
        let Some(desc) = port_match
            .map(|(p, _)| p.clone())
            .or_else(|| fallback_bridge.then(|| "Thunderbolt Bridge".to_owned()))
        else {
            continue;
        };

        let ifcfg = std::process::Command::new("ifconfig")
            .arg(&ifname)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let (active, mtu) = if ifcfg.is_empty() {
            (true, 1500)
        } else {
            parse_macos_ifconfig_status_mtu(&ifcfg)
        };
        if !active {
            continue;
        }
        let advisory = if mtu <= 1500 {
            Some(format!(
                "macOS Thunderbolt Bridge MTU is {mtu} (caps inbound Windows->macOS TCP around ~0.75 GB/s / ~6 Gbps while macOS->Windows reaches ~3.7 GB/s); try `sudo ifconfig bridge0 mtu 9000` or `networksetup -setMTU \"Thunderbolt Bridge\" 9000` where supported"
            ))
        } else {
            None
        };
        out.push(Usb4Interface {
            name: ifname,
            description: desc,
            ipv4: ip,
            mtu,
            link_speed_gbps,
            kind: Usb4LinkKind::MacOsThunderboltBridge,
            is_link_local: ip.is_link_local(),
            advisory,
        });
    }
    sort_usb4_interfaces(&mut out);
    out
}

#[cfg(target_os = "linux")]
fn discover_linux_usb4() -> Vec<Usb4Interface> {
    let addrs = unix_ipv4_addrs();
    let mut out = Vec::new();
    for (ifname, ip) in addrs {
        let uevent_path = format!("/sys/class/net/{ifname}/device/uevent");
        let uevent = std::fs::read_to_string(&uevent_path).unwrap_or_default();
        let is_tb = uevent.contains("DRIVER=thunderbolt-net")
            || uevent.contains("DRIVER=usb4")
            || ifname.starts_with("thunderbolt")
            || ifname.starts_with("usb4")
            || ifname.starts_with("tb");
        if !is_tb {
            continue;
        }
        let mtu = std::fs::read_to_string(format!("/sys/class/net/{ifname}/mtu"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1500);
        let speed_gbps = std::fs::read_to_string(format!("/sys/class/net/{ifname}/speed"))
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .filter(|&mbps| mbps > 0)
            .map(|mbps| (mbps as f64) / 1000.0)
            .unwrap_or(20.0);
        out.push(Usb4Interface {
            name: ifname,
            description: "Linux Thunderbolt/USB4 IP".to_owned(),
            ipv4: ip,
            mtu,
            link_speed_gbps: speed_gbps,
            kind: Usb4LinkKind::LinuxThunderboltNet,
            is_link_local: ip.is_link_local(),
            advisory: None,
        });
    }
    sort_usb4_interfaces(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_macos_hardware_ports_and_ifconfig() {
        let ports_txt = "\
Hardware Port: Ethernet Adapter (en3)
Device: en3
Ethernet Address: 32:67:7c:3f:a9:0a

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 36:8b:6e:2f:ce:00

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: a0:9a:8e:18:56:fb

Hardware Port: Thunderbolt 1
Device: en1
Ethernet Address: 36:8b:6e:2f:ce:00
";
        let parsed = parse_macos_hardware_ports(ports_txt);
        assert_eq!(
            parsed,
            vec![
                ("Thunderbolt Bridge".to_owned(), "bridge0".to_owned()),
                ("Thunderbolt 1".to_owned(), "en1".to_owned()),
            ]
        );

        let ifcfg_active = "\
bridge0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 169.254.71.51 netmask 0xffff0000 broadcast 169.254.255.255
\tmedia: autoselect
\tstatus: active
";
        assert_eq!(parse_macos_ifconfig_status_mtu(ifcfg_active), (true, 1500));

        let ifcfg_inactive = "\
en2: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 9000
\tstatus: inactive
";
        assert_eq!(
            parse_macos_ifconfig_status_mtu(ifcfg_inactive),
            (false, 9000)
        );
    }

    #[test]
    fn parses_usb4_override_modes() {
        assert_eq!(parse_usb4_override("off"), Some(Vec::new()));
        assert_eq!(parse_usb4_override("NONE"), Some(Vec::new()));
        assert_eq!(parse_usb4_override(""), None);

        let parsed = parse_usb4_override("169.254.85.128:42100, 10.254.0.1").unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].ipv4, Ipv4Addr::new(169, 254, 85, 128));
        assert!(parsed[0].is_link_local);
        assert_eq!(parsed[1].ipv4, Ipv4Addr::new(10, 254, 0, 1));
        assert!(!parsed[1].is_link_local);
    }

    #[test]
    fn parses_macos_thunderbolt_connected_speed_and_ignores_disconnected() {
        let connected = "\
Thunderbolt/USB4:

    Thunderbolt/USB4 Bus 0:

      Receptacle: 1
          Status: Device connected
          Speed: 40 Gb/s
          Link Status: 2.0x

      Receptacle: 2
          Status: No device connected
          Speed: Up to 40 Gb/s
";
        assert_eq!(parse_macos_thunderbolt_speed_gbps(connected), Some(40.0));

        let disconnected = "\
Thunderbolt/USB4:

    Thunderbolt/USB4 Bus 0:

      Receptacle: 1
          Status: No device connected
          Speed: Up to 40 Gb/s
";
        assert_eq!(parse_macos_thunderbolt_speed_gbps(disconnected), None);

        let explicitly_disconnected = "\
Thunderbolt/USB4:

    Thunderbolt/USB4 Bus 0:

      Port:
          Status: Disconnected
          Speed: 40 Gb/s
          Receptacle: 1
";
        assert_eq!(
            parse_macos_thunderbolt_speed_gbps(explicitly_disconnected),
            None
        );

        let slower_connected = connected.replace("40 Gb/s", "20 Gb/s");
        assert_eq!(
            parse_macos_thunderbolt_speed_gbps(&slower_connected),
            Some(20.0)
        );
    }

    #[test]
    fn sorts_link_local_and_faster_usb4_interfaces_first() {
        let make = |name: &str, ip: Ipv4Addr, speed: f64, link_local: bool| Usb4Interface {
            name: name.into(),
            description: String::new(),
            ipv4: ip,
            mtu: 1500,
            link_speed_gbps: speed,
            kind: Usb4LinkKind::WindowsUsb4Net,
            is_link_local: link_local,
            advisory: None,
        };
        let mut ifaces = vec![
            make("aaa", Ipv4Addr::new(10, 0, 0, 1), 40.0, false),
            make("zzz", Ipv4Addr::new(169, 254, 1, 2), 20.0, true),
            make("bbb", Ipv4Addr::new(169, 254, 3, 4), 40.0, true),
        ];
        sort_usb4_interfaces(&mut ifaces);
        let names: Vec<&str> = ifaces.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["bbb", "zzz", "aaa"]);
    }

    #[test]
    fn matches_local_usb4_ip() {
        let ifaces = vec![Usb4Interface {
            name: "Ethernet 3".into(),
            description: "USB4(TM) P2P Network Adapter".into(),
            ipv4: Ipv4Addr::new(169, 254, 85, 128),
            mtu: 62000,
            link_speed_gbps: 20.0,
            kind: Usb4LinkKind::WindowsUsb4Net,
            is_link_local: true,
            advisory: None,
        }];
        assert!(is_local_usb4_ip(IpAddr::V4(Ipv4Addr::new(169, 254, 85, 128)), &ifaces).is_some());
        assert!(is_local_usb4_ip(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 45)), &ifaces).is_none());
    }
}
