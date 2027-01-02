//! Pure-Rust integration for Microsoft `windows-usb4-rdma` (`v0.1.1`, `ndprov.dll` NDv2 COM SPI).
//!
//! Zero C/C++ build dependencies: loads `ndprov.dll` at runtime via `libloading` and drives
//! two-sided `Send`/`Receive` over page-aligned registered `IND2MemoryRegion` rings.

pub mod comm_impl;
pub mod ffi;
#[cfg(test)]
mod tests;

pub use comm_impl::{Nd2Comm, Nd2LinkConfig, Nd2MsgHeader, Nd2RingLayout};
pub use ffi::{
    CLSID_ND_USB4_PROVIDER, Guid, IID_IND2_ADAPTER, IID_IND2_COMPLETION_QUEUE, IID_IND2_CONNECTOR,
    IID_IND2_LISTENER, IID_IND2_MEMORY_REGION, IID_IND2_MEMORY_WINDOW, IID_IND2_OVERLAPPED,
    IID_IND2_PROVIDER, IID_IND2_QUEUE_PAIR, IID_IND2_SHARED_RECEIVE_QUEUE, IID_IUNKNOWN,
    ND_BUFFER_OVERFLOW, ND_CONNECTION_ABORTED, ND_CONNECTION_ACTIVE, ND_CONNECTION_INVALID,
    ND_CONNECTION_REFUSED, ND_CQ_NOTIFY_ANY, ND_CQ_NOTIFY_ERRORS, ND_CQ_NOTIFY_SOLICITED,
    ND_DEVICE_BUSY, ND_DEVICE_NOT_READY, ND_DEVICE_REMOVED, ND_HOST_UNREACHABLE,
    ND_INVALID_ADDRESS, ND_INVALID_BUFFER_SIZE, ND_INVALID_DEVICE_REQUEST, ND_INVALID_DEVICE_STATE,
    ND_INVALID_HANDLE, ND_INVALID_PARAMETER, ND_IO_TIMEOUT, ND_MR_FLAG_ALLOW_LOCAL_WRITE,
    ND_NETWORK_UNREACHABLE, ND_NO_MEMORY, ND_NO_MORE_ENTRIES, ND_NOT_SUPPORTED, ND_PENDING,
    ND_REMOTE_ERROR, ND_SUCCESS, ND_TIMEOUT, ND_UNSUCCESSFUL, NDPROV_MAX_QUEUE_DEPTH,
    Nd2AdapterInfo, Nd2RequestType, Nd2Result, Nd2Sge, RDMA_PAGE_SIZE, candidate_ndprov_paths,
    hr_is_ok, hr_name,
};

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv4Addr;
use std::path::PathBuf;

/// Default installation path for `ndprov.dll` from `microsoft/windows-usb4-rdma` release zips.
pub const DEFAULT_NDPROV_PATH: &str = r"C:\Tools\windows-usb4-rdma\ndprov.dll";

/// Environment variable overriding the `ndprov.dll` path (checked first).
pub const ENV_NDPROV_PATH: &str = "USB4_NDPROV_PATH";

/// Secondary environment variable overriding the `ndprov.dll` path.
pub const ENV_DUBU_NDPROV_PATH: &str = "DUBU_NDPROV_PATH";

/// Default NDv2 listener port for Dubu distributed ranks.
pub const DEFAULT_ND2_PORT: u16 = 19400;

/// Classified subnet entry for a discovered USB4 P2P IPv4 address.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nd2SubnetInfo {
    pub ip: Ipv4Addr,
    pub is_link_local: bool,
    pub slash30_network: Ipv4Addr,
}

/// Result of analyzing IPv4 addresses bound to `windows-usb4-rdma` adapters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nd2AddressAnalysis {
    pub addresses: Vec<Nd2SubnetInfo>,
    pub has_ambiguous_link_local: bool,
    pub overlapping_slash30: Vec<Ipv4Addr>,
    pub duplicate_ips: Vec<Ipv4Addr>,
    pub warnings: Vec<String>,
}

/// Readiness probe report for `windows-usb4-rdma` (`ndprov.dll` NDv2).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nd2ProbeReport {
    pub available: bool,
    pub dll_loaded: bool,
    pub dll_path: Option<PathBuf>,
    pub adapter_addresses: Vec<Ipv4Addr>,
    pub analysis: Nd2AddressAnalysis,
    pub reason: Option<String>,
    pub hints: Vec<String>,
}

/// Return the `/30` network address containing `ip`.
#[inline]
pub const fn slash30_base(ip: Ipv4Addr) -> Ipv4Addr {
    let [a, b, c, d] = ip.octets();
    Ipv4Addr::new(a, b, c, d & 0xFC)
}

/// Detect ambiguous `169.254.0.0/16` multi-cable overlaps and duplicate `/30` subnets.
pub fn analyze_addresses(addrs: &[Ipv4Addr]) -> Nd2AddressAnalysis {
    let mut entries = Vec::with_capacity(addrs.len());
    let mut link_local_count = 0usize;
    let mut seen_ips: BTreeSet<Ipv4Addr> = BTreeSet::new();
    let mut dup_ips: BTreeSet<Ipv4Addr> = BTreeSet::new();
    let mut slash30_counts: BTreeMap<Ipv4Addr, usize> = BTreeMap::new();

    for &ip in addrs {
        if !seen_ips.insert(ip) {
            dup_ips.insert(ip);
        }
        let is_ll = ip.is_link_local();
        if is_ll {
            link_local_count += 1;
        }
        let net = slash30_base(ip);
        if !is_ll {
            *slash30_counts.entry(net).or_insert(0) += 1;
        }
        entries.push(Nd2SubnetInfo {
            ip,
            is_link_local: is_ll,
            slash30_network: net,
        });
    }

    let has_ambiguous_link_local = addrs.len() > 1 && link_local_count > 0;
    let overlapping_slash30: Vec<Ipv4Addr> = slash30_counts
        .into_iter()
        .filter_map(|(net, count)| (count > 1).then_some(net))
        .collect();
    let duplicate_ips: Vec<Ipv4Addr> = dup_ips.into_iter().collect();

    let mut warnings = Vec::new();
    if !duplicate_ips.is_empty() {
        warnings.push(format!(
            "Duplicate IPv4 address(es) on USB4 RDMA adapters: {duplicate_ips:?}"
        ));
    }
    if has_ambiguous_link_local {
        warnings.push(
            "Multiple USB4 adapters detected with link-local 169.254.0.0/16 address(es); \
             Windows routes overlap and break NdResolveAddress. Assign distinct /30 subnets \
             per cable (e.g. 192.168.10.1/30, 192.168.20.1/30)."
                .to_owned(),
        );
    }
    if !overlapping_slash30.is_empty() {
        warnings.push(format!(
            "Multiple USB4 RDMA adapter addresses share the same /30 subnet(s): {overlapping_slash30:?}; \
             assign one unique /30 per cable."
        ));
    }

    Nd2AddressAnalysis {
        addresses: entries,
        has_ambiguous_link_local,
        overlapping_slash30,
        duplicate_ips,
        warnings,
    }
}

fn default_setup_hints() -> Vec<String> {
    vec![
        "Install microsoft/windows-usb4-rdma v0.1.1 to C:\\Tools\\windows-usb4-rdma\\ndprov.dll (or set USB4_NDPROV_PATH)."
            .to_owned(),
        "Run `ndprov_install.exe install` from an elevated prompt to register CLSID {1F6A4848-5D04-4C77-B96C-4AB28A39449D}."
            .to_owned(),
        "Windows assigns gateway-less USB4 P2P adapters to the Public firewall profile; allow your /30 subnet (or set Private) before connecting."
            .to_owned(),
    ]
}

/// Probe `microsoft/windows-usb4-rdma` (`ndprov.dll` NDv2) availability on this host.
#[cfg(target_os = "windows")]
pub fn probe_nd2() -> Nd2ProbeReport {
    match ffi::LoadedNd2Provider::load() {
        Ok(provider) => match provider.query_ipv4_addresses() {
            Ok(addrs) => {
                let analysis = analyze_addresses(&addrs);
                let mut hints = analysis.warnings.clone();
                if addrs.is_empty() {
                    hints.push(
                        "ndprov.dll loaded, but no USB4 P2P adapter IPv4 addresses were returned. Confirm a USB4 cable is attached and the adapter is Up."
                            .to_owned(),
                    );
                }
                hints.push(
                    "Windows assigns gateway-less USB4 P2P adapters to the Public firewall profile; scope firewall rules to your /30 subnet."
                        .to_owned(),
                );
                Nd2ProbeReport {
                    available: !addrs.is_empty(),
                    dll_loaded: true,
                    dll_path: Some(provider.dll_path.clone()),
                    adapter_addresses: addrs,
                    analysis,
                    reason: None,
                    hints,
                }
            }
            Err(e) => Nd2ProbeReport {
                available: false,
                dll_loaded: true,
                dll_path: Some(provider.dll_path.clone()),
                adapter_addresses: Vec::new(),
                analysis: Nd2AddressAnalysis::default(),
                reason: Some(e.to_string()),
                hints: default_setup_hints(),
            },
        },
        Err(e) => Nd2ProbeReport {
            available: false,
            dll_loaded: false,
            dll_path: None,
            adapter_addresses: Vec::new(),
            analysis: Nd2AddressAnalysis::default(),
            reason: Some(e.to_string()),
            hints: default_setup_hints(),
        },
    }
}

/// Probe stub on non-Windows hosts.
#[cfg(not(target_os = "windows"))]
pub fn probe_nd2() -> Nd2ProbeReport {
    Nd2ProbeReport {
        available: false,
        dll_loaded: false,
        dll_path: None,
        adapter_addresses: Vec::new(),
        analysis: Nd2AddressAnalysis::default(),
        reason: Some(
            "windows-nd2 is only available on Windows 11 with ndprov.dll (v0.1.1)".to_owned(),
        ),
        hints: default_setup_hints(),
    }
}
