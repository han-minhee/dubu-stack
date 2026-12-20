//! What this machine can contribute to a cluster.
//!
//! Deliberately dependency-free: this crate cross-compiles to Android and iOS,
//! and a system-info crate is a poor trade for four numbers. Fields that cannot
//! be determined on a platform are reported as `0`/`None` rather than guessed —
//! the coordinator must treat unknown capacity as "do not plan against it".

use cobble_net::NodeProfile;

/// Backend identifiers this build can instantiate.
pub fn available_backends() -> Vec<String> {
    let mut v = vec!["cpu".to_string()];
    if cfg!(feature = "openvino") {
        v.push("openvino".to_string());
    }
    v
}

/// Collect this node's profile. `ms_per_layer_per_token` starts as `None`; it is
/// filled in once the node has actually run a stage.
pub fn collect(node_name: impl Into<String>) -> NodeProfile {
    let (total_ram_mb, avail_ram_mb) = memory_mb();
    NodeProfile {
        node_name: node_name.into(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_cores: std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(0),
        total_ram_mb,
        avail_ram_mb,
        backends: available_backends(),
        ms_per_layer_per_token: None,
        battery_percent: None,
    }
}

/// A default node name: the host name where we can get it cheaply, else the
/// platform pair, so two phones at least read as "android/aarch64".
pub fn default_node_name() -> String {
    std::env::var("COBBLE_NODE_NAME")
        .ok()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH))
}

/// (total, available) in MiB. Linux and Android read `/proc/meminfo`; other
/// platforms report 0 until a platform shim fills this in.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn memory_mb() -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let field = |key: &str| -> u64 {
        text.lines()
            .find_map(|l| l.strip_prefix(key))
            // "MemTotal:      16316396 kB"
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|kb| kb.parse::<u64>().ok())
            .map(|kb| kb / 1024)
            .unwrap_or(0)
    };
    // MemAvailable is the kernel's own estimate of what a new workload can get,
    // which is what stage sizing actually cares about (MemFree understates it).
    (field("MemTotal:"), field("MemAvailable:"))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn memory_mb() -> (u64, u64) {
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_reports_something_usable() {
        let p = collect("test-node");
        assert_eq!(p.node_name, "test-node");
        assert!(p.cpu_cores >= 1, "should detect at least one core");
        assert!(p.backends.contains(&"cpu".to_string()));
        assert!(!p.arch.is_empty() && !p.os.is_empty());
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn linux_reads_meminfo() {
        let (total, avail) = memory_mb();
        assert!(total > 0, "MemTotal should parse on Linux");
        assert!(avail <= total, "available {avail} exceeds total {total}");
    }
}
