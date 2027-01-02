//! Linux USB4STREAM ConfigFS `busy_poll=1` and `throttling=0` inspection and setup guidance.

use std::fs;
use std::path::Path;

/// Default Linux ConfigFS root for `thunderbolt_stream` / USB4STREAM endpoints.
pub const USB4STREAM_CONFIGFS_ROOT: &str = "/sys/kernel/config/thunderbolt/stream";

/// Observed ConfigFS attributes for a single USB4STREAM endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Usb4ConfigFsEndpoint {
    pub path: String,
    pub index: Option<u32>,
    pub busy_poll: Option<bool>,
    pub throttling_ns: Option<u32>,
    pub ring_size: Option<u32>,
}

impl Usb4ConfigFsEndpoint {
    /// True when the endpoint is configured for minimum-latency Perseus/decode AllReduce.
    pub fn is_low_latency_tuned(&self) -> bool {
        self.busy_poll == Some(true) && self.throttling_ns == Some(0)
    }
}

/// Summary of all discovered USB4STREAM ConfigFS endpoints plus actionable guidance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Usb4BusyPollReport {
    pub configfs_present: bool,
    pub endpoints: Vec<Usb4ConfigFsEndpoint>,
    pub guidance: Vec<String>,
}

impl Usb4BusyPollReport {
    pub fn all_tuned(&self) -> bool {
        !self.endpoints.is_empty() && self.endpoints.iter().all(|e| e.is_low_latency_tuned())
    }
}

/// Inspect the host's live USB4STREAM ConfigFS tree for `busy_poll=1` and `throttling=0`.
pub fn inspect_usb4_busy_poll() -> Usb4BusyPollReport {
    inspect_usb4_busy_poll_at(Path::new(USB4STREAM_CONFIGFS_ROOT))
}

/// Inspect an arbitrary ConfigFS root path (testable without kernel ConfigFS mounted).
pub fn inspect_usb4_busy_poll_at(root: &Path) -> Usb4BusyPollReport {
    let mut report = Usb4BusyPollReport {
        configfs_present: root.is_dir(),
        endpoints: Vec::new(),
        guidance: Vec::new(),
    };
    if !report.configfs_present {
        report.guidance.push(format!(
            "USB4STREAM ConfigFS not found at {}; mount configfs and load `thunderbolt_stream`, then provision with `usb4-rdma-ctl init --busy-poll --throttling-ns 0` for <=20-25 us 10-14 KiB AllReduce",
            root.display()
        ));
        return report;
    }

    let read_trim = |p: &Path| fs::read_to_string(p).ok().map(|s| s.trim().to_owned());
    let Ok(groups) = fs::read_dir(root) else {
        return report;
    };
    for group in groups.flatten() {
        let gpath = group.path();
        if !gpath.is_dir() || gpath.file_name().is_some_and(|n| n == "coupling") {
            continue;
        }
        let Ok(entries) = fs::read_dir(&gpath) else {
            continue;
        };
        for entry in entries.flatten() {
            let epath = entry.path();
            if !epath.is_dir() || !epath.join("index").is_file() {
                continue;
            }
            let index = read_trim(&epath.join("index")).and_then(|s| s.parse::<u32>().ok());
            let busy_poll = read_trim(&epath.join("busy_poll")).map(|s| s != "0");
            let throttling_ns =
                read_trim(&epath.join("throttling")).and_then(|s| s.parse::<u32>().ok());
            let ring_size = read_trim(&epath.join("ring_size")).and_then(|s| s.parse::<u32>().ok());
            let ep = Usb4ConfigFsEndpoint {
                path: epath.display().to_string(),
                index,
                busy_poll,
                throttling_ns,
                ring_size,
            };
            if ep.busy_poll == Some(false) {
                report.guidance.push(format!(
                    "{}: busy_poll=0 (adds interrupt wake jitter on 10-14 KiB AllReduce); set `echo 1 | sudo tee {}/busy_poll` and run `usb4-rdmad --backend usb4-busy-poll`",
                    ep.path, ep.path
                ));
            }
            if ep.busy_poll.is_none() {
                report.guidance.push(format!(
                    "{}: busy_poll attribute missing (kernel may lack USB4STREAM busy_poll support); upgrade kernel or keep default readiness backend",
                    ep.path
                ));
            }
            if let Some(thr) = ep.throttling_ns
                && thr > 0
            {
                report.guidance.push(format!(
                    "{}: throttling={} ns (> 0 delays small decode AllReduce completions); set `echo 0 | sudo tee {}/throttling`",
                    ep.path, thr, ep.path
                ));
            }
            if let Some(ring) = ep.ring_size
                && ring < 256
            {
                report.guidance.push(format!(
                    "{}: ring_size={ring} (< 256); set ring_size=256 for peak throughput and fewer stalls",
                    ep.path
                ));
            }
            report.endpoints.push(ep);
        }
    }
    report.endpoints.sort_by(|a, b| a.path.cmp(&b.path));
    if report.endpoints.is_empty() {
        report.guidance.push(format!(
            "No USB4STREAM endpoints provisioned under {}; run `usb4-rdma-ctl init --busy-poll --ring-size 256 --throttling-ns 0` on both hosts",
            root.display()
        ));
    }
    report
}

/// Emit a single concise diagnostic log summarizing ConfigFS `busy_poll=1` status.
pub(super) fn log_busy_poll_guidance_once() {
    let report = inspect_usb4_busy_poll();
    if report.all_tuned() {
        tracing::info!(
            "usb4 configfs low-latency tuning active: {} endpoint(s) at busy_poll=1 throttling=0",
            report.endpoints.len()
        );
    } else if let Some(first) = report.guidance.first() {
        tracing::warn!(
            "usb4 configfs tuning advisory ({} item(s)): {first}",
            report.guidance.len()
        );
    }
}
