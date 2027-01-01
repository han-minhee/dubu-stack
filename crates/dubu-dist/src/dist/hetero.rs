use serde::{Deserialize, Serialize};

use crate::dist::{DistError, ParallelMode, Result};
use dubu_core::core::profile::{DeviceProfile, RdmaLinkCalibration};

/// Hardware capability advertisement exchanged between cluster ranks during bootstrap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeCapability {
    pub node_name: String,
    pub device_name: String,
    pub backend: String,
    pub family: String,
    pub allocatable_bytes: u64,
    pub bandwidth_gbs: f64,
    pub compute_tflops: f64,
    pub has_usb4_rdma: bool,
    #[serde(default)]
    pub os: String,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub has_usb4_ip: bool,
    #[serde(default)]
    pub usb4_link_gbps: f64,
    #[serde(default)]
    pub usb4_addrs: Vec<String>,
}

impl Default for NodeCapability {
    fn default() -> Self {
        Self {
            node_name: "unknown".to_owned(),
            device_name: "unknown".to_owned(),
            backend: "unknown".to_owned(),
            family: "GenericGpu".to_owned(),
            allocatable_bytes: 16 * (1u64 << 30),
            bandwidth_gbs: 100.0,
            compute_tflops: 10.0,
            has_usb4_rdma: false,
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            has_usb4_ip: false,
            usb4_link_gbps: 0.0,
            usb4_addrs: Vec::new(),
        }
    }
}

impl NodeCapability {
    /// Construct a [`NodeCapability`] directly from a calibrated [`DeviceProfile`].
    pub fn from_profile(
        node_name: impl Into<String>,
        profile: &DeviceProfile,
        allocatable_bytes: u64,
        has_usb4_rdma: bool,
        has_usb4_ip: bool,
        usb4_link_gbps: f64,
    ) -> Self {
        Self {
            node_name: node_name.into(),
            device_name: profile.name.clone(),
            backend: profile.backend_name.clone(),
            family: format!("{:?}", profile.family),
            allocatable_bytes,
            bandwidth_gbs: profile.effective_bandwidth_gbs(),
            compute_tflops: profile.effective_tflops_fp16(),
            has_usb4_rdma,
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            has_usb4_ip,
            usb4_link_gbps,
            usb4_addrs: Vec::new(),
        }
    }
}

/// Optional measured cluster interconnect metrics used to refine TP vs PP and stage timing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClusterLinkMetrics {
    pub bw_gbs: f64,
    pub rtt_us: f64,
    pub is_rdma: bool,
}

impl ClusterLinkMetrics {
    /// Derive [`ClusterLinkMetrics`] from persisted v2 [`RdmaLinkCalibration`] when available.
    pub fn from_calibration(cal: &RdmaLinkCalibration) -> Option<Self> {
        let bw = cal
            .measured_bw_gbs
            .or(cal.measured_allreduce_bw_gbs)
            .filter(|v| v.is_finite() && *v > 0.0)?;
        let rtt = cal.measured_rtt_us.filter(|v| v.is_finite() && *v >= 0.0)?;
        let is_rdma = cal
            .transport
            .as_deref()
            .is_some_and(|t| t.to_ascii_lowercase().contains("rdma"));
        Some(Self {
            bw_gbs: bw,
            rtt_us: rtt,
            is_rdma,
        })
    }
}

/// Strategy for distributing model layers across heterogeneous nodes in Pipeline Parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HeteroPolicy {
    /// Balance memory bandwidth (~95%) and log-scaled compute TFLOPS (~5%) within RAM limits.
    #[default]
    Balanced,
    /// Allocate layers strictly proportional to each node's allocatable memory headroom.
    Memory,
    /// Maximize steady-state decode tok/s by weighting layers proportional to memory bandwidth.
    Bandwidth,
}

impl HeteroPolicy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "balanced" | "auto" | "default" => Ok(Self::Balanced),
            "memory" | "mem" | "ram" => Ok(Self::Memory),
            "bandwidth" | "bw" | "speed" => Ok(Self::Bandwidth),
            other => Err(DistError::InvalidArg(format!(
                "unknown hetero-policy '{other}' (expected balanced, memory, or bandwidth)"
            ))),
        }
    }
}

/// Compact structural memory estimate for automatic heterogeneous pipeline stage sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelMemoryEstimate {
    pub n_layers: usize,
    pub embed_bytes: u64,
    pub lm_head_bytes: u64,
    pub per_layer_weight_bytes: u64,
    pub kv_bytes_per_layer: u64,
    /// Tail shared-KV layers (e.g. Gemma 4 `n_kv_shared_layers`) that should stay co-located
    /// with their donor KV layer on the final stage.
    pub locked_tail_layers: usize,
}

/// Result of heterogeneous pipeline placement across cluster ranks `0..world_size`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerSplitPlan {
    pub counts: Vec<usize>,
    pub est_stage_bytes: Vec<u64>,
    pub est_stage_decode_ms: Vec<f64>,
    pub bottleneck_rank: usize,
    pub est_cluster_tok_s: f64,
}

/// Choose between homogeneous RDMA `TensorParallel` and heterogeneous `PipelineParallel`
/// based on discovered node memory, realized bandwidth, and interconnect transport.
///
/// Kernel-bypass `usb4-rdma` benefits from automatic `TensorParallel`, whereas TCP/IP
/// `usb4-ip` (`Windows <-> macOS`) incurs GPU readback + TCP RTT across `2 * n_layers`
/// AllReduces per token, making `PipelineParallel` (and 2-micro-batch overlapped `PP`)
/// 1.6x-4.0x faster as the `--dist-mode auto` default (`--dist-mode tp` remains available).
pub fn recommend_parallel_mode(nodes: &[NodeCapability], total_model_bytes: u64) -> ParallelMode {
    recommend_parallel_mode_with_link(nodes, total_model_bytes, None)
}

/// Choose between `TensorParallel` and heterogeneous `PipelineParallel` using both node
/// capabilities and optional calibrated interconnect RTT/BW metrics (`RdmaLinkCalibration`).
pub fn recommend_parallel_mode_with_link(
    nodes: &[NodeCapability],
    total_model_bytes: u64,
    link: Option<&ClusterLinkMetrics>,
) -> ParallelMode {
    let ws = nodes.len();
    if ws <= 1 {
        return ParallelMode::None;
    }
    let min_bw = nodes
        .iter()
        .map(|n| n.bandwidth_gbs.max(1.0))
        .fold(f64::INFINITY, f64::min);
    let max_bw = nodes
        .iter()
        .map(|n| n.bandwidth_gbs.max(1.0))
        .fold(0.0f64, f64::max);
    let min_mem = nodes.iter().map(|n| n.allocatable_bytes).min().unwrap_or(0);
    let bw_ratio = max_bw / min_bw.max(1.0);
    let all_rdma = nodes.iter().all(|n| n.has_usb4_rdma);
    let per_rank_bytes = total_model_bytes.div_ceil(ws as u64);
    let per_rank_fit = (min_mem as f64) >= (per_rank_bytes as f64) * 1.15;

    let low_latency_link = match link {
        Some(m) => m.rtt_us <= 30.0 && m.bw_gbs >= 1.5,
        None => all_rdma,
    };

    if low_latency_link && ws <= 4 && bw_ratio <= 1.35 && per_rank_fit {
        ParallelMode::TensorParallel
    } else {
        ParallelMode::PipelineParallel
    }
}

/// Partition `model.n_layers` across `nodes` so every rank fits within its `allocatable_bytes`
/// (accounting for embedding on rank 0, LM head on the last rank, KV cache per layer, and 5% scratch)
/// while weighting layer counts by `policy`.
pub fn compute_heterogeneous_layer_split(
    model: &ModelMemoryEstimate,
    nodes: &[NodeCapability],
    policy: HeteroPolicy,
) -> Result<LayerSplitPlan> {
    compute_heterogeneous_layer_split_with_link(model, nodes, policy, None)
}

/// Partition `model.n_layers` across `nodes` with optional calibrated interconnect latency
/// factored into the estimated end-to-end cluster decode throughput.
pub fn compute_heterogeneous_layer_split_with_link(
    model: &ModelMemoryEstimate,
    nodes: &[NodeCapability],
    policy: HeteroPolicy,
    link: Option<&ClusterLinkMetrics>,
) -> Result<LayerSplitPlan> {
    let ws = nodes.len();
    if ws == 0 {
        return Err(DistError::InvalidArg(
            "heterogeneous split requires at least 1 node".into(),
        ));
    }
    if model.n_layers < ws {
        return Err(DistError::Unsupported(format!(
            "cannot pipeline {} layers across {ws} nodes (need n_layers >= world_size)",
            model.n_layers
        )));
    }
    if ws == 1 {
        let stage_bytes = model
            .embed_bytes
            .saturating_add(model.lm_head_bytes)
            .saturating_add(
                (model.n_layers as u64)
                    .saturating_mul(model.per_layer_weight_bytes + model.kv_bytes_per_layer),
            );
        if stage_bytes > nodes[0].allocatable_bytes {
            return Err(DistError::Unsupported(format!(
                "single node needs {:.2} GiB but only has {:.2} GiB allocatable",
                stage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                nodes[0].allocatable_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )));
        }
        let bw = nodes[0].bandwidth_gbs.max(1.0);
        let ms = ((model.n_layers as u64).saturating_mul(model.per_layer_weight_bytes) as f64)
            / (bw * 1e6);
        let tok_s = if ms > 0.0 { 1000.0 / ms } else { 0.0 };
        return Ok(LayerSplitPlan {
            counts: vec![model.n_layers],
            est_stage_bytes: vec![stage_bytes],
            est_stage_decode_ms: vec![ms],
            bottleneck_rank: 0,
            est_cluster_tok_s: tok_s,
        });
    }

    let per_layer_total = model
        .per_layer_weight_bytes
        .saturating_add(model.kv_bytes_per_layer)
        .max(1);

    let mut fixed_bytes = vec![0u64; ws];
    fixed_bytes[0] = fixed_bytes[0].saturating_add(model.embed_bytes);
    fixed_bytes[ws - 1] = fixed_bytes[ws - 1].saturating_add(model.lm_head_bytes);

    let mut avail_for_layers = vec![0u64; ws];
    let mut max_layers = vec![0usize; ws];
    for r in 0..ws {
        // Reserve 5% headroom (capped to sane bounds) for ExecutionScratch & runtime buffers.
        let usable = ((nodes[r].allocatable_bytes as f64) * 0.95) as u64;
        avail_for_layers[r] = usable.saturating_sub(fixed_bytes[r]);
        max_layers[r] = (avail_for_layers[r] / per_layer_total) as usize;
    }

    let total_capacity: usize = max_layers.iter().sum();
    if total_capacity < model.n_layers {
        let req_gib = (model.embed_bytes as f64
            + model.lm_head_bytes as f64
            + (model.n_layers as f64) * (per_layer_total as f64))
            / (1024.0 * 1024.0 * 1024.0);
        let have_gib: f64 = nodes
            .iter()
            .map(|n| n.allocatable_bytes as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0 * 1024.0);
        return Err(DistError::Unsupported(format!(
            "cluster lacks memory for {} layers (fits at most {total_capacity} layers; need ~{req_gib:.2} GiB, cluster has {have_gib:.2} GiB allocatable)",
            model.n_layers
        )));
    }

    // Reserve minimum layers per stage: at least 1 per rank, plus co-located KV donor on last rank.
    let min_last = if model.locked_tail_layers == 0 {
        1
    } else {
        model.locked_tail_layers.saturating_add(1)
    };
    let mut min_layers = vec![1usize; ws];
    min_layers[ws - 1] = min_last;
    let min_total = min_layers
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    if model.locked_tail_layers > 0 && (min_total > model.n_layers || max_layers[ws - 1] < min_last)
    {
        return Err(DistError::Unsupported(format!(
            "cannot keep {} locked tail layer(s) + donor on final rank {} ({}) with {} total layers (min_required={min_total}, final_rank_capacity={})",
            model.locked_tail_layers,
            ws - 1,
            nodes[ws - 1].node_name,
            model.n_layers,
            max_layers[ws - 1]
        )));
    }
    for r in 0..ws {
        if max_layers[r] < min_layers[r] {
            return Err(DistError::Unsupported(format!(
                "rank {r} ({}) cannot hold minimum {} pipeline layer(s) ({:.2} GiB allocatable)",
                nodes[r].node_name,
                min_layers[r],
                nodes[r].allocatable_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )));
        }
    }

    let mut counts = min_layers.clone();
    let mut remaining = model.n_layers - counts.iter().sum::<usize>();

    let weights: Vec<f64> = (0..ws)
        .map(|r| match policy {
            HeteroPolicy::Memory => avail_for_layers[r].max(1) as f64,
            HeteroPolicy::Bandwidth => nodes[r].bandwidth_gbs.max(1.0),
            HeteroPolicy::Balanced => {
                let bw = nodes[r].bandwidth_gbs.max(1.0);
                let tf = nodes[r].compute_tflops.max(1.0);
                bw * (1.0 + 0.05 * tf.ln().max(0.0))
            }
        })
        .collect();

    // Water-fill proportional assignment respecting each rank's capacity ceiling.
    while remaining > 0 {
        let mut active_weight_sum = 0.0f64;
        for r in 0..ws {
            if counts[r] < max_layers[r] {
                active_weight_sum += weights[r];
            }
        }
        if active_weight_sum <= 0.0 {
            return Err(DistError::Unsupported(
                "no node headroom left during heterogeneous layer water-fill".into(),
            ));
        }

        let mut rems = Vec::with_capacity(ws);
        let mut added_round = 0usize;
        for r in 0..ws {
            let cap = max_layers[r].saturating_sub(counts[r]);
            if cap == 0 {
                rems.push((0.0f64, r));
                continue;
            }
            let exact = (remaining as f64) * (weights[r] / active_weight_sum);
            let floor_add = (exact.floor() as usize)
                .min(cap)
                .min(remaining - added_round);
            counts[r] += floor_add;
            added_round += floor_add;
            let frac = if counts[r] < max_layers[r] {
                exact - exact.floor()
            } else {
                -1.0
            };
            rems.push((frac, r));
        }
        remaining -= added_round;
        rems.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut progress = added_round > 0;
        for &(_, r) in &rems {
            if remaining == 0 {
                break;
            }
            if counts[r] < max_layers[r] {
                counts[r] += 1;
                remaining -= 1;
                progress = true;
            }
        }
        if !progress {
            return Err(DistError::Unsupported(
                "unable to place remaining layers within node memory limits".into(),
            ));
        }
    }

    let mut est_stage_bytes = Vec::with_capacity(ws);
    let mut est_stage_decode_ms = Vec::with_capacity(ws);
    let mut bottleneck_rank = 0usize;
    let mut max_stage_ms = 0.0f64;
    let mut sum_stage_ms = 0.0f64;

    for r in 0..ws {
        let bytes =
            fixed_bytes[r].saturating_add((counts[r] as u64).saturating_mul(per_layer_total));
        let active_bytes = fixed_bytes[r]
            .saturating_add((counts[r] as u64).saturating_mul(model.per_layer_weight_bytes));
        let bw = nodes[r].bandwidth_gbs.max(1.0);
        let stage_ms = (active_bytes as f64) / (bw * 1e6);
        if stage_ms >= max_stage_ms {
            max_stage_ms = stage_ms;
            bottleneck_rank = r;
        }
        sum_stage_ms += stage_ms;
        est_stage_bytes.push(bytes);
        est_stage_decode_ms.push(stage_ms);
    }

    // For micro-batched / lockstep serial decode (batch=1), latency per token ~ sum of stages + hop RTT.
    let hop_latency_ms = link.map_or(0.0, |m| {
        ((ws.saturating_sub(1)) as f64) * (m.rtt_us / 1000.0)
    });
    let total_ms = sum_stage_ms + hop_latency_ms;
    let est_cluster_tok_s = if total_ms > 0.0 {
        1000.0 / total_ms
    } else {
        0.0
    };

    Ok(LayerSplitPlan {
        counts,
        est_stage_bytes,
        est_stage_decode_ms,
        bottleneck_rank,
        est_cluster_tok_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    fn mac01() -> NodeCapability {
        NodeCapability {
            node_name: "mac01".into(),
            device_name: "Apple M4".into(),
            backend: "metal".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 18 * GIB,
            bandwidth_gbs: 100.8,
            compute_tflops: 9.2,
            has_usb4_rdma: false,
            os: "macos".into(),
            arch: "aarch64".into(),
            has_usb4_ip: true,
            usb4_link_gbps: 40.0,
            usb4_addrs: vec!["169.254.127.187:40000".into()],
        }
    }

    fn win01() -> NodeCapability {
        NodeCapability {
            node_name: "win01".into(),
            device_name: "Adreno X2-90".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 28 * GIB,
            bandwidth_gbs: 118.6,
            compute_tflops: 12.0,
            has_usb4_rdma: false,
            os: "windows".into(),
            arch: "aarch64".into(),
            has_usb4_ip: true,
            usb4_link_gbps: 20.0,
            usb4_addrs: vec!["169.254.126.174:40000".into()],
        }
    }

    fn qwen3_4b() -> ModelMemoryEstimate {
        ModelMemoryEstimate {
            n_layers: 36,
            embed_bytes: GIB,
            lm_head_bytes: GIB,
            per_layer_weight_bytes: (0.11 * GIB as f64) as u64,
            kv_bytes_per_layer: 4 * MIB,
            locked_tail_layers: 0,
        }
    }

    fn gemma4_31b() -> ModelMemoryEstimate {
        ModelMemoryEstimate {
            n_layers: 60,
            embed_bytes: (1.5 * GIB as f64) as u64,
            lm_head_bytes: (1.5 * GIB as f64) as u64,
            per_layer_weight_bytes: (0.45 * GIB as f64) as u64,
            kv_bytes_per_layer: 32 * MIB,
            locked_tail_layers: 4,
        }
    }

    #[test]
    fn pp2_selected_for_mac_win_usb4_ip_with_and_without_link_metrics() {
        let mac = mac01();
        let win = win01();
        let measured = ClusterLinkMetrics {
            bw_gbs: 0.89,
            rtt_us: 134.0,
            is_rdma: false,
        };
        for nodes in [vec![mac.clone(), win.clone()], vec![win, mac]] {
            for bytes in [4 * GIB, 12 * GIB] {
                assert_eq!(
                    recommend_parallel_mode(&nodes, bytes),
                    ParallelMode::PipelineParallel
                );
                assert_eq!(
                    recommend_parallel_mode_with_link(&nodes, bytes, Some(&measured)),
                    ParallelMode::PipelineParallel
                );
            }
            // Kernel-bypass RDMA calibration with low RTT on the same pair can still use TP.
            let fast_rdma = ClusterLinkMetrics {
                bw_gbs: 4.0,
                rtt_us: 12.0,
                is_rdma: true,
            };
            assert_eq!(
                recommend_parallel_mode_with_link(&nodes, 4 * GIB, Some(&fast_rdma)),
                ParallelMode::TensorParallel
            );
        }
    }

    #[test]
    fn asymmetric_splits_fit_memory_sum_layers_and_favor_win01() {
        let mac = mac01();
        let win = win01();
        for model in [qwen3_4b(), gemma4_31b()] {
            for policy in [
                HeteroPolicy::Balanced,
                HeteroPolicy::Memory,
                HeteroPolicy::Bandwidth,
            ] {
                for nodes in [
                    vec![mac.clone(), win.clone()],
                    vec![win.clone(), mac.clone()],
                ] {
                    let plan = compute_heterogeneous_layer_split(&model, &nodes, policy)
                        .unwrap_or_else(|e| panic!("{policy:?} failed: {e}"));
                    assert_eq!(plan.counts.len(), 2);
                    assert_eq!(plan.counts.iter().sum::<usize>(), model.n_layers);
                    for (r, &bytes) in plan.est_stage_bytes.iter().enumerate() {
                        assert!(
                            bytes <= nodes[r].allocatable_bytes,
                            "{policy:?} rank {r} used {bytes} > {}",
                            nodes[r].allocatable_bytes
                        );
                    }
                    let win_idx = nodes.iter().position(|n| n.node_name == "win01").unwrap();
                    let mac_idx = nodes.iter().position(|n| n.node_name == "mac01").unwrap();
                    assert!(
                        plan.counts[win_idx] >= plan.counts[mac_idx],
                        "{policy:?} win={} mac={}",
                        plan.counts[win_idx],
                        plan.counts[mac_idx]
                    );
                    if model.locked_tail_layers > 0 {
                        let last = *plan.counts.last().unwrap();
                        assert!(
                            last > model.locked_tail_layers,
                            "{policy:?} tail stage {last} lost locked KV donor"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn single_cut_hop_latency_lowers_est_cluster_tok_s() {
        let nodes = vec![mac01(), win01()];
        let model = qwen3_4b();
        let plan_local = compute_heterogeneous_layer_split_with_link(
            &model,
            &nodes,
            HeteroPolicy::Balanced,
            None,
        )
        .unwrap();
        let link = ClusterLinkMetrics {
            bw_gbs: 0.89,
            rtt_us: 134.0,
            is_rdma: false,
        };
        let plan_usb4 = compute_heterogeneous_layer_split_with_link(
            &model,
            &nodes,
            HeteroPolicy::Balanced,
            Some(&link),
        )
        .unwrap();
        assert_eq!(plan_local.counts, plan_usb4.counts);
        assert_eq!(plan_local.est_stage_bytes, plan_usb4.est_stage_bytes);
        let sum_stage_ms: f64 = plan_local.est_stage_decode_ms.iter().sum();
        // ws=2 has exactly one inter-stage cut => one 134 us RTT per token.
        let expected_tok_s = 1000.0 / (sum_stage_ms + 0.134);
        assert!((plan_usb4.est_cluster_tok_s - expected_tok_s).abs() < 1e-9);
        assert!(plan_usb4.est_cluster_tok_s < plan_local.est_cluster_tok_s);
    }

    #[test]
    fn locked_tail_layers_enforces_feasibility() {
        let nodes = vec![mac01(), win01()];
        let feasible = ModelMemoryEstimate {
            n_layers: 6,
            embed_bytes: 128 * MIB,
            lm_head_bytes: 128 * MIB,
            per_layer_weight_bytes: (0.11 * GIB as f64) as u64,
            kv_bytes_per_layer: 4 * MIB,
            locked_tail_layers: 4,
        };
        let plan =
            compute_heterogeneous_layer_split(&feasible, &nodes, HeteroPolicy::Balanced).unwrap();
        assert_eq!(plan.counts, vec![1, 5]);
        assert!(plan.counts[1] > feasible.locked_tail_layers);

        for locked in [5usize, 6, usize::MAX] {
            let infeasible = ModelMemoryEstimate {
                n_layers: 6,
                embed_bytes: 128 * MIB,
                lm_head_bytes: 128 * MIB,
                per_layer_weight_bytes: (0.11 * GIB as f64) as u64,
                kv_bytes_per_layer: 4 * MIB,
                locked_tail_layers: locked,
            };
            assert!(
                compute_heterogeneous_layer_split(&infeasible, &nodes, HeteroPolicy::Balanced)
                    .is_err(),
                "expected infeasible locked_tail_layers={locked} to error"
            );
        }
    }
}
