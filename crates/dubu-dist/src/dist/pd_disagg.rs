//! Hybrid Mooncake 1P:1D USB4 disaggregation and elastic role-flip control plane.
//!
//! Pure Rust (zero `unsafe`) scheduler/controller modeling a hybrid prefill/decode
//! pool over USB4-RDMA/USB4-IP links:
//! - hybrid state transfer accounting for both paged KV cache and GDN/linear-attention
//!   recurrent state bytes over measured link bandwidth + latency RTT with 64 KiB chunks;
//! - per-node roles (`Prefill`, `Decode`, `Hybrid`) with hysteresis- and
//!   cooldown-guarded role flips;
//! - admission/routing with prefix-cache affinity and explicit backpressure errors.

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::time::Duration;

/// Measured USB4STREAM/RDMA reference bandwidth (GB/s).
pub const USB4_STREAM_BANDWIDTH_GBPS: f64 = 1.95;
/// Measured USB4STREAM/RDMA reference one-way completion latency budget (us RTT).
pub const USB4_STREAM_RTT_US: f64 = 45.0;
/// Low end of measured USB4-IP bandwidth (GB/s).
pub const USB4_IP_MIN_BANDWIDTH_GBPS: f64 = 0.92;
/// High end of measured USB4-IP bandwidth (GB/s).
pub const USB4_IP_MAX_BANDWIDTH_GBPS: f64 = 3.8;

/// Pipeline issue overhead per 64 KiB descriptor beyond wire time.
pub const CHUNK_PIPELINE_ISSUE_OVERHEAD_SECS: f64 = 1.0e-6;

/// Maximum hot-prefix entries retained per node; oldest entries are evicted FIFO.
pub const MAX_HOT_PREFIXES_PER_NODE: usize = 1024;

/// Control-plane error for disaggregation configuration, admission and role flips.
#[derive(Debug, Clone, PartialEq)]
pub enum PdDisaggError {
    InvalidConfig(String),
    InvalidArgument(String),
    UnknownNode(usize),
    Backpressure(String),
}

impl fmt::Display for PdDisaggError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid pd disaggregation config: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid pd disaggregation argument: {msg}"),
            Self::UnknownNode(idx) => write!(f, "unknown pd disaggregation node index {idx}"),
            Self::Backpressure(msg) => write!(f, "pd disaggregation backpressure: {msg}"),
        }
    }
}

impl std::error::Error for PdDisaggError {}

/// Element storage width for KV cache or recurrent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateDType {
    F16,
    Q8,
    Q4,
}

impl StateDType {
    /// Bytes occupied by `elements` values, rounded up for packed Q4.
    pub fn bytes_for_elements(self, elements: u64) -> Result<u64, PdDisaggError> {
        match self {
            Self::F16 => elements
                .checked_mul(2)
                .ok_or_else(|| PdDisaggError::InvalidArgument("state byte count overflow".into())),
            Self::Q8 => Ok(elements),
            Self::Q4 => Ok(elements.div_ceil(2)),
        }
    }
}

/// Transport kind for measured USB4 / Thunderbolt 5 / verbs RDMA link profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkTransport {
    Usb4Stream,
    Usb4Ip,
    Usb4v2_80G,
    Tb5Asymmetric,
    VerbsRdma,
}

/// Measured USB4 link profile used to estimate hybrid state transfer time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkProfile {
    pub transport: LinkTransport,
    pub bandwidth_bytes_per_sec: f64,
    pub latency_rtt_secs: f64,
}

impl LinkProfile {
    pub fn new(
        transport: LinkTransport,
        bandwidth_bytes_per_sec: f64,
        latency_rtt_secs: f64,
    ) -> Result<Self, PdDisaggError> {
        let link = Self {
            transport,
            bandwidth_bytes_per_sec,
            latency_rtt_secs,
        };
        link.validate()?;
        Ok(link)
    }

    /// Reference USB4STREAM/RDMA profile: 1.95 GB/s, 45 us RTT.
    pub fn usb4_stream() -> Self {
        Self {
            transport: LinkTransport::Usb4Stream,
            bandwidth_bytes_per_sec: USB4_STREAM_BANDWIDTH_GBPS * 1e9,
            latency_rtt_secs: USB4_STREAM_RTT_US * 1e-6,
        }
    }

    /// Measured USB4-IP profile from a GB/s bandwidth measurement and us RTT.
    pub fn usb4_ip(bandwidth_gbps: f64, latency_rtt_us: f64) -> Result<Self, PdDisaggError> {
        if !(USB4_IP_MIN_BANDWIDTH_GBPS..=USB4_IP_MAX_BANDWIDTH_GBPS).contains(&bandwidth_gbps) {
            return Err(PdDisaggError::InvalidArgument(format!(
                "USB4-IP measured bandwidth {bandwidth_gbps} GB/s outside measured range {USB4_IP_MIN_BANDWIDTH_GBPS}..={USB4_IP_MAX_BANDWIDTH_GBPS}"
            )));
        }
        Self::new(
            LinkTransport::Usb4Ip,
            bandwidth_gbps * 1e9,
            latency_rtt_us * 1e-6,
        )
    }

    /// USB4v2 symmetric 80 Gbps link profile (85% protocol efficiency).
    pub fn usb4_v2_80g(latency_rtt_us: f64) -> Result<Self, PdDisaggError> {
        Self::new(LinkTransport::Usb4v2_80G, 8.5e9, latency_rtt_us * 1e-6)
    }

    /// Thunderbolt 5 asymmetric link profile (uses TX direction for prefill -> decode).
    pub fn tb5_asymmetric(tx_gbps: f64, latency_rtt_us: f64) -> Result<Self, PdDisaggError> {
        let eff_bps = (tx_gbps * 1e9 / 8.0) * 0.85;
        Self::new(LinkTransport::Tb5Asymmetric, eff_bps, latency_rtt_us * 1e-6)
    }

    /// Native RoCEv2 / InfiniBand / Apple TB5 `ibv_*` verbs link profile.
    pub fn verbs_rdma(tx_gbps: f64, latency_rtt_us: f64) -> Result<Self, PdDisaggError> {
        let eff_bps = (tx_gbps * 1e9 / 8.0) * 0.85;
        Self::new(LinkTransport::VerbsRdma, eff_bps, latency_rtt_us * 1e-6)
    }

    pub fn validate(&self) -> Result<(), PdDisaggError> {
        if !self.bandwidth_bytes_per_sec.is_finite() || self.bandwidth_bytes_per_sec <= 0.0 {
            return Err(PdDisaggError::InvalidArgument(format!(
                "invalid link bandwidth {} B/s",
                self.bandwidth_bytes_per_sec
            )));
        }
        if !self.latency_rtt_secs.is_finite() || self.latency_rtt_secs < 0.0 {
            return Err(PdDisaggError::InvalidArgument(format!(
                "invalid link latency {} s",
                self.latency_rtt_secs
            )));
        }
        Ok(())
    }
}

/// Model geometry needed to size a hybrid KV + GDN/linear-attention state transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridModelGeometry {
    /// Context length whose paged KV cache is transferred (e.g. 32768).
    pub context_tokens: u32,
    /// Number of full-attention layers with paged KV cache.
    pub kv_layers: u32,
    /// KV head count.
    pub kv_heads: u32,
    /// Per-KV-head head dimension.
    pub kv_head_dim: u32,
    /// KV cache storage dtype.
    pub kv_dtype: StateDType,
    /// Number of GDN/linear-attention recurrent layers.
    pub linear_layers: u32,
    /// Recurrent value/key heads (e.g. `ssm_v_heads`).
    pub linear_heads: u32,
    /// Per-linear-head value/head dim (`ssm_d_v`).
    pub linear_head_dim: u32,
    /// Recurrent state dim (`ssm_d_k`).
    pub linear_state_dim: u32,
    /// Recurrent state storage dtype.
    pub linear_dtype: StateDType,
}

impl HybridModelGeometry {
    /// Reference Qwen4-style 32K hybrid geometry: 8 paged-KV layers + 24 GDN layers.
    pub fn qwen4_32k_reference() -> Self {
        Self {
            context_tokens: 32_768,
            kv_layers: 8,
            kv_heads: 4,
            kv_head_dim: 128,
            kv_dtype: StateDType::F16,
            linear_layers: 24,
            linear_heads: 32,
            linear_head_dim: 128,
            linear_state_dim: 128,
            linear_dtype: StateDType::F16,
        }
    }

    /// Exact paged KV cache bytes: `context * layers * 2(K/V) * heads * head_dim * dtype`.
    pub fn kv_bytes(&self) -> Result<u64, PdDisaggError> {
        let elements = u64::from(self.context_tokens)
            .checked_mul(u64::from(self.kv_layers))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(u64::from(self.kv_heads)))
            .and_then(|v| v.checked_mul(u64::from(self.kv_head_dim)))
            .ok_or_else(|| PdDisaggError::InvalidArgument("KV state element overflow".into()))?;
        self.kv_dtype.bytes_for_elements(elements)
    }

    /// Exact GDN/linear-attention recurrent state bytes:
    /// `layers * heads * head_dim * state_dim * dtype_bytes`.
    pub fn gdn_bytes(&self) -> Result<u64, PdDisaggError> {
        let elements = u64::from(self.linear_layers)
            .checked_mul(u64::from(self.linear_heads))
            .and_then(|v| v.checked_mul(u64::from(self.linear_head_dim)))
            .and_then(|v| v.checked_mul(u64::from(self.linear_state_dim)))
            .ok_or_else(|| {
                PdDisaggError::InvalidArgument("GDN recurrent state element overflow".into())
            })?;
        self.linear_dtype.bytes_for_elements(elements)
    }

    /// Both KV and GDN recurrent state byte sizes.
    pub fn state_bytes(&self) -> Result<(u64, u64), PdDisaggError> {
        Ok((self.kv_bytes()?, self.gdn_bytes()?))
    }
}

/// Transfer descriptor for a hybrid KV + GDN/linear-attention state migration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridStateTransfer {
    pub link: LinkProfile,
    pub kv_bytes: u64,
    pub gdn_bytes: u64,
    pub total_bytes: u64,
    pub chunk_bytes: usize,
    pub chunk_count: u64,
    pub estimated_transfer_secs: f64,
}

impl HybridStateTransfer {
    /// Fixed chunk granularity for the pipelined state transfer.
    pub const CHUNK_BYTES: usize = 64 * 1024;

    pub fn from_geometry(
        geometry: HybridModelGeometry,
        link: LinkProfile,
    ) -> Result<Self, PdDisaggError> {
        let (kv_bytes, gdn_bytes) = geometry.state_bytes()?;
        Self::from_state_bytes(kv_bytes, gdn_bytes, link)
    }

    pub fn from_state_bytes(
        kv_bytes: u64,
        gdn_bytes: u64,
        link: LinkProfile,
    ) -> Result<Self, PdDisaggError> {
        link.validate()?;
        let total_bytes = kv_bytes
            .checked_add(gdn_bytes)
            .ok_or_else(|| PdDisaggError::InvalidArgument("hybrid state byte overflow".into()))?;
        let chunk_bytes = Self::CHUNK_BYTES;
        let chunk_count = total_bytes.div_ceil(chunk_bytes as u64);
        let estimated_transfer_secs = if total_bytes == 0 {
            0.0
        } else {
            let wire_secs = total_bytes as f64 / link.bandwidth_bytes_per_sec;
            let pipeline_issue_secs =
                chunk_count.saturating_sub(1) as f64 * CHUNK_PIPELINE_ISSUE_OVERHEAD_SECS;
            link.latency_rtt_secs + wire_secs + pipeline_issue_secs
        };
        Ok(Self {
            link,
            kv_bytes,
            gdn_bytes,
            total_bytes,
            chunk_bytes,
            chunk_count,
            estimated_transfer_secs,
        })
    }

    pub fn estimated_transfer_us(&self) -> f64 {
        self.estimated_transfer_secs * 1e6
    }

    pub fn estimated_transfer_ms(&self) -> f64 {
        self.estimated_transfer_secs * 1e3
    }
}

/// Role of a node in a hybrid prefill/decode pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PdRole {
    Prefill,
    Decode,
    Hybrid,
}

impl PdRole {
    pub const fn can_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::Hybrid)
    }

    pub const fn can_decode(self) -> bool {
        matches!(self, Self::Decode | Self::Hybrid)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Hybrid => "hybrid",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prefill" | "p" => Some(Self::Prefill),
            "decode" | "d" => Some(Self::Decode),
            "hybrid" | "h" | "both" => Some(Self::Hybrid),
            _ => None,
        }
    }
}

/// Static node specification used to build a [`PdPoolController`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdNodeSpec {
    pub id: String,
    pub role: PdRole,
    pub max_queue: u32,
    pub kv_headroom_bytes: u64,
    pub gdn_headroom_bytes: u64,
}

impl PdNodeSpec {
    pub fn new(
        id: impl Into<String>,
        role: PdRole,
        max_queue: u32,
        kv_headroom_bytes: u64,
        gdn_headroom_bytes: u64,
    ) -> Self {
        Self {
            id: id.into(),
            role,
            max_queue,
            kv_headroom_bytes,
            gdn_headroom_bytes,
        }
    }
}

/// Mutable telemetry for a pool node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PdNodeMetrics {
    pub queue_depth: u32,
    pub kv_headroom_bytes: u64,
    pub gdn_headroom_bytes: u64,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
}

/// Runtime node state tracked by [`PdPoolController`].
#[derive(Clone, Debug)]
pub struct PdNodeState {
    pub id: String,
    pub role: PdRole,
    pub queue_depth: u32,
    pub max_queue: u32,
    pub kv_headroom_bytes: u64,
    pub gdn_headroom_bytes: u64,
    /// KV bytes reserved by admitted requests since the last metrics refresh.
    pub pending_kv_bytes: u64,
    /// GDN bytes reserved by admitted requests since the last metrics refresh.
    pub pending_gdn_bytes: u64,
    /// Monotonic epoch incremented on each metrics refresh so stale completions cannot cross-subtract newer reservations.
    metrics_epoch: u64,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub hot_prefixes: BTreeSet<u64>,
    hot_prefix_order: VecDeque<u64>,
    pub last_role_change: Option<Duration>,
}

impl PdNodeState {
    fn can_admit(&self, role: PdRole, kv_bytes: u64, gdn_bytes: u64) -> bool {
        let stage_ok = match role {
            PdRole::Prefill => self.role.can_prefill(),
            PdRole::Decode => self.role.can_decode(),
            PdRole::Hybrid => self.role == PdRole::Hybrid,
        };
        let kv_available = self.kv_headroom_bytes.saturating_sub(self.pending_kv_bytes);
        let gdn_available = self
            .gdn_headroom_bytes
            .saturating_sub(self.pending_gdn_bytes);
        stage_ok
            && self.queue_depth < self.max_queue
            && kv_available >= kv_bytes
            && gdn_available >= gdn_bytes
    }

    fn queue_slack(&self) -> f64 {
        self.max_queue.saturating_sub(self.queue_depth) as f64 / self.max_queue.max(1) as f64
    }

    fn remember_hot_prefix(&mut self, hash: u64) {
        if self.hot_prefixes.contains(&hash) {
            if let Some(pos) = self.hot_prefix_order.iter().position(|&h| h == hash) {
                self.hot_prefix_order.remove(pos);
            }
            self.hot_prefix_order.push_back(hash);
            return;
        }
        while self.hot_prefixes.len() >= MAX_HOT_PREFIXES_PER_NODE {
            let Some(oldest) = self.hot_prefix_order.pop_front() else {
                break;
            };
            self.hot_prefixes.remove(&oldest);
        }
        self.hot_prefixes.insert(hash);
        self.hot_prefix_order.push_back(hash);
    }
}

/// Role-flip policy configuration.
#[derive(Clone, Copy, Debug)]
pub struct PdPoolConfig {
    /// Prefill queue high watermark. Flips trigger above `high_watermark + hysteresis`.
    pub prefill_queue_high_watermark: u32,
    /// Decode queue depth at or below which decode slack exists.
    pub decode_slack_watermark: u32,
    /// TTFT SLO in milliseconds.
    pub ttft_sla_ms: f64,
    /// TPOT SLO in milliseconds.
    pub tpot_sla_ms: f64,
    /// Hysteresis margin applied to queue and latency thresholds.
    pub hysteresis: u32,
    /// Latency hysteresis margin in milliseconds.
    pub latency_hysteresis_ms: f64,
    /// Minimum interval between role flips to prevent flapping.
    pub flip_cooldown: Duration,
    /// Minimum number of prefill-capable nodes to retain after a flip.
    pub min_prefill_nodes: usize,
    /// Minimum number of decode-capable nodes to retain after a flip.
    pub min_decode_nodes: usize,
}

impl Default for PdPoolConfig {
    fn default() -> Self {
        Self {
            prefill_queue_high_watermark: 4,
            decode_slack_watermark: 2,
            ttft_sla_ms: 400.0,
            tpot_sla_ms: 35.0,
            hysteresis: 1,
            latency_hysteresis_ms: 2.0,
            flip_cooldown: Duration::from_secs(5),
            min_prefill_nodes: 1,
            min_decode_nodes: 1,
        }
    }
}

impl PdPoolConfig {
    fn validate(&self) -> Result<(), PdDisaggError> {
        if self.prefill_queue_high_watermark == 0 {
            return Err(PdDisaggError::InvalidConfig(
                "prefill_queue_high_watermark must be > 0".into(),
            ));
        }
        if !self.ttft_sla_ms.is_finite() || self.ttft_sla_ms <= 0.0 {
            return Err(PdDisaggError::InvalidConfig(
                "ttft_sla_ms must be finite and > 0".into(),
            ));
        }
        if !self.tpot_sla_ms.is_finite() || self.tpot_sla_ms <= 0.0 {
            return Err(PdDisaggError::InvalidConfig(
                "tpot_sla_ms must be finite and > 0".into(),
            ));
        }
        if !self.latency_hysteresis_ms.is_finite() || self.latency_hysteresis_ms < 0.0 {
            return Err(PdDisaggError::InvalidConfig(
                "latency_hysteresis_ms must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Reason attached to an applied role flip.
#[derive(Clone, Debug, PartialEq)]
pub enum RoleFlipReason {
    PrefillQueueHighDecodeSlack {
        prefill_queue: u32,
        decode_queue: u32,
    },
    PrefillHealthyDecodeTpotOverSla {
        ttft_ms: f64,
        tpot_ms: f64,
    },
    EmptyPoolRecovery {
        to: PdRole,
    },
}

/// Applied elastic role flip.
#[derive(Clone, Debug, PartialEq)]
pub struct RoleFlip {
    pub node: usize,
    pub from: PdRole,
    pub to: PdRole,
    pub reason: RoleFlipReason,
    pub at: Duration,
}

/// Incoming request admission profile for disaggregated routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdRequestProfile {
    pub prefix_hash: Option<u64>,
    pub kv_bytes: u64,
    pub gdn_bytes: u64,
}

impl PdRequestProfile {
    pub fn new(prefix_hash: Option<u64>, kv_bytes: u64, gdn_bytes: u64) -> Self {
        Self {
            prefix_hash,
            kv_bytes,
            gdn_bytes,
        }
    }
}

/// Routing decision returned by [`PdPoolController::route_request`].
#[derive(Clone, Debug, PartialEq)]
pub struct RouteDecision {
    pub prefill_node: usize,
    pub decode_node: usize,
    pub prefill_prefix_hit: bool,
    pub decode_prefix_hit: bool,
    /// Disaggregated hybrid KV+GDN transfer plan; `None` when prefill/decode colocated.
    pub transfer_plan: Option<HybridStateTransfer>,
    /// KV bytes reserved against pending admission headroom.
    pub reserved_kv_bytes: u64,
    /// GDN bytes reserved against pending admission headroom.
    pub reserved_gdn_bytes: u64,
    /// Prefill node metrics epoch captured at admission time.
    pub prefill_metrics_epoch: u64,
    /// Decode node metrics epoch captured at admission time.
    pub decode_metrics_epoch: u64,
}

/// Hybrid prefill/decode pool controller with elastic role-flip scheduling.
#[derive(Clone, Debug)]
pub struct PdPoolController {
    nodes: Vec<PdNodeState>,
    config: PdPoolConfig,
    link: LinkProfile,
    last_flip_at: Option<Duration>,
}

impl PdPoolController {
    pub fn new(
        specs: Vec<PdNodeSpec>,
        config: PdPoolConfig,
        link: LinkProfile,
    ) -> Result<Self, PdDisaggError> {
        config.validate()?;
        link.validate()?;
        if specs.is_empty() {
            return Err(PdDisaggError::InvalidConfig(
                "pd pool must contain at least one node".into(),
            ));
        }
        let mut nodes = Vec::with_capacity(specs.len());
        for (idx, spec) in specs.into_iter().enumerate() {
            if spec.id.trim().is_empty() {
                return Err(PdDisaggError::InvalidConfig(format!(
                    "node {idx} has an empty id"
                )));
            }
            if spec.max_queue == 0 {
                return Err(PdDisaggError::InvalidConfig(format!(
                    "node {} max_queue must be > 0",
                    spec.id
                )));
            }
            if nodes.iter().any(|n: &PdNodeState| n.id == spec.id) {
                return Err(PdDisaggError::InvalidConfig(format!(
                    "duplicate node id {}",
                    spec.id
                )));
            }
            nodes.push(PdNodeState {
                id: spec.id,
                role: spec.role,
                queue_depth: 0,
                max_queue: spec.max_queue,
                kv_headroom_bytes: spec.kv_headroom_bytes,
                gdn_headroom_bytes: spec.gdn_headroom_bytes,
                pending_kv_bytes: 0,
                pending_gdn_bytes: 0,
                metrics_epoch: 0,
                ttft_ms: 0.0,
                tpot_ms: 0.0,
                hot_prefixes: BTreeSet::new(),
                hot_prefix_order: VecDeque::new(),
                last_role_change: None,
            });
        }
        Ok(Self {
            nodes,
            config,
            link,
            last_flip_at: None,
        })
    }

    pub fn nodes(&self) -> &[PdNodeState] {
        &self.nodes
    }

    pub fn config(&self) -> &PdPoolConfig {
        &self.config
    }

    pub fn link(&self) -> LinkProfile {
        self.link
    }

    pub fn update_node_metrics(
        &mut self,
        node: usize,
        metrics: PdNodeMetrics,
    ) -> Result<(), PdDisaggError> {
        if !metrics.ttft_ms.is_finite() || metrics.ttft_ms < 0.0 {
            return Err(PdDisaggError::InvalidArgument(format!(
                "invalid ttft_ms {}",
                metrics.ttft_ms
            )));
        }
        if !metrics.tpot_ms.is_finite() || metrics.tpot_ms < 0.0 {
            return Err(PdDisaggError::InvalidArgument(format!(
                "invalid tpot_ms {}",
                metrics.tpot_ms
            )));
        }
        let state = self
            .nodes
            .get_mut(node)
            .ok_or(PdDisaggError::UnknownNode(node))?;
        state.queue_depth = metrics.queue_depth.min(state.max_queue);
        state.kv_headroom_bytes = metrics.kv_headroom_bytes;
        state.gdn_headroom_bytes = metrics.gdn_headroom_bytes;
        // A fresh metrics snapshot supersedes pending admission reservations;
        // bumping metrics_epoch prevents late completions from prior epochs from
        // subtracting newer post-refresh reservations.
        state.pending_kv_bytes = 0;
        state.pending_gdn_bytes = 0;
        state.metrics_epoch = state.metrics_epoch.wrapping_add(1);
        state.ttft_ms = metrics.ttft_ms;
        state.tpot_ms = metrics.tpot_ms;
        Ok(())
    }

    pub fn mark_prefix_hot(&mut self, node: usize, prefix_hash: u64) -> Result<(), PdDisaggError> {
        let state = self
            .nodes
            .get_mut(node)
            .ok_or(PdDisaggError::UnknownNode(node))?;
        state.remember_hot_prefix(prefix_hash);
        Ok(())
    }

    /// Decide and apply at most one hysteresis/cooldown-guarded role flip at logical time `now`.
    pub fn evaluate_roles(&mut self, now: Duration) -> Vec<RoleFlip> {
        if let Some(last) = self.last_flip_at
            && now.saturating_sub(last) < self.config.flip_cooldown
        {
            return Vec::new();
        }

        let pool_size = self.nodes.len();
        let prefill_nodes: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.role.can_prefill().then_some(i))
            .collect();
        let decode_nodes: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| n.role.can_decode().then_some(i))
            .collect();
        let cooldown_ok = |node: &PdNodeState| {
            node.last_role_change
                .is_none_or(|changed| now.saturating_sub(changed) >= self.config.flip_cooldown)
        };
        // A multi-node pool must never starve either stage, even if the configured
        // minimum is zero.
        let effective_min_prefill = if pool_size >= 2 {
            self.config.min_prefill_nodes.max(1)
        } else {
            self.config.min_prefill_nodes
        };
        let effective_min_decode = if pool_size >= 2 {
            self.config.min_decode_nodes.max(1)
        } else {
            self.config.min_decode_nodes
        };

        if prefill_nodes.is_empty() || decode_nodes.is_empty() {
            if pool_size < 2 {
                return Vec::new();
            }
            // Recovery: if one stage starts empty, flip one node from the non-empty
            // pool while retaining the effective minimum there.
            let (source_nodes, source_role, target_role, remaining_min) = if decode_nodes.is_empty()
            {
                (
                    &prefill_nodes,
                    PdRole::Prefill,
                    PdRole::Decode,
                    effective_min_prefill,
                )
            } else {
                (
                    &decode_nodes,
                    PdRole::Decode,
                    PdRole::Prefill,
                    effective_min_decode,
                )
            };
            if source_nodes.len().saturating_sub(1) >= remaining_min {
                let candidate = source_nodes
                    .iter()
                    .copied()
                    .filter(|&i| self.nodes[i].role == source_role && cooldown_ok(&self.nodes[i]))
                    .min_by_key(|&i| (self.nodes[i].queue_depth, i));
                if let Some(idx) = candidate {
                    self.nodes[idx].role = target_role;
                    self.nodes[idx].last_role_change = Some(now);
                    self.last_flip_at = Some(now);
                    return vec![RoleFlip {
                        node: idx,
                        from: source_role,
                        to: target_role,
                        reason: RoleFlipReason::EmptyPoolRecovery { to: target_role },
                        at: now,
                    }];
                }
            }
            return Vec::new();
        }

        let max_prefill_queue = prefill_nodes
            .iter()
            .map(|&i| self.nodes[i].queue_depth)
            .max()
            .unwrap_or(0);
        let high_trigger = self
            .config
            .prefill_queue_high_watermark
            .saturating_add(self.config.hysteresis);
        let decode_slack_limit = self
            .config
            .decode_slack_watermark
            .saturating_sub(self.config.hysteresis);

        // Decode -> Prefill when prefill pressure exceeds high watermark + hysteresis and decode
        // has slack while retaining the minimum decode capability.
        if max_prefill_queue >= high_trigger {
            let candidate = decode_nodes
                .iter()
                .copied()
                .filter(|&i| {
                    let n = &self.nodes[i];
                    n.role == PdRole::Decode
                        && n.queue_depth <= decode_slack_limit
                        && n.tpot_ms <= self.config.tpot_sla_ms
                        && cooldown_ok(n)
                })
                .min_by_key(|&i| (self.nodes[i].queue_depth, i));
            if let Some(idx) = candidate {
                let remaining_decode = decode_nodes.len().saturating_sub(1);
                if remaining_decode >= effective_min_decode {
                    let from = self.nodes[idx].role;
                    let decode_queue = self.nodes[idx].queue_depth;
                    self.nodes[idx].role = PdRole::Prefill;
                    self.nodes[idx].last_role_change = Some(now);
                    self.last_flip_at = Some(now);
                    return vec![RoleFlip {
                        node: idx,
                        from,
                        to: PdRole::Prefill,
                        reason: RoleFlipReason::PrefillQueueHighDecodeSlack {
                            prefill_queue: max_prefill_queue,
                            decode_queue,
                        },
                        at: now,
                    }];
                }
            }
        }

        // Prefill -> Decode when prefill TTFT is healthy (with hysteresis) and decode TPOT is
        // over SLA (with hysteresis), while retaining the minimum prefill capability.
        let max_ttft = prefill_nodes
            .iter()
            .map(|&i| self.nodes[i].ttft_ms)
            .fold(0.0_f64, f64::max);
        let max_tpot = decode_nodes
            .iter()
            .map(|&i| self.nodes[i].tpot_ms)
            .fold(0.0_f64, f64::max);
        let ttft_threshold = self.config.ttft_sla_ms - self.config.latency_hysteresis_ms;
        let tpot_threshold = self.config.tpot_sla_ms + self.config.latency_hysteresis_ms;
        let ttft_healthy = max_ttft <= ttft_threshold;
        let tpot_over = max_tpot >= tpot_threshold;
        if ttft_healthy
            && tpot_over
            && max_prefill_queue <= self.config.prefill_queue_high_watermark
        {
            let candidate = prefill_nodes
                .iter()
                .copied()
                .filter(|&i| {
                    let n = &self.nodes[i];
                    n.role == PdRole::Prefill && cooldown_ok(n)
                })
                .min_by_key(|&i| (self.nodes[i].queue_depth, i));
            if let Some(idx) = candidate {
                let remaining_prefill = prefill_nodes.len().saturating_sub(1);
                if remaining_prefill >= effective_min_prefill {
                    let from = self.nodes[idx].role;
                    self.nodes[idx].role = PdRole::Decode;
                    self.nodes[idx].last_role_change = Some(now);
                    self.last_flip_at = Some(now);
                    return vec![RoleFlip {
                        node: idx,
                        from,
                        to: PdRole::Decode,
                        reason: RoleFlipReason::PrefillHealthyDecodeTpotOverSla {
                            ttft_ms: max_ttft,
                            tpot_ms: max_tpot,
                        },
                        at: now,
                    }];
                }
            }
        }

        Vec::new()
    }

    /// Admit and route a request to `(prefill_node, decode_node, transfer_plan)`.
    ///
    /// Reserves one queue slot on each selected node; call [`Self::complete_request`]
    /// when the request finishes to release slots and warm prefix affinity.
    pub fn route_request(
        &mut self,
        req: &PdRequestProfile,
    ) -> Result<RouteDecision, PdDisaggError> {
        let prefill_candidates: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                n.can_admit(PdRole::Prefill, req.kv_bytes, req.gdn_bytes)
                    .then_some(i)
            })
            .collect();
        if prefill_candidates.is_empty() {
            return Err(PdDisaggError::Backpressure(format!(
                "prefill pool saturated: {} node(s), kv={} B gdn={} B",
                self.nodes.len(),
                req.kv_bytes,
                req.gdn_bytes
            )));
        }
        let (prefill_node, prefill_prefix_hit) = self
            .select_candidate(&prefill_candidates, req)
            .ok_or_else(|| PdDisaggError::Backpressure("no prefill candidate".into()))?;

        let mut decode_candidates: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                n.can_admit(PdRole::Decode, req.kv_bytes, req.gdn_bytes)
                    .then_some(i)
            })
            .collect();
        if decode_candidates.is_empty() {
            return Err(PdDisaggError::Backpressure(format!(
                "decode pool saturated: {} node(s), kv={} B gdn={} B",
                self.nodes.len(),
                req.kv_bytes,
                req.gdn_bytes
            )));
        }
        // Prefer a distinct decode node for 1P:1D disaggregation; fall back to
        // colocation only when no other admissible decode replica exists.
        if decode_candidates.len() > 1 {
            decode_candidates.retain(|&i| i != prefill_node);
        }
        let (decode_node, decode_prefix_hit) = self
            .select_candidate(&decode_candidates, req)
            .ok_or_else(|| PdDisaggError::Backpressure("no decode candidate".into()))?;

        let transfer_plan = if prefill_node == decode_node {
            None
        } else {
            Some(HybridStateTransfer::from_state_bytes(
                req.kv_bytes,
                req.gdn_bytes,
                self.link,
            )?)
        };

        let prefill_metrics_epoch = self.nodes[prefill_node].metrics_epoch;
        let decode_metrics_epoch = self.nodes[decode_node].metrics_epoch;
        self.nodes[prefill_node].queue_depth =
            self.nodes[prefill_node].queue_depth.saturating_add(1);
        self.nodes[prefill_node].pending_kv_bytes = self.nodes[prefill_node]
            .pending_kv_bytes
            .saturating_add(req.kv_bytes);
        self.nodes[prefill_node].pending_gdn_bytes = self.nodes[prefill_node]
            .pending_gdn_bytes
            .saturating_add(req.gdn_bytes);
        if decode_node != prefill_node {
            self.nodes[decode_node].queue_depth =
                self.nodes[decode_node].queue_depth.saturating_add(1);
            self.nodes[decode_node].pending_kv_bytes = self.nodes[decode_node]
                .pending_kv_bytes
                .saturating_add(req.kv_bytes);
            self.nodes[decode_node].pending_gdn_bytes = self.nodes[decode_node]
                .pending_gdn_bytes
                .saturating_add(req.gdn_bytes);
        }
        Ok(RouteDecision {
            prefill_node,
            decode_node,
            prefill_prefix_hit,
            decode_prefix_hit,
            transfer_plan,
            reserved_kv_bytes: req.kv_bytes,
            reserved_gdn_bytes: req.gdn_bytes,
            prefill_metrics_epoch,
            decode_metrics_epoch,
        })
    }

    /// Release reserved queue slots/headroom and optionally record the request prefix as hot.
    pub fn complete_request(
        &mut self,
        decision: &RouteDecision,
        prefix_hash: Option<u64>,
    ) -> Result<(), PdDisaggError> {
        let prefill = self
            .nodes
            .get_mut(decision.prefill_node)
            .ok_or(PdDisaggError::UnknownNode(decision.prefill_node))?;
        prefill.queue_depth = prefill.queue_depth.saturating_sub(1);
        if prefill.metrics_epoch == decision.prefill_metrics_epoch {
            prefill.pending_kv_bytes = prefill
                .pending_kv_bytes
                .saturating_sub(decision.reserved_kv_bytes);
            prefill.pending_gdn_bytes = prefill
                .pending_gdn_bytes
                .saturating_sub(decision.reserved_gdn_bytes);
        }
        if let Some(hash) = prefix_hash {
            prefill.remember_hot_prefix(hash);
        }
        if decision.decode_node != decision.prefill_node {
            let decode = self
                .nodes
                .get_mut(decision.decode_node)
                .ok_or(PdDisaggError::UnknownNode(decision.decode_node))?;
            decode.queue_depth = decode.queue_depth.saturating_sub(1);
            if decode.metrics_epoch == decision.decode_metrics_epoch {
                decode.pending_kv_bytes = decode
                    .pending_kv_bytes
                    .saturating_sub(decision.reserved_kv_bytes);
                decode.pending_gdn_bytes = decode
                    .pending_gdn_bytes
                    .saturating_sub(decision.reserved_gdn_bytes);
            }
            if let Some(hash) = prefix_hash {
                decode.remember_hot_prefix(hash);
            }
        }
        Ok(())
    }

    fn select_candidate(
        &self,
        candidates: &[usize],
        req: &PdRequestProfile,
    ) -> Option<(usize, bool)> {
        candidates
            .iter()
            .copied()
            .map(|idx| {
                let node = &self.nodes[idx];
                let prefix_hit = req
                    .prefix_hash
                    .is_some_and(|hash| node.hot_prefixes.contains(&hash));
                let headroom_ratio = if req.kv_bytes == 0 && req.gdn_bytes == 0 {
                    1.0
                } else {
                    let kv_ratio = if req.kv_bytes == 0 {
                        1.0
                    } else {
                        node.kv_headroom_bytes as f64 / req.kv_bytes as f64
                    };
                    let gdn_ratio = if req.gdn_bytes == 0 {
                        1.0
                    } else {
                        node.gdn_headroom_bytes as f64 / req.gdn_bytes as f64
                    };
                    kv_ratio.min(gdn_ratio).min(1.0)
                };
                let score = (if prefix_hit { 10.0 } else { 0.0 })
                    + 2.0 * node.queue_slack()
                    + headroom_ratio;
                (idx, prefix_hit, score)
            })
            .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.0.cmp(&a.0)))
            .map(|(idx, hit, _)| (idx, hit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_headroom_spec(id: &str, role: PdRole, max_queue: u32) -> PdNodeSpec {
        PdNodeSpec::new(
            id,
            role,
            max_queue,
            8 * 1024 * 1024 * 1024,
            512 * 1024 * 1024,
        )
    }

    #[test]
    fn exact_hybrid_kv_and_gdn_state_accounting_for_32k() {
        let geometry = HybridModelGeometry::qwen4_32k_reference();
        let kv_expected = 32_768u64 * 8 * 2 * 4 * 128 * 2;
        let gdn_expected = 24u64 * 32 * 128 * 128 * 2;
        assert_eq!(geometry.kv_bytes().unwrap(), kv_expected);
        assert_eq!(geometry.gdn_bytes().unwrap(), gdn_expected);
        assert_eq!(kv_expected, 536_870_912);
        assert_eq!(gdn_expected, 25_165_824);

        let stream = LinkProfile::usb4_stream();
        let plan = HybridStateTransfer::from_geometry(geometry, stream).unwrap();
        assert_eq!(plan.kv_bytes, kv_expected);
        assert_eq!(plan.gdn_bytes, gdn_expected);
        assert_eq!(plan.total_bytes, kv_expected + gdn_expected);
        assert_eq!(plan.chunk_bytes, 64 * 1024);
        assert_eq!(
            plan.chunk_count,
            plan.total_bytes.div_ceil(plan.chunk_bytes as u64)
        );
        let wire_secs = plan.total_bytes as f64 / stream.bandwidth_bytes_per_sec;
        let issue_secs = (plan.chunk_count - 1) as f64 * CHUNK_PIPELINE_ISSUE_OVERHEAD_SECS;
        let expected_secs = stream.latency_rtt_secs + wire_secs + issue_secs;
        assert!((plan.estimated_transfer_secs - expected_secs).abs() < 1e-12);
        assert!(plan.estimated_transfer_ms() > 200.0);
        assert!(plan.estimated_transfer_ms() < 400.0);

        // Q4 packing rounds elements up to whole bytes.
        let mut q4 = geometry;
        q4.kv_dtype = StateDType::Q4;
        q4.linear_dtype = StateDType::Q4;
        assert_eq!(q4.kv_bytes().unwrap(), kv_expected / 4);
        assert_eq!(q4.gdn_bytes().unwrap(), gdn_expected / 4);

        // USB4-IP measured profiles scale transfer time with bandwidth.
        let slow_ip = LinkProfile::usb4_ip(0.92, 60.0).unwrap();
        let fast_ip = LinkProfile::usb4_ip(3.8, 60.0).unwrap();
        let slow = HybridStateTransfer::from_geometry(geometry, slow_ip).unwrap();
        let fast = HybridStateTransfer::from_geometry(geometry, fast_ip).unwrap();
        assert!(slow.estimated_transfer_secs > fast.estimated_transfer_secs);
        assert!(LinkProfile::usb4_ip(0.5, 60.0).is_err());
        assert!(LinkProfile::usb4_ip(4.0, 60.0).is_err());

        // State transfer checks manual GDN formula explicitly.
        let manual =
            HybridStateTransfer::from_state_bytes(kv_expected, gdn_expected, stream).unwrap();
        assert_eq!(manual.total_bytes, plan.total_bytes);
        assert_eq!(manual.chunk_count, plan.chunk_count);
    }

    #[test]
    fn mock_1p1d_transfer_route_and_transfer_plan() {
        let geometry = HybridModelGeometry::qwen4_32k_reference();
        let (kv_bytes, gdn_bytes) = geometry.state_bytes().unwrap();
        let link = LinkProfile::usb4_stream();
        let config = PdPoolConfig::default();
        let mut ctl = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 4),
                full_headroom_spec("d0", PdRole::Decode, 4),
            ],
            config,
            link,
        )
        .unwrap();
        let req = PdRequestProfile::new(Some(0xA11CE), kv_bytes, gdn_bytes);
        let decision = ctl.route_request(&req).unwrap();
        assert_eq!(decision.prefill_node, 0);
        assert_eq!(decision.decode_node, 1);
        assert!(!decision.prefill_prefix_hit);
        assert!(!decision.decode_prefix_hit);
        let plan = decision
            .transfer_plan
            .expect("1P:1D must produce a transfer plan");
        assert_eq!(plan.kv_bytes, kv_bytes);
        assert_eq!(plan.gdn_bytes, gdn_bytes);
        assert_eq!(plan.total_bytes, kv_bytes + gdn_bytes);
        assert_eq!(plan.link, link);
        assert_eq!(ctl.nodes()[0].queue_depth, 1);
        assert_eq!(ctl.nodes()[1].queue_depth, 1);

        ctl.complete_request(&decision, Some(0xA11CE)).unwrap();
        assert_eq!(ctl.nodes()[0].queue_depth, 0);
        assert_eq!(ctl.nodes()[1].queue_depth, 0);
        assert!(ctl.nodes()[0].hot_prefixes.contains(&0xA11CE));
        assert!(ctl.nodes()[1].hot_prefixes.contains(&0xA11CE));
    }

    #[test]
    fn prefix_affinity_routes_to_hot_node_and_spills_when_saturated() {
        let link = LinkProfile::usb4_stream();
        let mut ctl = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 4),
                full_headroom_spec("p1", PdRole::Prefill, 4),
                full_headroom_spec("d0", PdRole::Decode, 4),
                full_headroom_spec("d1", PdRole::Decode, 4),
            ],
            PdPoolConfig::default(),
            link,
        )
        .unwrap();
        let req = PdRequestProfile::new(Some(77), 1024, 512);
        // Warm d1 while d0 is idle but cold.
        ctl.mark_prefix_hot(3, 77).unwrap();
        let d = ctl.route_request(&req).unwrap();
        assert_eq!(d.decode_node, 3, "hot prefix node must win affinity");
        assert!(d.decode_prefix_hit);
        assert!(!d.prefill_prefix_hit);
        ctl.complete_request(&d, Some(77)).unwrap();

        // Hot prefix on p1 should also beat cold p0.
        ctl.mark_prefix_hot(1, 88).unwrap();
        let req2 = PdRequestProfile::new(Some(88), 1024, 512);
        let d2 = ctl.route_request(&req2).unwrap();
        assert_eq!(d2.prefill_node, 1);
        assert!(d2.prefill_prefix_hit);
        ctl.complete_request(&d2, Some(88)).unwrap();

        // Saturate d1 by setting its queue at capacity; hot-prefix affinity must spill to d0.
        ctl.update_node_metrics(
            3,
            PdNodeMetrics {
                queue_depth: 4,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 100.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        let d3 = ctl.route_request(&req).unwrap();
        assert_ne!(d3.decode_node, 3, "saturated hot decode node must spill");
        assert_eq!(d3.decode_node, 2);
        assert!(!d3.decode_prefix_hit);
        ctl.complete_request(&d3, Some(77)).unwrap();
    }

    #[test]
    fn backpressure_rejects_overloaded_prefill_and_decode_pools() {
        let link = LinkProfile::usb4_stream();
        let req = PdRequestProfile::new(None, 1024, 512);

        // Prefill saturation: prefill capacity 1, decode capacity 2.
        let mut ctl = PdPoolController::new(
            vec![
                PdNodeSpec::new("p0", PdRole::Prefill, 1, 2048, 1024),
                PdNodeSpec::new("d0", PdRole::Decode, 2, 2048, 1024),
            ],
            PdPoolConfig::default(),
            link,
        )
        .unwrap();
        let d0 = ctl.route_request(&req).unwrap();
        assert_eq!(d0.prefill_node, 0);
        let err = ctl.route_request(&req).unwrap_err();
        assert!(matches!(err, PdDisaggError::Backpressure(_)));
        assert!(err.to_string().contains("prefill pool saturated"));
        ctl.complete_request(&d0, None).unwrap();

        // Decode saturation: prefill capacity 2, decode capacity 1.
        let mut ctl = PdPoolController::new(
            vec![
                PdNodeSpec::new("p0", PdRole::Prefill, 2, 2048, 1024),
                PdNodeSpec::new("d0", PdRole::Decode, 1, 2048, 1024),
            ],
            PdPoolConfig::default(),
            link,
        )
        .unwrap();
        let fill = ctl.route_request(&req).unwrap();
        assert_eq!(fill.decode_node, 1);
        let err2 = ctl.route_request(&req).unwrap_err();
        assert!(matches!(err2, PdDisaggError::Backpressure(_)));
        assert!(err2.to_string().contains("decode pool saturated"));
        ctl.complete_request(&fill, None).unwrap();

        // Headroom rejection: request larger than node KV/GDN headroom.
        let too_big = PdRequestProfile::new(None, 4096, 512);
        let err3 = ctl.route_request(&too_big).unwrap_err();
        assert!(matches!(err3, PdDisaggError::Backpressure(_)));
        assert!(err3.to_string().contains("prefill pool saturated"));
    }

    #[test]
    fn elastic_role_flip_hysteresis_and_cooldown_prevent_flapping() {
        let link = LinkProfile::usb4_stream();
        let config = PdPoolConfig {
            prefill_queue_high_watermark: 4,
            decode_slack_watermark: 2,
            ttft_sla_ms: 400.0,
            tpot_sla_ms: 35.0,
            hysteresis: 1,
            latency_hysteresis_ms: 2.0,
            flip_cooldown: Duration::from_secs(5),
            min_prefill_nodes: 1,
            min_decode_nodes: 1,
        };
        let mut ctl = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 8),
                full_headroom_spec("d0", PdRole::Decode, 8),
                full_headroom_spec("d1", PdRole::Decode, 8),
            ],
            config,
            link,
        )
        .unwrap();

        // Queue exactly at high watermark (4) must NOT trigger due to hysteresis (+1 -> 5).
        ctl.update_node_metrics(
            0,
            PdNodeMetrics {
                queue_depth: 4,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 120.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            1,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 100.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            2,
            PdNodeMetrics {
                queue_depth: 1,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 100.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        assert!(ctl.evaluate_roles(Duration::from_secs(0)).is_empty());

        // Decode -> Prefill at prefill queue 5 with decode slack on d0.
        ctl.update_node_metrics(
            0,
            PdNodeMetrics {
                queue_depth: 5,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 450.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        let flips = ctl.evaluate_roles(Duration::from_secs(0));
        assert_eq!(flips.len(), 1);
        assert_eq!(flips[0].node, 1);
        assert_eq!(flips[0].from, PdRole::Decode);
        assert_eq!(flips[0].to, PdRole::Prefill);
        assert!(matches!(
            flips[0].reason,
            RoleFlipReason::PrefillQueueHighDecodeSlack {
                prefill_queue: 5,
                decode_queue: 0
            }
        ));
        assert_eq!(ctl.nodes()[1].role, PdRole::Prefill);
        assert_eq!(ctl.nodes()[2].role, PdRole::Decode);

        // Immediately inside cooldown: even reverse-pressure signals must not flip.
        ctl.update_node_metrics(
            0,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 80.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            1,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 80.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            2,
            PdNodeMetrics {
                queue_depth: 7,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 90.0,
                tpot_ms: 60.0,
            },
        )
        .unwrap();
        assert!(
            ctl.evaluate_roles(Duration::from_secs(2)).is_empty(),
            "cooldown must block flapping inside window"
        );

        // After cooldown, Prefill -> Decode when TTFT healthy and TPOT > SLA + hysteresis.
        let flips = ctl.evaluate_roles(Duration::from_secs(5));
        assert_eq!(flips.len(), 1);
        assert_eq!(flips[0].from, PdRole::Prefill);
        assert_eq!(flips[0].to, PdRole::Decode);
        assert!(matches!(
            flips[0].reason,
            RoleFlipReason::PrefillHealthyDecodeTpotOverSla { .. }
        ));
        let decode_capable = ctl.nodes().iter().filter(|n| n.role.can_decode()).count();
        let prefill_capable = ctl.nodes().iter().filter(|n| n.role.can_prefill()).count();
        assert!(decode_capable >= 1);
        assert!(prefill_capable >= 1);

        // A third high-prefill-pressure tick still inside the new cooldown cannot flap back.
        let flipped_idx = flips[0].node;
        let prefill_idx = ctl
            .nodes()
            .iter()
            .enumerate()
            .find(|(_, n)| n.role == PdRole::Prefill)
            .map(|(i, _)| i)
            .unwrap();
        let decode_idx = ctl
            .nodes()
            .iter()
            .enumerate()
            .find(|(i, n)| *i != prefill_idx && *i != flipped_idx && n.role == PdRole::Decode)
            .map(|(i, _)| i)
            .unwrap();
        ctl.update_node_metrics(
            prefill_idx,
            PdNodeMetrics {
                queue_depth: 6,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 450.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            decode_idx,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 80.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        assert!(
            ctl.evaluate_roles(Duration::from_secs(6)).is_empty(),
            "post-flip cooldown must prevent immediate flapping"
        );
        // After the cooldown, pressure can flip again.
        assert_eq!(ctl.evaluate_roles(Duration::from_secs(10)).len(), 1);
    }

    #[test]
    fn role_flip_respects_min_prefill_and_decode_guards() {
        let link = LinkProfile::usb4_stream();
        let config = PdPoolConfig::default();
        let mut ctl = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 8),
                full_headroom_spec("d0", PdRole::Decode, 8),
            ],
            config,
            link,
        )
        .unwrap();
        ctl.update_node_metrics(
            0,
            PdNodeMetrics {
                queue_depth: 6,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 500.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            1,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 100.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        assert!(
            ctl.evaluate_roles(Duration::from_secs(0)).is_empty(),
            "must retain minimum decode node"
        );

        // Even with an explicit zero guard, a 2-node pool must retain both stages.
        let relaxed = PdPoolConfig {
            min_decode_nodes: 0,
            min_prefill_nodes: 0,
            ..PdPoolConfig::default()
        };
        let mut ctl = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 8),
                full_headroom_spec("d0", PdRole::Decode, 8),
            ],
            relaxed,
            link,
        )
        .unwrap();
        ctl.update_node_metrics(
            0,
            PdNodeMetrics {
                queue_depth: 6,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 500.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            1,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 100.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        assert!(
            ctl.evaluate_roles(Duration::from_secs(0)).is_empty(),
            "min floor must prevent decode starvation even when min_decode_nodes=0"
        );
        assert_eq!(
            ctl.nodes().iter().filter(|n| n.role.can_decode()).count(),
            1
        );
        assert_eq!(
            ctl.nodes().iter().filter(|n| n.role.can_prefill()).count(),
            1
        );

        // Reverse pressure must likewise not starve the prefill pool.
        ctl.update_node_metrics(
            0,
            PdNodeMetrics {
                queue_depth: 0,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 80.0,
                tpot_ms: 20.0,
            },
        )
        .unwrap();
        ctl.update_node_metrics(
            1,
            PdNodeMetrics {
                queue_depth: 7,
                kv_headroom_bytes: 1 << 30,
                gdn_headroom_bytes: 1 << 30,
                ttft_ms: 90.0,
                tpot_ms: 60.0,
            },
        )
        .unwrap();
        assert!(
            ctl.evaluate_roles(Duration::from_secs(0)).is_empty(),
            "min floor must prevent prefill starvation even when min_prefill_nodes=0"
        );
        assert_eq!(
            ctl.nodes().iter().filter(|n| n.role.can_prefill()).count(),
            1
        );

        // Recovery from an initially empty decode pool (both nodes prefill).
        let mut all_prefill = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 8),
                full_headroom_spec("p1", PdRole::Prefill, 8),
            ],
            relaxed,
            link,
        )
        .unwrap();
        let flips = all_prefill.evaluate_roles(Duration::from_secs(0));
        assert_eq!(flips.len(), 1);
        assert_eq!(flips[0].to, PdRole::Decode);
        assert_eq!(
            flips[0].reason,
            RoleFlipReason::EmptyPoolRecovery { to: PdRole::Decode }
        );
        assert!(all_prefill.nodes().iter().any(|n| n.role.can_decode()));
        assert!(all_prefill.nodes().iter().any(|n| n.role.can_prefill()));

        // Recovery from an initially empty prefill pool (both nodes decode).
        let mut all_decode = PdPoolController::new(
            vec![
                full_headroom_spec("d0", PdRole::Decode, 8),
                full_headroom_spec("d1", PdRole::Decode, 8),
            ],
            relaxed,
            link,
        )
        .unwrap();
        let flips = all_decode.evaluate_roles(Duration::from_secs(0));
        assert_eq!(flips.len(), 1);
        assert_eq!(flips[0].to, PdRole::Prefill);
        assert_eq!(
            flips[0].reason,
            RoleFlipReason::EmptyPoolRecovery {
                to: PdRole::Prefill
            }
        );
        assert!(all_decode.nodes().iter().any(|n| n.role.can_prefill()));
        assert!(all_decode.nodes().iter().any(|n| n.role.can_decode()));
    }

    #[test]
    fn admission_reservations_prevent_kv_gdn_overcommit_and_release_on_completion() {
        let link = LinkProfile::usb4_stream();
        let config = PdPoolConfig::default();

        // KV headroom overcommit across concurrent admissions.
        let mut ctl = PdPoolController::new(
            vec![
                PdNodeSpec::new("p0", PdRole::Prefill, 8, 1000, 1000),
                PdNodeSpec::new("d0", PdRole::Decode, 8, 1000, 1000),
            ],
            config,
            link,
        )
        .unwrap();
        let req = PdRequestProfile::new(None, 600, 100);
        let first = ctl.route_request(&req).unwrap();
        assert_eq!(ctl.nodes()[0].pending_kv_bytes, 600);
        assert_eq!(ctl.nodes()[1].pending_kv_bytes, 600);
        let err = ctl.route_request(&req).unwrap_err();
        assert!(matches!(err, PdDisaggError::Backpressure(_)));
        assert!(err.to_string().contains("prefill pool saturated"));
        ctl.complete_request(&first, None).unwrap();
        assert_eq!(ctl.nodes()[0].pending_kv_bytes, 0);
        assert_eq!(ctl.nodes()[1].pending_kv_bytes, 0);
        let second = ctl.route_request(&req).unwrap();
        ctl.complete_request(&second, None).unwrap();

        // GDN headroom overcommit even when KV headroom remains ample.
        let mut gdn_ctl = PdPoolController::new(
            vec![
                PdNodeSpec::new("p0", PdRole::Prefill, 8, 10_000, 500),
                PdNodeSpec::new("d0", PdRole::Decode, 8, 10_000, 500),
            ],
            config,
            link,
        )
        .unwrap();
        let req = PdRequestProfile::new(None, 100, 300);
        let first = gdn_ctl.route_request(&req).unwrap();
        let err = gdn_ctl.route_request(&req).unwrap_err();
        assert!(matches!(err, PdDisaggError::Backpressure(_)));
        assert!(err.to_string().contains("prefill pool saturated"));
        gdn_ctl.complete_request(&first, None).unwrap();
        let second = gdn_ctl.route_request(&req).unwrap();
        gdn_ctl.complete_request(&second, None).unwrap();

        // A metrics refresh replaces pending reservations with the fresh snapshot.
        let mut refresh_ctl = PdPoolController::new(
            vec![
                PdNodeSpec::new("p0", PdRole::Prefill, 8, 1000, 1000),
                PdNodeSpec::new("d0", PdRole::Decode, 8, 1000, 1000),
            ],
            config,
            link,
        )
        .unwrap();
        let held = refresh_ctl
            .route_request(&PdRequestProfile::new(None, 600, 100))
            .unwrap();
        assert!(
            refresh_ctl
                .route_request(&PdRequestProfile::new(None, 600, 100))
                .is_err()
        );
        refresh_ctl
            .update_node_metrics(
                0,
                PdNodeMetrics {
                    queue_depth: 1,
                    kv_headroom_bytes: 1000,
                    gdn_headroom_bytes: 1000,
                    ttft_ms: 10.0,
                    tpot_ms: 1.0,
                },
            )
            .unwrap();
        refresh_ctl
            .update_node_metrics(
                1,
                PdNodeMetrics {
                    queue_depth: 1,
                    kv_headroom_bytes: 1000,
                    gdn_headroom_bytes: 1000,
                    ttft_ms: 10.0,
                    tpot_ms: 1.0,
                },
            )
            .unwrap();
        assert_eq!(refresh_ctl.nodes()[0].pending_kv_bytes, 0);
        let recovered = refresh_ctl
            .route_request(&PdRequestProfile::new(None, 600, 100))
            .unwrap();
        assert_eq!(refresh_ctl.nodes()[0].pending_kv_bytes, 600);
        assert_eq!(refresh_ctl.nodes()[1].pending_kv_bytes, 600);
        // Late completion from pre-refresh epoch must not subtract the newer reservation.
        refresh_ctl.complete_request(&held, None).unwrap();
        assert_eq!(refresh_ctl.nodes()[0].pending_kv_bytes, 600);
        assert_eq!(refresh_ctl.nodes()[1].pending_kv_bytes, 600);
        assert!(
            refresh_ctl
                .route_request(&PdRequestProfile::new(None, 600, 100))
                .is_err()
        );
        refresh_ctl.complete_request(&recovered, None).unwrap();
        assert_eq!(refresh_ctl.nodes()[0].pending_kv_bytes, 0);
        assert_eq!(refresh_ctl.nodes()[1].pending_kv_bytes, 0);
    }

    #[test]
    fn hot_prefix_cache_is_bounded_with_deterministic_eviction() {
        let link = LinkProfile::usb4_stream();
        let mut ctl = PdPoolController::new(
            vec![
                full_headroom_spec("p0", PdRole::Prefill, 8),
                full_headroom_spec("d0", PdRole::Decode, 8),
            ],
            PdPoolConfig::default(),
            link,
        )
        .unwrap();
        let total = (MAX_HOT_PREFIXES_PER_NODE as u64) + 250;
        for hash in 0..total {
            ctl.mark_prefix_hot(0, hash).unwrap();
        }
        let node = &ctl.nodes()[0];
        assert_eq!(node.hot_prefixes.len(), MAX_HOT_PREFIXES_PER_NODE);
        assert!(
            !node.hot_prefixes.contains(&0),
            "oldest entry must be evicted"
        );
        assert!(
            node.hot_prefixes.contains(&(total - 1)),
            "newest entry must be retained"
        );

        // Re-marking an existing prefix refreshes it without growing the cache.
        ctl.mark_prefix_hot(0, total - 1).unwrap();
        assert_eq!(ctl.nodes()[0].hot_prefixes.len(), MAX_HOT_PREFIXES_PER_NODE);

        // Completion-path inserts obey the same bound.
        let mut done = 0u64;
        for _ in 0..(MAX_HOT_PREFIXES_PER_NODE + 10) {
            let decision = ctl
                .route_request(&PdRequestProfile::new(None, 0, 0))
                .unwrap();
            done = done.saturating_add(1);
            ctl.complete_request(&decision, Some(1_000_000 + done))
                .unwrap();
        }
        for node in ctl.nodes() {
            assert!(node.hot_prefixes.len() <= MAX_HOT_PREFIXES_PER_NODE);
        }
    }
}
