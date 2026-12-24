use crate::core::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};

/// Canonical single-node model size ceilings (in GiB) shared identically across all platforms.
pub const CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB: &[u64] = &[20, 28, 42, 56, 84, 100, 180, 480];
/// Resolve the largest canonical size-only catalog profile (`20gb`, `28gb`, ..., `200gb-2node`, `400gb-4node`)
/// that fits within `per_node_limit_gib` for a given `nodes` count, without platform prefixes.
pub fn select_size_profile_name(nodes: usize, per_node_limit_gib: u64) -> String {
    match nodes {
        1 => {
            let tier = CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB
                .iter()
                .copied()
                .filter(|&t| t <= per_node_limit_gib)
                .max()
                .unwrap_or(CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB[0]);
            format!("{tier}gb")
        }
        2 => "200gb-2node".to_owned(),
        4 => "400gb-4node".to_owned(),
        other => format!("{other}-node"),
    }
}
/// Parse a size-based budget or profile name (`20gb`, `28gb`, `100gb`, `200gb-2node`, `400gb-4node`, `480gb`)
/// into `(per_node_gib, optional_node_count)`. Hardware-prefixed names such as `mac-20gb` are rejected.
pub fn parse_size_spec_gib(spec: &str) -> Result<(f64, Option<usize>)> {
    let trimmed = spec.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.is_empty() {
        return Err(CoreError::CacheError(
            "empty --size spec (expected e.g. 20gb, 28gb, 42gb, 56gb, 84gb, 100gb, 180gb, 200gb-2node, 400gb-4node, 480gb)".into(),
        ));
    }
    for prefix in [
        "mac", "apple", "m4", "m5", "win", "adreno", "strix", "gorgon", "halo", "linux", "nvidia",
    ] {
        if lower.starts_with(&format!("{prefix}-")) || lower.starts_with(&format!("{prefix}_")) {
            return Err(CoreError::CacheError(format!(
                "size spec '{spec}' must be strictly size-based without platform prefix (e.g. 20gb, 28gb, 100gb, 200gb-2node)"
            )));
        }
    }
    if lower == "200gb-2node" {
        return Ok((100.0, Some(2)));
    }
    if lower == "400gb-4node" {
        return Ok((100.0, Some(4)));
    }
    if let Some((size_part, node_part)) = lower.split_once('-') {
        if let Some(n_str) = node_part.strip_suffix("node")
            && let Ok(nodes) = n_str.parse::<usize>()
            && (1..=16).contains(&nodes)
            && let Some(gb_str) = size_part
                .strip_suffix("gb")
                .or_else(|| size_part.strip_suffix('g'))
            && let Ok(total_gb) = gb_str.parse::<f64>()
            && total_gb.is_finite()
            && total_gb > 0.0
        {
            return Ok((total_gb / (nodes as f64), Some(nodes)));
        }
        return Err(CoreError::CacheError(format!(
            "invalid size spec '{spec}' (expected <N>gb or <TOTAL>gb-<K>node, e.g. 20gb, 100gb, 200gb-2node)"
        )));
    }
    let num_str = lower
        .strip_suffix("gb")
        .or_else(|| lower.strip_suffix("gib"))
        .or_else(|| lower.strip_suffix('g'))
        .unwrap_or(&lower);
    let gib = num_str.parse::<f64>().map_err(|_| {
        CoreError::CacheError(format!(
            "invalid size spec '{spec}' (expected e.g. 20gb, 28gb, 42gb, 56gb, 84gb, 100gb, 180gb, 200gb-2node, 400gb-4node, 480gb)"
        ))
    })?;
    if !gib.is_finite() || gib <= 0.0 {
        return Err(CoreError::CacheError(format!(
            "size spec '{spec}' must be positive"
        )));
    }
    Ok((gib, None))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeKernelPath {
    Dp4aRowQuad,
    BitwiseRowQuad,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillGraphPath {
    Wmma16x16,
    Metal4CooperativeTensor,
    AppleCmma8x8,
    IntelXmx8x16,
    TiledF32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum SyncGraphPolicy {
    EndOfForwardOnly,
    PeriodicLayerSync { every_n_layers: usize },
}
/// Runtime-derived platform execution plan automatically selected for the running host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputePlan {
    pub size_profile: String,
    pub decode_kernel_path: DecodeKernelPath,
    pub prefill_graph_path: PrefillGraphPath,
    pub sync_graph_policy: SyncGraphPolicy,
    pub max_safe_prefill_batch: usize,
    pub chunk_tensors_above_bytes: u64,
    pub device_local_heap_cap_bytes: Option<u64>,
    pub auto_kv_fallback: bool,
    pub prefer_ssd_offload_tables: bool,
}
