//! CUDA Graph capture policies for zero-launch-overhead `B=1` and bucketed batched (`B=2..=16`)
//! decode across Standard dense, Gemma 4 (Dense, Attention-Post, and MoE), and MoE architectures
//! (MiniMax-M3, DeepSeek-V4.1, NemoChonk).

use super::dp4a_batch::CUDA_DP4A_MAX_BATCH;
use crate::kernels::backend::Device;

/// Effective CUDA Graph decode capture policy for a device + recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaGraphDecodePolicy {
    pub standard_full: bool,
    pub gemma4_dense_ffn: bool,
    pub gemma4_attn_post: bool,
    pub gemma4_moe_ffn: bool,
    pub minimax_moe_ffn: bool,
    /// Maximum active decode batch eligible for bucketed CUDA Graph capture (`0` = `B=1` only,
    /// `16` = buckets `{1, 4, 8, 16}` matching `dp4a_batch` static specializations).
    pub max_batched_decode_graph_batch: usize,
}

/// Pure predicate computing CUDA/HIP graph decode policy from backend, graph support, and env flags.
pub fn resolve_cuda_graph_policy(
    backend_name: &str,
    supports_graph_capture: bool,
    standard_env: Option<&str>,
    gemma4_env: Option<&str>,
    minimax_env: Option<&str>,
) -> CudaGraphDecodePolicy {
    resolve_cuda_graph_policy_with_batch(
        backend_name,
        supports_graph_capture,
        standard_env,
        gemma4_env,
        minimax_env,
        None,
    )
}

/// Extended policy resolver accepting an optional `DUBU_CUDA_BATCH_GRAPH_MAX` override.
pub fn resolve_cuda_graph_policy_with_batch(
    backend_name: &str,
    supports_graph_capture: bool,
    standard_env: Option<&str>,
    gemma4_env: Option<&str>,
    minimax_env: Option<&str>,
    batch_max_env: Option<&str>,
) -> CudaGraphDecodePolicy {
    let is_cuda = backend_name == "cuda";
    let is_hip = backend_name == "rocm-hip";
    let standard_full = supports_graph_capture
        && if is_hip || is_cuda {
            standard_env != Some("0")
        } else {
            standard_env == Some("1")
        };
    let gemma4_on = supports_graph_capture && gemma4_env != Some("0");
    let gemma4_cuda_extended = is_cuda && gemma4_on;
    let minimax_moe_ffn = is_cuda && supports_graph_capture && minimax_env != Some("0");
    let max_batched_decode_graph_batch = if is_cuda && standard_full {
        batch_max_env
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(CUDA_DP4A_MAX_BATCH)
            .min(64)
    } else {
        0
    };
    CudaGraphDecodePolicy {
        standard_full,
        gemma4_dense_ffn: gemma4_on,
        gemma4_attn_post: gemma4_cuda_extended,
        gemma4_moe_ffn: gemma4_cuda_extended,
        minimax_moe_ffn,
        max_batched_decode_graph_batch,
    }
}

/// Map an active decode batch size to its static CUDA Graph capture bucket (`1, 4, 8, 16, 32, 64`),
/// returning `None` if `batch == 0` or `batch > max_graph_batch`.
#[inline]
pub fn cuda_graph_decode_bucket(batch: usize, max_graph_batch: usize) -> Option<usize> {
    if batch == 0 || (batch > 1 && batch > max_graph_batch) {
        return None;
    }
    Some(match batch {
        1 => 1,
        2..=4 => 4,
        5..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        _ => 64,
    })
}

/// Compute the active graph decode policy for `dev`, honoring per-architecture env overrides.
pub fn cuda_graph_policy_for_device(dev: &Device) -> CudaGraphDecodePolicy {
    let std_env = std::env::var("DUBU_STANDARD_GPU_GRAPH").ok();
    let g4_env = std::env::var("DUBU_GEMMA4_GPU_GRAPH").ok();
    let mm_env = std::env::var("DUBU_MINIMAX_GPU_GRAPH").ok();
    let batch_env = std::env::var("DUBU_CUDA_BATCH_GRAPH_MAX").ok();
    resolve_cuda_graph_policy_with_batch(
        &dev.profile.backend_name,
        dev.supports_graph_capture(),
        std_env.as_deref(),
        g4_env.as_deref(),
        mm_env.as_deref(),
        batch_env.as_deref(),
    )
}

/// Whether Standard dense models (Llama / Qwen3 / Mistral / Gemma 2-3) should enable full-model
/// `B=1` GPU graph capture (default ON for both `rocm-hip` and `cuda`).
#[inline]
pub fn should_enable_standard_gpu_graph(dev: &Device) -> bool {
    cuda_graph_policy_for_device(dev).standard_full
}

/// Whether Gemma 4 `B=1` Attention output projection (`wo` + post-norm -> `ffn_norm`) should be
/// captured into a CUDA Graph.
#[inline]
pub fn should_enable_gemma4_attn_post_cuda_graph(dev: &Device) -> bool {
    cuda_graph_policy_for_device(dev).gemma4_attn_post
}

/// Whether Gemma 4 `B=1` parallel Dense + MoE FFN (`layer.ffn_moe`) should be captured into a
/// zero-allocation CUDA Graph.
#[inline]
pub fn should_enable_gemma4_moe_cuda_graph(dev: &Device) -> bool {
    cuda_graph_policy_for_device(dev).gemma4_moe_ffn
}

/// Whether MiniMax-M3 `B=1` MoE FFN + residual add should be captured into a CUDA Graph.
#[inline]
pub fn should_enable_minimax_moe_cuda_graph(dev: &Device) -> bool {
    cuda_graph_policy_for_device(dev).minimax_moe_ffn
}
