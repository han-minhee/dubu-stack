use super::budget::{
    ModelTensorInventory, TensorCategory, TensorInventoryEntry, collect_model_tensor_inventory,
};
use super::recipe::*;
use dubu_core::core::{BudgetQuantPlan, DType, DeviceProfile, TensorRole};
use dubu_kv::kv::KvDType;
use dubu_models::models::{ModelArch, ModelConfig};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct InventoryByteBreakdown {
    pub(super) embedding_bytes: usize,
    pub(super) output_bytes: usize,
    pub(super) attention_bytes: usize,
    pub(super) indexer_bytes: usize,
    pub(super) dense_shared_bytes: usize,
    pub(super) moe_bytes: usize,
    pub(super) f32_overhead_bytes: usize,
    pub(super) total_weight_bytes: usize,
}

/// Summarize per-category and total weight bytes from a canonical [`ModelTensorInventory`]
/// using the caller-supplied dtype resolver.
pub(super) fn summarize_inventory_bytes(
    inventory: &ModelTensorInventory,
    mut dtype_for: impl FnMut(&TensorInventoryEntry) -> DType,
) -> InventoryByteBreakdown {
    let mut out = InventoryByteBreakdown::default();
    for entry in &inventory.tensors {
        let dt = dtype_for(entry);
        let bytes = entry.bytes_for(dt);
        match entry.category {
            TensorCategory::Embedding => out.embedding_bytes += bytes,
            TensorCategory::Output => out.output_bytes += bytes,
            TensorCategory::AttentionOrSsm => out.attention_bytes += bytes,
            TensorCategory::IndexerOrEngram => out.indexer_bytes += bytes,
            TensorCategory::DenseOrSharedFfn => out.dense_shared_bytes += bytes,
            TensorCategory::MoeExperts => out.moe_bytes += bytes,
            TensorCategory::F32Overhead => out.f32_overhead_bytes += bytes,
        }
        out.total_weight_bytes += bytes;
    }
    out
}

pub(super) fn static_recipe_entry_dtype(
    recipe: QuantRecipe,
    entry: &TensorInventoryEntry,
) -> DType {
    if entry.role_override == Some(TensorRole::TokenEmbedding) {
        return DType::Q8_0;
    }
    recipe.tensor_dtype(&entry.name, entry.layer_idx)
}

pub(super) fn print_analysis(config: &ModelConfig, tp: usize, recipe: QuantRecipe) {
    let tp = tp.max(1);
    let gib = 1024.0 * 1024.0 * 1024.0;
    let inventory = collect_model_tensor_inventory(config, tp);
    let b = summarize_inventory_bytes(&inventory, |e| static_recipe_entry_dtype(recipe, e));
    let f32_display = b.f32_overhead_bytes + inventory.extra_f32_overhead_bytes;
    let weights_total = b.total_weight_bytes + inventory.extra_f32_overhead_bytes;

    if config.arch == ModelArch::Qwen4 {
        let ple_dt = inventory.host_tables.first().map_or_else(
            || recipe.tensor_dtype("per_layer_token_embd.weight", None),
            |t| recipe.tensor_dtype(t.name, None),
        );
        let host_ple_bytes = inventory
            .host_tables
            .iter()
            .map(|t| t.bytes_with_dtype(ple_dt))
            .sum::<usize>();
        println!(
            "=== UMA Qwen4 Quantization Analysis (tp={tp}, recipe={}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (attn={:.2}, shared={:.2}, moe={:.2})",
            weights_total as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib
        );
        println!(
            "  Host/SSD PLE ({:<6})  : ~{:.2} GiB (SSD-offloaded via HostEmbeddingTable)",
            ple_dt.name(),
            host_ple_bytes as f64 / gib
        );
        println!(
            "  Est total system+VRAM  : ~{:.2} GiB",
            (weights_total + host_ple_bytes) as f64 / gib
        );
        return;
    }
    if config.arch == ModelArch::NemoChonk {
        println!(
            "=== UMA NemoChonk Quantization Analysis (tp={tp}, recipe={}) ===",
            recipe.name()
        );
        println!(
            "  weights total / node   : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, dense+sh+lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            b.embedding_bytes as f64 / gib,
            b.output_bytes as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib,
            f32_display as f64 / gib,
        );
        return;
    }
    if config.arch == ModelArch::Ernie55 {
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len;
        let kv_f16 = config
            .kv_cache_config(&profile, ctx, KvDType::F16)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA ERNIE 5.5 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  weights total / node   : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, idx/comp={:.2}, dense+sh+lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            b.embedding_bytes as f64 / gib,
            b.output_bytes as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.indexer_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib,
            f32_display as f64 / gib,
        );
        println!(
            "  KV_F16 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_f16 as f64 / gib
        );
        println!(
            "  TOTAL PER NODE         : {:.2} GiB",
            (weights_total + kv_f16) as f64 / gib + 1.5
        );
        return;
    }
    if config.arch == ModelArch::DeepSeekV41 {
        let engram_name = inventory
            .host_tables
            .first()
            .map_or("engram.dubu", |t| t.name);
        let ssd_engram_b: usize = inventory
            .host_tables
            .iter()
            .map(|t| t.bytes_with_dtype(t.dtype))
            .sum();
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len.min(32_768);
        let kv_q8 = config
            .kv_cache_config_dist(&profile, ctx, KvDType::Q8, None)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA DeepSeek-V4.1 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (emb+out={:.2}, attn={:.2}, idx/eg={:.2}, sh={:.2}, moe={:.2})",
            weights_total as f64 / gib,
            (b.embedding_bytes + b.output_bytes) as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.indexer_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib,
        );
        println!(
            "  SSD Engram (F8_E8M0)   : {:.2} GiB ({engram_name}, offloaded)",
            ssd_engram_b as f64 / gib
        );
        println!(
            "  KV_Q8 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_q8 as f64 / gib
        );
        println!(
            "  TOTAL RESIDENT / NODE  : {:.2} GiB",
            (weights_total + kv_q8) as f64 / gib
        );
        return;
    }
    if config.arch == ModelArch::Ling3 {
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len.min(32_768);
        let kv_q8 = config
            .kv_cache_config_dist(&profile, ctx, KvDType::Q8, None)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA Ling-3.3 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (emb+out={:.2}, attn={:.2}, idx={:.2}, sh/dense={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            (b.embedding_bytes + b.output_bytes) as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.indexer_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib,
            f32_display as f64 / gib,
        );
        println!(
            "  KV cache (Q8, {ctx}) : {:.2} GiB / node",
            kv_q8 as f64 / gib
        );
        println!(
            "  TOTAL RESIDENT / NODE  : {:.2} GiB",
            (weights_total + kv_q8) as f64 / gib
        );
        return;
    }
    if config.arch == ModelArch::Hy4Flash {
        let engram_dt = inventory
            .host_tables
            .first()
            .map_or(DType::BF16, |t| t.dtype);
        let ssd_engram_b: usize = inventory
            .host_tables
            .iter()
            .map(|t| t.bytes_with_dtype(t.dtype))
            .sum();
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len.min(32_768);
        let kv_q8 = config
            .kv_cache_config_dist(&profile, ctx, KvDType::Q8, None)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA Hy4.1-flash Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (emb+out={:.2}, attn={:.2}, idx/eg={:.2}, sh/lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            (b.embedding_bytes + b.output_bytes) as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.indexer_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib,
            f32_display as f64 / gib,
        );
        println!(
            "  SSD Engram ({:<6})    : {:.2} GiB (engram.dubu, offloaded)",
            engram_dt.name(),
            ssd_engram_b as f64 / gib
        );
        println!(
            "  KV_Q8 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_q8 as f64 / gib
        );
        println!(
            "  TOTAL RESIDENT / NODE  : {:.2} GiB",
            (weights_total + kv_q8) as f64 / gib
        );
        return;
    }
    if config.arch == ModelArch::Gemma4 {
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len.min(32_768);
        let kv_q8 = config
            .kv_cache_config_dist(&profile, ctx, KvDType::Q8, None)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA Gemma4 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, dense={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            b.embedding_bytes as f64 / gib,
            b.output_bytes as f64 / gib,
            b.attention_bytes as f64 / gib,
            b.dense_shared_bytes as f64 / gib,
            b.moe_bytes as f64 / gib,
            f32_display as f64 / gib,
        );
        println!(
            "  KV_Q8 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_q8 as f64 / gib
        );
        println!(
            "  TOTAL RESIDENT / NODE  : {:.2} GiB",
            (weights_total + kv_q8) as f64 / gib
        );
        return;
    }

    let emb_dt = recipe.tensor_dtype("token_embd.weight", None);
    let out_dt = recipe.tensor_dtype("output.weight", None);
    let attn_dt = recipe.tensor_dtype("blk.0.attn_q.weight", Some(0));
    let dense_dt = recipe.tensor_dtype("blk.0.ffn_gate.weight", Some(0));
    let ik_dt = recipe.tensor_dtype("blk.0.indexer.q_proj.weight", Some(0));
    let is_inkling = matches!(config.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop);
    let kv_bytes_for = |n_ctx: usize| -> (usize, usize) {
        if is_inkling {
            let local_nkv = (config.n_kv_heads / tp).max(1);
            let n_swa = config
                .frontier
                .sliding_window_pattern
                .iter()
                .filter(|&&b| b)
                .count()
                .min(config.n_layers);
            let n_full = config.n_layers.saturating_sub(n_swa);
            let swa_toks = n_ctx.min(config.frontier.sliding_window.max(1));
            let kv_tokens = n_swa * swa_toks + n_full * n_ctx;
            let row_bytes = local_nkv * config.head_dim * 2 * 34 / 32;
            (kv_tokens * row_bytes, 0)
        } else {
            let kv = config.n_layers * n_ctx * (config.n_kv_heads / tp).max(1) * 2 * 68;
            let ik = if config.frontier.minimax_m3.msa_indexer_dim > 0 {
                config.n_layers * n_ctx * 68
            } else {
                0
            };
            (kv, ik)
        }
    };
    let ctx = config.max_context_len;
    let (kv_bytes_ctx, ik_bytes_ctx) = kv_bytes_for(ctx);
    let scratch_rdma_bytes = (1.5 * gib) as usize;
    let total_node = weights_total + kv_bytes_ctx + ik_bytes_ctx + scratch_rdma_bytes;

    println!(
        "=== UMA Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
        recipe.name()
    );
    println!(
        "  token_embd ({:<10}): {:.2} GiB / node",
        emb_dt.name(),
        b.embedding_bytes as f64 / gib
    );
    println!(
        "  lm_head    ({:<10}): {:.2} GiB / node",
        out_dt.name(),
        b.output_bytes as f64 / gib
    );
    println!(
        "  attention  ({:<10}): {:.2} GiB / node",
        attn_dt.name(),
        b.attention_bytes as f64 / gib
    );
    println!(
        "  indexer    ({:<10}): {:.2} GiB / node",
        ik_dt.name(),
        b.indexer_bytes as f64 / gib
    );
    println!(
        "  dense+sh   ({:<10}): {:.2} GiB / node",
        dense_dt.name(),
        b.dense_shared_bytes as f64 / gib
    );
    println!(
        "  routed moe             : {:.2} GiB / node",
        b.moe_bytes as f64 / gib
    );
    println!(
        "  norms+router (f32)     : {:.2} GiB / node",
        f32_display as f64 / gib
    );
    println!("  -------------------------------------------");
    println!(
        "  weights total / node   : {:.2} GiB",
        weights_total as f64 / gib
    );
    let kv_label = if is_inkling { "KV_Q8" } else { "KV_Q4" };
    println!(
        "  {kv_label} @ ctx={ctx:<7}: {:.2} GiB / node",
        kv_bytes_ctx as f64 / gib
    );
    println!(
        "  IK_Q4 @ ctx={ctx:<7}  : {:.2} GiB / node",
        ik_bytes_ctx as f64 / gib
    );
    println!(
        "  scratch + RDMA est     : {:.2} GiB / node",
        scratch_rdma_bytes as f64 / gib
    );
    println!(
        "  TOTAL PER NODE         : {:.2} GiB",
        total_node as f64 / gib
    );
    if ctx >= 262_144 {
        let (kv256, ik256) = kv_bytes_for(262_144);
        println!(
            "  @ 256K ctx total/node  : {:.2} GiB (KV+IK {:.2} GiB)",
            (weights_total + kv256 + ik256 + scratch_rdma_bytes) as f64 / gib,
            (kv256 + ik256) as f64 / gib
        );
    }
    if ctx >= 1_048_576 {
        let (kv1m, ik1m) = kv_bytes_for(1_048_576);
        println!(
            "  @ 1M   ctx total/node  : {:.2} GiB (KV+IK {:.2} GiB)",
            (weights_total + kv1m + ik1m + scratch_rdma_bytes) as f64 / gib,
            (kv1m + ik1m) as f64 / gib
        );
    }
}

pub(super) fn print_budget_analysis(plan: &BudgetQuantPlan, tp: usize) {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let mode = if plan.dynamic_hq {
        "dynamic-hq (RCO)"
    } else {
        "budget (RCO)"
    };
    println!(
        "=== Budget-Constrained Quantization Plan (tp={tp}, mode={mode}, workload={}, fits={}) ===",
        plan.workload.as_str(),
        plan.fits
    );
    if plan.reserve_bytes == 0 {
        println!(
            "  hard roof / node       : {:.2} GiB (scratch {:.2} GiB)",
            plan.budget_bytes as f64 / gib,
            plan.scratch_bytes as f64 / gib,
        );
    } else {
        println!(
            "  hard roof / node       : {:.2} GiB (reserve {:.2} GiB, scratch {:.2} GiB)",
            plan.budget_bytes as f64 / gib,
            plan.reserve_bytes as f64 / gib,
            plan.scratch_bytes as f64 / gib,
        );
    }
    println!(
        "  weights total / node   : {:.2} GiB ({:.2} bpw, {:.1}% protected high-prec)",
        plan.weights_bytes as f64 / gib,
        plan.effective_bpw,
        plan.protected_param_fraction * 100.0,
    );
    if plan.dynamic_hq || plan.super_weight_count > 0 || plan.empirical_kld_tensors > 0 {
        let sw_preview = if plan.super_weight_tensors.is_empty() {
            String::new()
        } else {
            let sample: Vec<&str> = plan
                .super_weight_tensors
                .iter()
                .take(4)
                .map(String::as_str)
                .collect();
            let more = if plan.super_weight_tensors.len() > 4 {
                format!(", +{} more", plan.super_weight_tensors.len() - 4)
            } else {
                String::new()
            };
            format!(" [{}]{more}", sample.join(", "))
        };
        println!(
            "  Dynamic calibration    : {} super-weight tensors{sw_preview}, {} KLD-profiled tensors",
            plan.super_weight_count, plan.empirical_kld_tensors,
        );
    }
    println!(
        "  KV cache ({:<5})       : {:.2} GiB / node (eviction_preferred={})",
        plan.kv.dtype_name,
        plan.kv.bytes_per_node as f64 / gib,
        plan.kv.eviction_preferred,
    );
    println!("  KV rationale           : {}", plan.kv.rationale);
    println!(
        "  TOTAL PER NODE         : {:.2} GiB",
        plan.total_bytes as f64 / gib
    );
    if !plan.dtype_param_counts.is_empty() {
        let total_p = plan.total_params.max(1) as f64;
        let summary: Vec<String> = plan
            .dtype_param_counts
            .iter()
            .map(|(dt, p)| format!("{dt}={:.1}%", (*p as f64 / total_p) * 100.0))
            .collect();
        println!("  dtype distribution     : {}", summary.join(", "));
    }
    for adv in &plan.advisories {
        println!("  [advisory] {adv}");
    }
}
