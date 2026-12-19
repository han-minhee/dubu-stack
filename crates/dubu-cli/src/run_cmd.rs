use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use dubu_core::StackConfig;
use dubu_dist::{DistConfig, ParallelMode};
use dubu_engine::{Engine, EngineConfig, GenerateParams};
use dubu_gguf::GgufFile;
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;
use dubu_models::{LoadOptions, TransformerWeights};

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_run(
    dev: UmaDevice,
    model_path: PathBuf,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    stack: &StackConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    speculative_ngram: bool,
    speculative_mtp: bool,
    speculative_self_draft: bool,
    speculative_k: usize,
    moe_spec_expert_budget: Option<usize>,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::LoraLoadSpec>,
) -> Result<()> {
    let t_load = Instant::now();
    let engine = Engine::load_dist(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                use_cache: true,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.default_context_len,
            kv_dtype,
            max_batch: stack.engine.default_max_batch,
            loras,
            npu_offload: stack.npu.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget,
        },
        &dist_cfg,
    )?;
    if run_if_worker_rank(&engine, &dist_cfg)? {
        return Ok(());
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let params = GenerateParams {
        max_tokens,
        temperature,
        speculative_ngram,
        speculative_mtp,
        speculative_self_draft,
        speculative_draft_k: speculative_k,
        moe_spec_expert_budget,
        ..GenerateParams::default()
    };
    let (text, _ids, stats) = engine.generate_text(prompt, &params)?;
    let _ = engine.shutdown_workers();
    println!("{text}");
    eprintln!(
        "\n--- dubu-engine stats (load {:.1} ms) ---\nprompt: {} tok (reused {}), prefill: {:.2} tok/s (TTFT {:.1} ms)\ndecode: {} tok, {:.2} tok/s | eff BW: {:.2} GB/s ({:.1}% peak) | launches: {}",
        load_ms,
        stats.prompt_tokens,
        stats.prefix_reused_tokens,
        stats.prefill_tok_s,
        stats.ttft_ms,
        stats.generated_tokens,
        stats.decode_tok_s,
        stats.effective_bandwidth_gbs,
        stats.peak_bandwidth_pct,
        stats.kernel_launches
    );
    if stats.draft_proposed_tokens > 0 {
        eprintln!(
            "speculative: accepted {}/{} draft tokens ({:.1}% accept)",
            stats.draft_accepted_tokens,
            stats.draft_proposed_tokens,
            (stats.draft_accepted_tokens as f64 / stats.draft_proposed_tokens as f64) * 100.0,
        );
    }
    if let Some(st) = engine.ssd_offload_stats() {
        eprintln!(
            "ssd offload: table {:.2} GiB, dram cache {:.1} MiB, hit {:.1}% (hits={}, misses={}, dedup={}), reads={} ({:.2} MiB), direct_io={}, stall={:.2}ms, backend={:?}",
            st.ssd_table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            st.dram_cache_bytes as f64 / (1024.0 * 1024.0),
            st.hit_rate() * 100.0,
            st.cache_hits,
            st.cache_misses,
            st.batch_dedup_hits,
            st.ssd_reads,
            st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
            st.direct_io_active,
            st.ssd_stall_us as f64 / 1000.0,
            st.ssd_backend,
        );
    }
    let kv_st = engine.kv_offload_stats();
    if kv_st.ssd_spills > 0 || kv_st.ssd_restores > 0 {
        eprintln!(
            "kv spill: evictions={}, spills={} ({:.2} MiB), restores={} ({:.2} MiB, batches={}, inflight_hits={}), direct_io={}",
            kv_st.prefix_evictions,
            kv_st.ssd_spills,
            kv_st.ssd_bytes_written as f64 / (1024.0 * 1024.0),
            kv_st.ssd_restores,
            kv_st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
            kv_st.ssd_batch_restores,
            kv_st.ssd_inflight_hits,
            kv_st.ssd_direct_io_active,
        );
    }
    if stats.allreduce_calls > 0 || stats.comm_ms > 0.0 {
        eprintln!(
            "dist comm: {:.2} ms | allreduce: {} | rdma tx/rx: {:.2} / {:.2} MiB",
            stats.comm_ms,
            stats.allreduce_calls,
            stats.rdma_tx_bytes as f64 / (1024.0 * 1024.0),
            stats.rdma_rx_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    if let Some(ref npu) = stats.npu
        && (npu.gemm_ops_offloaded > 0
            || npu.prefill_chunks_offloaded > 0
            || npu.draft_steps > 0
            || npu.fallback_count > 0)
    {
        eprintln!(
            "npu offload: backend={} mode={} gemm_ops={} concurrent={} shared_exp={} prefill_chunks={} ({:.2} ms) draft={}/{} ({:.2} ms) fallbacks={}",
            npu.backend,
            npu.mode.as_str(),
            npu.gemm_ops_offloaded,
            npu.concurrent_branch_ops,
            npu.shared_expert_ops,
            npu.prefill_chunks_offloaded,
            npu.prefill_ms,
            npu.draft_tokens_accepted,
            npu.draft_tokens_proposed,
            npu.draft_ms,
            npu.fallback_count,
        );
    }
    Ok(())
}

pub(crate) fn run_if_worker_rank(engine: &Engine, dist_cfg: &DistConfig) -> Result<bool> {
    if dist_cfg.mode != ParallelMode::None && dist_cfg.world_size > 1 && dist_cfg.rank > 0 {
        eprintln!(
            "dubu worker rank {}/{} ready (GPU resident: {:.2} MiB)",
            dist_cfg.rank,
            dist_cfg.world_size,
            engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
        );
        engine.run_worker_loop()?;
        return Ok(true);
    }
    Ok(false)
}

pub(crate) fn cmd_repack(dev: UmaDevice, model_path: PathBuf) -> Result<()> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path)?;
    let cfg = dubu_models::ModelConfig::from_gguf(&gguf)?;
    let weights = TransformerWeights::load(
        &dev,
        &gguf,
        &cfg,
        &LoadOptions {
            repack_soa: true,
            use_cache: true,
            ..LoadOptions::default()
        },
    )?;
    println!(
        "Repacked {:?} ({} layers, {:.2} MiB GPU resident) in {:.2} s",
        cfg.arch,
        cfg.n_layers,
        weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub(crate) fn cmd_rdma_bench(iters: usize, mut dist_cfg: DistConfig) -> Result<()> {
    if dist_cfg.world_size >= 2 && dist_cfg.mode == ParallelMode::None {
        dist_cfg.mode = ParallelMode::Auto;
    }
    let usb4_ifaces =
        dubu_dist::net::discover_usb4_interfaces_with_override(dist_cfg.usb4_addr.as_deref());
    let node_name = dubu_dist::net::local_hostname(&format!("rank-{}", dist_cfg.rank));
    let local_cap = dubu_dist::NodeCapability {
        node_name,
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        has_usb4_ip: !usb4_ifaces.is_empty(),
        usb4_link_gbps: usb4_ifaces
            .iter()
            .map(|i| i.link_speed_gbps)
            .fold(0.0f64, f64::max),
        ..dubu_dist::NodeCapability::default()
    };
    let comm = dubu_dist::init_comm_with_capability(&dist_cfg, Some(local_cap))?
        .context("bench rdma requires --world-size >= 2")?;
    if comm.rank() == 0 {
        println!(
            "=== Cluster Links (transport={}, wire={:?}, world={}) ===",
            comm.transport_name(),
            comm.wire_dtype(),
            comm.world_size()
        );
        for (r, cap) in comm.peer_capabilities().iter().enumerate() {
            println!(
                "  rank {r}: {} [{}/{}] usb4_rdma={} usb4_ip={} ({:.1} Gbps)",
                cap.node_name,
                if cap.os.is_empty() {
                    "?"
                } else {
                    cap.os.as_str()
                },
                if cap.arch.is_empty() {
                    "?"
                } else {
                    cap.arch.as_str()
                },
                cap.has_usb4_rdma,
                cap.has_usb4_ip,
                cap.usb4_link_gbps
            );
        }
        for link in comm.peer_links() {
            println!(
                "  link -> peer {}: kind={} {} -> {} (stripes={}, speed={:.1} Gbps)",
                link.peer_rank,
                link.kind.as_str(),
                link.local_addr,
                link.remote_addr,
                link.stripes,
                link.link_speed_gbps
            );
        }
    }
    let rows = dubu_dist::bench_allreduce(
        &*comm,
        &[3072, 6144, 32768, 262144, 1_572_864, 4_194_304],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== AllReduce Benchmark (transport={}, wire={:?}, world={}) ===",
            comm.transport_name(),
            comm.wire_dtype(),
            comm.world_size()
        );
        for r in rows {
            println!(
                "  elems={:<8} wire={:>9} B | p50={:8.1} us | p95={:8.1} us | bw={:6.2} GB/s",
                r.elems, r.wire_bytes, r.p50_us, r.p95_us, r.bw_gbs
            );
        }
    }
    let raw_rows = dubu_dist::bench_raw_exchange(
        &*comm,
        &[6144, 20480, 65536, 262144, 1_048_576, 4_194_304, 16_777_216],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== Raw BF16 Full-Duplex Exchange Benchmark (TP wire primitive, transport={}) ===",
            comm.transport_name()
        );
        for r in raw_rows {
            println!(
                "  bytes={:>9} B | p50={:8.1} us | p95={:8.1} us | bidir_bw={:6.2} GB/s",
                r.bytes, r.p50_us, r.p95_us, r.bidir_bw_gbs
            );
        }
    }
    let p2p_rows = dubu_dist::bench_p2p_activations(
        &*comm,
        &[64, 8192, 16384, 262144, 4_194_304, 16_777_216],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== P2P Activation Benchmark (rank 0 <-> rank 1, transport={}) ===",
            comm.transport_name()
        );
        for r in p2p_rows {
            println!(
                "  bytes={:>9} B | half_rtt p50={:8.1} us p95={:8.1} us | 0->1={:5.2} GB/s | 1->0={:5.2} GB/s",
                r.bytes, r.half_rtt_us, r.p95_half_rtt_us, r.fwd_bw_gbs, r.rev_bw_gbs
            );
        }
    }
    comm.barrier()?;
    Ok(())
}
