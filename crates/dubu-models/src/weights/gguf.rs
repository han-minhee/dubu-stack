#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::HostMoeLayout;
#[allow(unused_imports)]
use crate::config::{ModelArch, ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::{HostMatrixLayout, HostSpilledMatrix, WeightMatrix};
#[allow(unused_imports)]
use dubu_core::{
    AsyncBlockStore, AsyncBlockStoreBackend, ColdExpertSsdTier, CrossLayerRouterPredictor, DType,
    DirectBlockFile, DubuCacheFile, DubuCacheStreamWriter, DubuCacheTensorSpec, DubuShardFile,
    SsdOffloadConfig, SsdOffloadStats, StorageTier, TierStats, f32_to_f16_bits,
    q8_0_repack_byte_sizes, repack_q4_0, repack_q4_k, repack_q5_k, repack_q6_k,
    repack_q8_0_multi_into, should_stream_ssd_refinement,
};
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile};
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;
#[allow(unused_imports)]
use std::path::PathBuf;

impl TransformerWeights {
    pub fn load_uma_shard_dist(
        dev: &UmaDevice,
        shard: &DubuShardFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
        dist: Option<&crate::dist::DistContext>,
    ) -> Result<Self> {
        let _alloc_guard = super::linux_alloc::LinuxLoadAllocGuard::enter();
        let budget_guard = dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts));
        if let Some(d) = dist {
            if shard.header.rank != d.rank() || shard.header.world_size != d.world_size() {
                return Err(ModelError::Unsupported(format!(
                    ".dubu shard rank/world ({}/{}) mismatches distributed topology ({}/{})",
                    shard.header.rank,
                    shard.header.world_size,
                    d.rank(),
                    d.world_size()
                )));
            }
        } else if shard.header.world_size != 1 {
            return Err(ModelError::Unsupported(format!(
                ".dubu shard has world_size={} but engine was loaded without distributed comm",
                shard.header.world_size
            )));
        }

        let cold_expert_ssd = ColdExpertSsdRuntime::open_from_shard(shard, &opts.ssd_offload)
            .map(std::sync::Mutex::new);
        let mut total_gpu_bytes = 0u64;
        let (token_embd, output) = dev.with_persistent_allocations(|| -> Result<_> {
            let token_embd = if shard.has_tensor("token_embd.weight") {
                load_shard_matrix(dev, shard, "token_embd.weight", &mut total_gpu_bytes)?
            } else {
                WeightMatrix::F32 {
                    buf: dev.zeros_f32(1),
                    rows: 1,
                    cols: 1,
                }
            };
            let output = if cfg.tie_word_embeddings || !shard.has_tensor("output.weight") {
                None
            } else {
                Some(load_shard_matrix(
                    dev,
                    shard,
                    "output.weight",
                    &mut total_gpu_bytes,
                )?)
            };
            Ok((token_embd, output))
        })?;

        let output_norm = if shard.has_tensor("output_norm.weight") {
            load_shard_vec(dev, shard, "output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(cfg.hidden_size)
        };

        if cfg.arch == ModelArch::MiniMaxM3 {
            let variant = ModelWeightsVariant::MiniMaxM3(Box::new(
                crate::arch::minimax_m3::load_minimax_m3_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                0,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if matches!(cfg.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop) {
            let variant = ModelWeightsVariant::Inkling2(Box::new(
                crate::arch::inkling2::load_inkling2_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Ernie55 {
            let variant = ModelWeightsVariant::Ernie55(Box::new(
                crate::arch::ernie55::load_ernie55_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::MuseGlimmer {
            let variant = ModelWeightsVariant::MuseGlimmer(Box::new(
                crate::arch::muse_glimmer::load_muse_glimmer_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::NemoChonk {
            let variant = ModelWeightsVariant::NemoChonk(Box::new(
                crate::arch::nemochonk::load_nemochonk_weights_shard(
                    dev,
                    shard,
                    cfg,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Qwen4 {
            let variant =
                ModelWeightsVariant::Qwen4(Box::new(crate::arch::qwen4::load_qwen4_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::DeepSeekV41 {
            let variant = ModelWeightsVariant::DeepSeekV41(Box::new(
                crate::arch::deepseek41::load_deepseek41_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                0,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Gemma4 {
            let variant = ModelWeightsVariant::Gemma4(Box::new(
                crate::arch::gemma4::load_gemma4_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Hy4Flash {
            let variant = ModelWeightsVariant::Hy4Flash(Box::new(
                crate::arch::hy4_flash::load_hy4_flash_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                0,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch.is_frontier() {
            return Err(ModelError::Unsupported(format!(
                ".dubu runtime loader does not yet support arch {:?}",
                cfg.arch
            )));
        }

        let mut layers = Vec::with_capacity(cfg.n_layers);
        dev.with_persistent_allocations(|| -> Result<()> {
            for l in 0..cfg.n_layers {
                let attn_norm = load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let q_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q.weight"),
                    &mut total_gpu_bytes,
                )?;
                let k_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k.weight"),
                    &mut total_gpu_bytes,
                )?;
                let v_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_v.weight"),
                    &mut total_gpu_bytes,
                )?;
                let o_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_output.weight"),
                    &mut total_gpu_bytes,
                )?;
                let ffn_norm = load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let q_bias = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q.bias"),
                    &mut total_gpu_bytes,
                )?;
                let k_bias = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k.bias"),
                    &mut total_gpu_bytes,
                )?;
                let v_bias = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_v.bias"),
                    &mut total_gpu_bytes,
                )?;
                let q_norm = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let k_norm = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let ffn = if cfg.n_experts > 0 {
                    let router = load_shard_matrix(
                        dev,
                        shard,
                        &format!("blk.{l}.ffn_gate_inp.weight"),
                        &mut total_gpu_bytes,
                    )?;
                    let mut experts = Vec::with_capacity(cfg.n_experts);
                    for e in 0..cfg.n_experts {
                        experts.push(ExpertWeights {
                            gate: load_shard_matrix(
                                dev,
                                shard,
                                &format!("blk.{l}.ffn_gate.{e}.weight"),
                                &mut total_gpu_bytes,
                            )?,
                            up: load_shard_matrix(
                                dev,
                                shard,
                                &format!("blk.{l}.ffn_up.{e}.weight"),
                                &mut total_gpu_bytes,
                            )?,
                            down: load_shard_matrix(
                                dev,
                                shard,
                                &format!("blk.{l}.ffn_down.{e}.weight"),
                                &mut total_gpu_bytes,
                            )?,
                        });
                    }
                    FfnWeights::Moe { router, experts }
                } else {
                    FfnWeights::Dense {
                        gate: load_shard_matrix(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_gate.weight"),
                            &mut total_gpu_bytes,
                        )?,
                        up: load_shard_matrix(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_up.weight"),
                            &mut total_gpu_bytes,
                        )?,
                        down: load_shard_matrix(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_down.weight"),
                            &mut total_gpu_bytes,
                        )?,
                    }
                };
                layers.push(LayerWeights {
                    attn_norm,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o_proj,
                    ffn_norm,
                    ffn,
                });
            }
            Ok(())
        })?;

        Ok(Self::finish_load(
            token_embd,
            layers,
            output_norm,
            output,
            total_gpu_bytes,
            ModelWeightsVariant::Standard,
            0,
            &budget_guard,
            cold_expert_ssd,
        ))
    }

    pub fn load(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
    ) -> Result<Self> {
        Self::load_dist(dev, gguf, cfg, opts, None)
    }

    pub fn load_dist(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
        dist: Option<&crate::dist::DistContext>,
    ) -> Result<Self> {
        let _alloc_guard = super::linux_alloc::LinuxLoadAllocGuard::enter();
        super::prepare::set_direct_q4k_device_default(dev);
        super::prepare::set_direct_q6k_device_default(dev);
        if cfg.arch.is_frontier() {
            return Self::load_frontier_dist(dev, gguf, cfg, opts, dist);
        }
        let budget_guard = dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts));
        let is_pp = dist.is_some_and(|d| d.is_pp());
        let is_tp = dist.is_some_and(|d| d.is_tp());
        let tp_rank = if is_tp {
            dist.map_or(0, |d| d.rank())
        } else {
            0
        };
        let tp_ws = if is_tp {
            dist.map_or(1, |d| d.world_size())
        } else {
            1
        };
        let vocab_sharded = is_tp && dist.is_some_and(|d| d.vocab_sharded);
        let cache_path = cache_path_for(gguf);
        let cache = if !is_tp && opts.repack_soa && opts.use_cache && cache_path.exists() {
            DubuCacheFile::open(&cache_path)
                .ok()
                .filter(|c| c.header.source_fingerprint == gguf.fingerprint())
        } else {
            None
        };

        // Load 1D norm/bias vectors directly.
        let mut total_gpu_bytes = 0u64;
        let load_vec_f32 = |name: &str, bytes_acc: &mut u64| -> Result<GpuBuffer> {
            let v = read_f32_vector(gguf, name)?;
            let buf = dev.create_f32(&v);
            *bytes_acc += buf.byte_len() as u64;
            Ok(buf)
        };
        let load_vec_f32_tp = |name: &str, bytes_acc: &mut u64| -> Result<GpuBuffer> {
            let v = read_f32_vector(gguf, name)?;
            let buf = if is_tp {
                if !v.len().is_multiple_of(tp_ws) {
                    return Err(ModelError::Unsupported(format!(
                        "TP={tp_ws} 1D tensor {name} len ({}) must be divisible by {tp_ws}",
                        v.len()
                    )));
                }
                let local = v.len() / tp_ws;
                dev.create_f32(&v[tp_rank * local..(tp_rank + 1) * local])
            } else {
                dev.create_f32(&v)
            };
            *bytes_acc += buf.byte_len() as u64;
            Ok(buf)
        };

        let pp_rank = dist.map_or(0, |d| d.rank());
        let pp_ws = dist.map_or(1, |d| d.world_size());
        let layer_range = dist
            .filter(|d| d.is_pp())
            .map_or(0..cfg.n_layers, |d| d.layer_range.clone());
        let need_embed =
            !is_pp || pp_rank == 0 || (pp_rank + 1 == pp_ws && cfg.tie_word_embeddings);
        let need_output = !is_pp || pp_rank + 1 == pp_ws;

        // Collect all 2D matrix tensor names to prepare/repack in parallel via Rayon.
        let mut matrix_names = Vec::new();
        if need_embed {
            matrix_names.push("token_embd.weight".to_owned());
        }
        if !cfg.tie_word_embeddings && need_output && !vocab_sharded {
            matrix_names.push("output.weight".to_owned());
        }
        for l in layer_range.clone() {
            matrix_names.push(format!("blk.{l}.attn_q.weight"));
            matrix_names.push(format!("blk.{l}.attn_k.weight"));
            matrix_names.push(format!("blk.{l}.attn_v.weight"));
            matrix_names.push(format!("blk.{l}.attn_output.weight"));
            if cfg.n_experts > 0 {
                matrix_names.push(format!("blk.{l}.ffn_gate_inp.weight"));
                for e in 0..cfg.n_experts {
                    matrix_names.push(format!("blk.{l}.ffn_gate.{e}.weight"));
                    matrix_names.push(format!("blk.{l}.ffn_up.{e}.weight"));
                    matrix_names.push(format!("blk.{l}.ffn_down.{e}.weight"));
                }
            } else {
                matrix_names.push(format!("blk.{l}.ffn_gate.weight"));
                matrix_names.push(format!("blk.{l}.ffn_up.weight"));
                matrix_names.push(format!("blk.{l}.ffn_down.weight"));
            }
        }

        let prepare_std_matrix = |name: &str| -> Result<PreparedTensor> {
            if !is_tp {
                return prepare_matrix_from_gguf(gguf, name, opts.repack_soa);
            }
            if name.ends_with("attn_q.weight")
                || name.ends_with("attn_k.weight")
                || name.ends_with("attn_v.weight")
                || name.ends_with("ffn_gate.weight")
                || name.ends_with("ffn_up.weight")
            {
                prepare_matrix_tp_into(
                    gguf,
                    name,
                    tp_rank,
                    tp_ws,
                    false,
                    opts.repack_soa,
                    Vec::new(),
                    Vec::new(),
                )
            } else if name.ends_with("attn_output.weight") || name.ends_with("ffn_down.weight") {
                prepare_matrix_tp_into(
                    gguf,
                    name,
                    tp_rank,
                    tp_ws,
                    true,
                    opts.repack_soa,
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                prepare_matrix_from_gguf(gguf, name, opts.repack_soa)
            }
        };

        let mut uploaded: std::collections::HashMap<String, WeightMatrix> =
            std::collections::HashMap::with_capacity(matrix_names.len());
        const STREAM_BATCH: usize = 8;

        if let Some(ref cfile) = cache {
            let mut map = std::collections::HashMap::with_capacity(cfile.header.tensors.len());
            for entry in &cfile.header.tensors {
                map.insert(entry.name.as_str(), entry);
            }
            let mut misses = Vec::new();
            dev.with_persistent_allocations(|| -> Result<()> {
                for name in &matrix_names {
                    if let Some(&entry) = map.get(name.as_str()) {
                        let (qa, sb) = cfile.tensor_slices(entry)?;
                        let wm = match entry.dtype {
                            DType::Q4_0 => make_dense_matrix_budgeted(
                                dev,
                                HostMatrixLayout::Q4_0SoA {
                                    scales_per_row_u32: (entry.cols / 32).div_ceil(2),
                                },
                                entry.rows,
                                entry.cols,
                                entry.rows,
                                vec![
                                    std::borrow::Cow::Borrowed(qa),
                                    std::borrow::Cow::Borrowed(sb),
                                ],
                            ),
                            DType::Q4_K
                                if !super::prepare::should_use_direct_q4k(
                                    name, true, entry.cols,
                                ) =>
                            {
                                make_dense_matrix_budgeted(
                                    dev,
                                    HostMatrixLayout::Q4KSoA,
                                    entry.rows,
                                    entry.cols,
                                    entry.rows,
                                    vec![
                                        std::borrow::Cow::Borrowed(qa),
                                        std::borrow::Cow::Borrowed(sb),
                                    ],
                                )
                            }
                            _ => {
                                misses.push(name.clone());
                                continue;
                            }
                        };
                        total_gpu_bytes += wm.gpu_bytes();
                        uploaded.insert(name.clone(), wm);
                    } else {
                        misses.push(name.clone());
                    }
                }
                for chunk in misses.chunks(STREAM_BATCH) {
                    let items = chunk
                        .par_iter()
                        .map(|name| prepare_std_matrix(name))
                        .collect::<Result<Vec<_>>>()?;
                    for p in items {
                        let name = p.name.clone();
                        let wm = upload_matrix(dev, p);
                        total_gpu_bytes += wm.gpu_bytes();
                        uploaded.insert(name, wm);
                    }
                }
                Ok(())
            })?;
        } else {
            let mut cache_writer = if !is_tp && opts.repack_soa && opts.use_cache {
                let mut specs = Vec::new();
                for name in &matrix_names {
                    if let Ok(info) = gguf.tensor_info(name)
                        && let Ok(dt) = info.ggml_type.to_dtype()
                        && let Ok((rows, cols)) = info.matrix_shape()
                    {
                        match dt {
                            DType::Q4_K => {
                                let total_blocks = rows * (cols / 256);
                                specs.push(DubuCacheTensorSpec {
                                    name: name.clone(),
                                    dtype: DType::Q4_K,
                                    rows,
                                    cols,
                                    qs_len_bytes: total_blocks * 32 * 4,
                                    scales_len_bytes: total_blocks * 8 * 4,
                                });
                            }
                            DType::Q4_0 => {
                                let blocks_per_row = cols / 32;
                                specs.push(DubuCacheTensorSpec {
                                    name: name.clone(),
                                    dtype: DType::Q4_0,
                                    rows,
                                    cols,
                                    qs_len_bytes: rows * blocks_per_row * 4 * 4,
                                    scales_len_bytes: rows * blocks_per_row.div_ceil(2) * 4,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                if specs.is_empty() {
                    None
                } else {
                    DubuCacheStreamWriter::create(&cache_path, gguf.fingerprint(), &specs).ok()
                }
            } else {
                None
            };

            dev.with_persistent_allocations(|| -> Result<()> {
                for chunk in matrix_names.chunks(STREAM_BATCH) {
                    let items = chunk
                        .par_iter()
                        .map(|name| prepare_std_matrix(name))
                        .collect::<Result<Vec<_>>>()?;
                    for p in items {
                        if let Some(writer) = cache_writer.as_mut()
                            && matches!(p.dtype, DType::Q4_K | DType::Q4_0)
                            && !p.words_a.is_empty()
                            && !p.is_direct_q4k
                            && writer.write_next(&p.name, &p.words_a, &p.words_b).is_err()
                        {
                            cache_writer = None;
                        }
                        let name = p.name.clone();
                        let wm = upload_matrix(dev, p);
                        total_gpu_bytes += wm.gpu_bytes();
                        uploaded.insert(name, wm);
                    }
                }
                Ok(())
            })?;
            if let Some(writer) = cache_writer {
                let _ = writer.finish();
            }
        }

        let mut take_mat = |name: &str| -> Result<WeightMatrix> {
            uploaded
                .remove(name)
                .ok_or_else(|| ModelError::Unsupported(format!("missing matrix {name}")))
        };

        let token_embd = if need_embed {
            take_mat("token_embd.weight")?
        } else {
            WeightMatrix::F32 {
                buf: dev.zeros_f32(1),
                rows: 1,
                cols: 1,
            }
        };
        let output = if !need_output {
            None
        } else if let Some(d) = dist.filter(|d| d.vocab_sharded) {
            let src = if cfg.tie_word_embeddings {
                "token_embd.weight"
            } else {
                "output.weight"
            };
            let out_p =
                slice_prepared_rows(gguf, src, d.vocab_offset, d.local_vocab, opts.repack_soa)?;
            let out_m = dev.with_persistent_allocations(|| -> Result<WeightMatrix> {
                Ok(upload_matrix(dev, out_p))
            })?;
            total_gpu_bytes += out_m.gpu_bytes();
            Some(out_m)
        } else if cfg.tie_word_embeddings {
            None
        } else {
            Some(take_mat("output.weight")?)
        };
        let output_norm = if need_output {
            load_vec_f32("output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(1)
        };

        let mut layers = Vec::with_capacity(layer_range.len());
        for l in layer_range.clone() {
            let attn_norm =
                load_vec_f32(&format!("blk.{l}.attn_norm.weight"), &mut total_gpu_bytes)?;
            let q_proj = take_mat(&format!("blk.{l}.attn_q.weight"))?;
            let k_proj = take_mat(&format!("blk.{l}.attn_k.weight"))?;
            let v_proj = take_mat(&format!("blk.{l}.attn_v.weight"))?;
            let o_proj = take_mat(&format!("blk.{l}.attn_output.weight"))?;
            let ffn_norm = load_vec_f32(&format!("blk.{l}.ffn_norm.weight"), &mut total_gpu_bytes)?;

            let q_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_q.bias")) {
                Some(load_vec_f32_tp(
                    &format!("blk.{l}.attn_q.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let k_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_k.bias")) {
                Some(load_vec_f32_tp(
                    &format!("blk.{l}.attn_k.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let v_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_v.bias")) {
                Some(load_vec_f32_tp(
                    &format!("blk.{l}.attn_v.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let q_norm = if gguf
                .tensors
                .contains_key(&format!("blk.{l}.attn_q_norm.weight"))
            {
                Some(load_vec_f32(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let k_norm = if gguf
                .tensors
                .contains_key(&format!("blk.{l}.attn_k_norm.weight"))
            {
                Some(load_vec_f32(
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };

            let ffn = if cfg.n_experts > 0 {
                let router = take_mat(&format!("blk.{l}.ffn_gate_inp.weight"))?;
                let mut experts = Vec::with_capacity(cfg.n_experts);
                for e in 0..cfg.n_experts {
                    experts.push(ExpertWeights {
                        gate: take_mat(&format!("blk.{l}.ffn_gate.{e}.weight"))?,
                        up: take_mat(&format!("blk.{l}.ffn_up.{e}.weight"))?,
                        down: take_mat(&format!("blk.{l}.ffn_down.{e}.weight"))?,
                    });
                }
                FfnWeights::Moe { router, experts }
            } else {
                FfnWeights::Dense {
                    gate: take_mat(&format!("blk.{l}.ffn_gate.weight"))?,
                    up: take_mat(&format!("blk.{l}.ffn_up.weight"))?,
                    down: take_mat(&format!("blk.{l}.ffn_down.weight"))?,
                }
            };

            layers.push(LayerWeights {
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                o_proj,
                ffn_norm,
                ffn,
            });
        }

        Ok(Self::finish_load(
            token_embd,
            layers,
            output_norm,
            output,
            total_gpu_bytes,
            ModelWeightsVariant::Standard,
            layer_range.start,
            &budget_guard,
            None,
        ))
    }

    fn load_frontier_dist(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
        dist: Option<&crate::dist::DistContext>,
    ) -> Result<Self> {
        let _alloc_guard = super::linux_alloc::LinuxLoadAllocGuard::enter();
        let budget_guard = dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts));
        let is_pp = dist.is_some_and(|d| d.is_pp());
        let pp_rank = dist.map_or(0, |d| d.rank());
        let pp_ws = dist.map_or(1, |d| d.world_size());
        let layer_offset = dist
            .filter(|d| d.is_pp())
            .map_or(0, |d| d.layer_range.start);
        let need_embed =
            !is_pp || pp_rank == 0 || (pp_rank + 1 == pp_ws && cfg.tie_word_embeddings);
        let need_output = !is_pp || pp_rank + 1 == pp_ws;

        let mut total_gpu_bytes = 0u64;
        let (token_embd, output) = dev.with_persistent_allocations(|| -> Result<_> {
            let token_embd = if !need_embed {
                WeightMatrix::F32 {
                    buf: dev.zeros_f32(1),
                    rows: 1,
                    cols: 1,
                }
            } else if let Some(d) = dist
                && d.vocab_sharded
                && matches!(
                    cfg.arch,
                    ModelArch::MiniMaxM3
                        | ModelArch::Hy4Flash
                        | ModelArch::Inkling2
                        | ModelArch::Inkling2Loop
                        | ModelArch::Ernie55
                        | ModelArch::NemoChonk
                )
            {
                let info = gguf.tensor_info("token_embd.weight")?;
                let (rows, cols) = info.matrix_shape()?;
                let dt = info.ggml_type.to_dtype()?;
                let raw = gguf.tensor_bytes("token_embd.weight")?;
                let rb = dt.row_bytes(cols)?;
                assert!(d.vocab_offset + d.local_vocab <= rows);
                let mut bf_bytes = Vec::with_capacity(d.local_vocab * cols * 2);
                let mut tmp = vec![0.0f32; cols];
                for r in d.vocab_offset..d.vocab_offset + d.local_vocab {
                    dubu_core::dequantize_row(dt, &raw[r * rb..(r + 1) * rb], &mut tmp)?;
                    for &v in &tmp {
                        bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                }
                let buf = dev.create_u32_from_vec_u8(bf_bytes);
                let m = WeightMatrix::Bf16Packed {
                    buf,
                    rows: d.local_vocab,
                    cols,
                };
                total_gpu_bytes += m.gpu_bytes();
                m
            } else {
                crate::arch::load_matrix(
                    dev,
                    gguf,
                    "token_embd.weight",
                    opts,
                    &mut total_gpu_bytes,
                )?
            };
            let output = if !need_output {
                None
            } else if cfg.tie_word_embeddings {
                if let Some(d) = dist
                    && d.vocab_sharded
                    && cfg.arch == ModelArch::Gemma4
                {
                    let out_p = slice_prepared_rows(
                        gguf,
                        "token_embd.weight",
                        d.vocab_offset,
                        d.local_vocab,
                        opts.repack_soa,
                    )?;
                    let out_m = crate::weights::upload_matrix(dev, out_p);
                    total_gpu_bytes += out_m.gpu_bytes();
                    Some(out_m)
                } else {
                    None
                }
            } else {
                let out_p = if let Some(d) = dist
                    && d.vocab_sharded
                    && matches!(
                        cfg.arch,
                        ModelArch::MiniMaxM3
                            | ModelArch::Hy4Flash
                            | ModelArch::Inkling2
                            | ModelArch::Inkling2Loop
                            | ModelArch::Ernie55
                    ) {
                    slice_prepared_rows(
                        gguf,
                        "output.weight",
                        d.vocab_offset,
                        d.local_vocab,
                        opts.repack_soa,
                    )?
                } else {
                    crate::weights::prepare_matrix_from_gguf(
                        gguf,
                        "output.weight",
                        opts.repack_soa,
                    )?
                };
                let out_m = crate::weights::upload_matrix(dev, out_p);
                total_gpu_bytes += out_m.gpu_bytes();
                Some(out_m)
            };
            Ok((token_embd, output))
        })?;
        let output_norm = if need_output && gguf.tensors.contains_key("output_norm.weight") {
            crate::arch::load_vec(dev, gguf, "output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(cfg.hidden_size)
        };

        let variant = match cfg.arch {
            ModelArch::Qwen4 => {
                ModelWeightsVariant::Qwen4(Box::new(crate::arch::qwen4::load_qwen4_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?))
            }
            ModelArch::Gemma4 => ModelWeightsVariant::Gemma4(Box::new(
                crate::arch::gemma4::load_gemma4_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::DeepSeekV41 => ModelWeightsVariant::DeepSeekV41(Box::new(
                crate::arch::deepseek41::load_deepseek41_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::Inkling2 | ModelArch::Inkling2Loop => ModelWeightsVariant::Inkling2(
                Box::new(crate::arch::inkling2::load_inkling2_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?),
            ),
            ModelArch::MiniMaxM3 => ModelWeightsVariant::MiniMaxM3(Box::new(
                crate::arch::minimax_m3::load_minimax_m3_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::Hy4Flash => ModelWeightsVariant::Hy4Flash(Box::new(
                crate::arch::hy4_flash::load_hy4_flash_weights_with_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                    dist,
                )?,
            )),
            ModelArch::Ernie55 => ModelWeightsVariant::Ernie55(Box::new(
                crate::arch::ernie55::load_ernie55_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::NemoChonk => ModelWeightsVariant::NemoChonk(Box::new(
                crate::arch::nemochonk::load_nemochonk_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                    dist,
                )?,
            )),
            ModelArch::MuseGlimmer => ModelWeightsVariant::MuseGlimmer(Box::new(
                crate::arch::muse_glimmer::load_muse_glimmer_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            _ => unreachable!(),
        };

        Ok(Self::finish_load(
            token_embd,
            Vec::new(),
            output_norm,
            output,
            total_gpu_bytes,
            variant,
            layer_offset,
            &budget_guard,
            None,
        ))
    }
}
