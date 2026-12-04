use std::path::PathBuf;

use half::{bf16, f16};
use rayon::prelude::*;
use uma_core::{
    DType, UmaCacheFile, UmaCacheTensorData, f32_to_f16_bits, repack_q4_0, repack_q4_k,
    repack_q8_0_bytes, repack_q8_0_multi_bytes, write_uma_cache,
};
use uma_gguf::{GgmlType, GgufFile};
use uma_kernels::{GpuBuffer, UmaDevice};

use crate::config::{ModelArch, ModelConfig, ModelError, Result};
use crate::scratch::WeightMatrix;

#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Repack quantized matrices into UMA-aligned SoA layout (`qs` + pre-multiplied `scales_mins`).
    pub repack_soa: bool,
    /// Save/load `.uma-cache` file next to the GGUF so subsequent loads are zero-repack mmap.
    pub use_cache: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            repack_soa: true,
            use_cache: true,
        }
    }
}

pub struct ExpertWeights {
    pub gate: WeightMatrix,
    pub up: WeightMatrix,
    pub down: WeightMatrix,
}

#[allow(clippy::large_enum_variant)]
pub enum FfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    Moe {
        router: WeightMatrix,
        experts: Vec<ExpertWeights>,
    },
}

pub struct LayerWeights {
    pub attn_norm: GpuBuffer,
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub q_bias: Option<GpuBuffer>,
    pub k_bias: Option<GpuBuffer>,
    pub v_bias: Option<GpuBuffer>,
    pub q_norm: Option<GpuBuffer>,
    pub k_norm: Option<GpuBuffer>,
    pub o_proj: WeightMatrix,
    pub ffn_norm: GpuBuffer,
    pub ffn: FfnWeights,
}

pub enum ModelWeightsVariant {
    Standard,
    Qwen4(Box<crate::arch::qwen4::Qwen4Weights>),
    Gemma4(Box<crate::arch::gemma4::Gemma4Weights>),
    DeepSeekV41(Box<crate::arch::deepseek41::DeepSeekV41Weights>),
    Inkling2(Box<crate::arch::inkling2::Inkling2Weights>),
    MiniMaxM3(Box<crate::arch::minimax_m3::MiniMaxM3Weights>),
}

pub struct TransformerWeights {
    pub token_embd: WeightMatrix,
    pub layers: Vec<LayerWeights>,
    pub output_norm: GpuBuffer,
    pub output: Option<WeightMatrix>,
    pub total_gpu_bytes: u64,
    pub variant: ModelWeightsVariant,
}

pub(crate) struct PreparedTensor {
    name: String,
    dtype: DType,
    rows: usize,
    cols: usize,
    /// Word stream 1 (`f32` words, packed `f16` words, `qs` words, or direct `raw_u32`).
    words_a: Vec<u32>,
    /// Word stream 2 (`scales` or `scales_mins` for SoA).
    words_b: Vec<u32>,
    /// Zero-copy byte streams (used for parallel page-fault-free `Q8_0` upload).
    bytes_a: Vec<u8>,
    bytes_b: Vec<u8>,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    is_direct_q4k: bool,
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod linux_alloc {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const M_MMAP_THRESHOLD: core::ffi::c_int = -3;
    const M_TRIM_THRESHOLD: core::ffi::c_int = -1;
    static GUARD_DEPTH: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" {
        fn mallopt(param: core::ffi::c_int, value: core::ffi::c_int) -> core::ffi::c_int;
        fn malloc_trim(pad: usize) -> core::ffi::c_int;
    }

    pub struct LinuxLoadAllocGuard;

    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            if GUARD_DEPTH.fetch_add(1, Ordering::SeqCst) == 0 {
                unsafe {
                    let _ = mallopt(M_MMAP_THRESHOLD, 512 << 20);
                    let _ = mallopt(M_TRIM_THRESHOLD, -1);
                }
            }
            Self
        }
    }

    impl Drop for LinuxLoadAllocGuard {
        fn drop(&mut self) {
            if GUARD_DEPTH.fetch_sub(1, Ordering::SeqCst) == 1 {
                unsafe {
                    let _ = mallopt(M_MMAP_THRESHOLD, 128 << 10);
                    let _ = mallopt(M_TRIM_THRESHOLD, 128 << 10);
                    let _ = malloc_trim(0);
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
mod linux_alloc {
    pub struct LinuxLoadAllocGuard;
    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            Self
        }
    }
}

impl TransformerWeights {
    pub fn load(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
    ) -> Result<Self> {
        let _alloc_guard = linux_alloc::LinuxLoadAllocGuard::enter();
        if cfg.arch.is_frontier() {
            return Self::load_frontier(dev, gguf, cfg, opts);
        }
        let cache_path = cache_path_for(gguf);
        let cache = if opts.repack_soa && opts.use_cache && cache_path.exists() {
            UmaCacheFile::open(&cache_path)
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

        // Collect all 2D matrix tensor names to prepare/repack in parallel via Rayon.
        let mut matrix_names = vec!["token_embd.weight".to_owned()];
        if !cfg.tie_word_embeddings {
            matrix_names.push("output.weight".to_owned());
        }
        for l in 0..cfg.n_layers {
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

        let prepared: Vec<PreparedTensor> = if let Some(ref cfile) = cache {
            let mut map = std::collections::HashMap::with_capacity(cfile.header.tensors.len());
            for entry in &cfile.header.tensors {
                map.insert(entry.name.clone(), entry.clone());
            }
            matrix_names
                .par_iter()
                .map(|name| {
                    if let Some(entry) = map.get(name) {
                        let (qa, sb) = cfile.tensor_slices(entry)?;
                        let words_a: Vec<u32> = bytemuck::cast_slice(qa).to_vec();
                        let words_b: Vec<u32> = bytemuck::cast_slice(sb).to_vec();
                        let blocks_per_row = entry.cols / 32;
                        Ok(PreparedTensor {
                            name: name.clone(),
                            dtype: entry.dtype,
                            rows: entry.rows,
                            cols: entry.cols,
                            words_a,
                            words_b,
                            bytes_a: Vec::new(),
                            bytes_b: Vec::new(),
                            qs_row_stride_u32: entry.cols / 4,
                            scales_per_row_u32: blocks_per_row.div_ceil(2),
                            is_direct_q4k: false,
                        })
                    } else {
                        prepare_matrix_from_gguf(gguf, name, opts.repack_soa)
                    }
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let items = matrix_names
                .par_iter()
                .map(|name| prepare_matrix_from_gguf(gguf, name, opts.repack_soa))
                .collect::<Result<Vec<_>>>()?;

            if opts.repack_soa && opts.use_cache {
                let cache_tensors: Vec<UmaCacheTensorData<'_>> = items
                    .iter()
                    .filter(|t| {
                        matches!(t.dtype, DType::Q4_K | DType::Q4_0)
                            && !t.words_a.is_empty()
                            && !t.is_direct_q4k
                    })
                    .map(|t| UmaCacheTensorData {
                        name: t.name.clone(),
                        dtype: t.dtype,
                        rows: t.rows,
                        cols: t.cols,
                        qs: &t.words_a,
                        scales: &t.words_b,
                    })
                    .collect();
                if !cache_tensors.is_empty() {
                    let _ = write_uma_cache(&cache_path, gguf.fingerprint(), &cache_tensors);
                }
            }
            items
        };

        let mut uploaded: std::collections::HashMap<String, WeightMatrix> =
            std::collections::HashMap::with_capacity(prepared.len());
        for p in prepared {
            let wm = upload_matrix(dev, p);
            total_gpu_bytes += wm.gpu_bytes();
            uploaded.insert(matrix_names.remove(0), wm);
        }

        let mut take_mat = |name: &str| -> Result<WeightMatrix> {
            uploaded
                .remove(name)
                .ok_or_else(|| ModelError::Unsupported(format!("missing matrix {name}")))
        };

        let token_embd = take_mat("token_embd.weight")?;
        let output = if cfg.tie_word_embeddings {
            None
        } else {
            Some(take_mat("output.weight")?)
        };
        let output_norm = load_vec_f32("output_norm.weight", &mut total_gpu_bytes)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let attn_norm =
                load_vec_f32(&format!("blk.{l}.attn_norm.weight"), &mut total_gpu_bytes)?;
            let q_proj = take_mat(&format!("blk.{l}.attn_q.weight"))?;
            let k_proj = take_mat(&format!("blk.{l}.attn_k.weight"))?;
            let v_proj = take_mat(&format!("blk.{l}.attn_v.weight"))?;
            let o_proj = take_mat(&format!("blk.{l}.attn_output.weight"))?;
            let ffn_norm = load_vec_f32(&format!("blk.{l}.ffn_norm.weight"), &mut total_gpu_bytes)?;

            let q_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_q.bias")) {
                Some(load_vec_f32(
                    &format!("blk.{l}.attn_q.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let k_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_k.bias")) {
                Some(load_vec_f32(
                    &format!("blk.{l}.attn_k.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let v_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_v.bias")) {
                Some(load_vec_f32(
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

        Ok(Self {
            token_embd,
            layers,
            output_norm,
            output,
            total_gpu_bytes,
            variant: ModelWeightsVariant::Standard,
        })
    }

    fn load_frontier(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
    ) -> Result<Self> {
        let _alloc_guard = linux_alloc::LinuxLoadAllocGuard::enter();
        let mut total_gpu_bytes = 0u64;
        let (token_embd, output) = dev.with_persistent_allocations(|| -> Result<_> {
            let token_embd = crate::arch::load_matrix(
                dev,
                gguf,
                "token_embd.weight",
                opts,
                &mut total_gpu_bytes,
            )?;
            let output = if cfg.tie_word_embeddings {
                None
            } else {
                Some(crate::arch::load_matrix(
                    dev,
                    gguf,
                    "output.weight",
                    opts,
                    &mut total_gpu_bytes,
                )?)
            };
            Ok((token_embd, output))
        })?;
        let output_norm = if gguf.tensors.contains_key("output_norm.weight") {
            crate::arch::load_vec(dev, gguf, "output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(cfg.hidden_size)
        };

        let variant = match cfg.arch {
            ModelArch::Qwen4 => ModelWeightsVariant::Qwen4(Box::new(
                crate::arch::qwen4::load_qwen4_weights(dev, gguf, cfg, opts, &mut total_gpu_bytes)?,
            )),
            ModelArch::Gemma4 => {
                ModelWeightsVariant::Gemma4(Box::new(crate::arch::gemma4::load_gemma4_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                )?))
            }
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
                Box::new(crate::arch::inkling2::load_inkling2_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                )?),
            ),
            ModelArch::MiniMaxM3 => ModelWeightsVariant::MiniMaxM3(Box::new(
                crate::arch::minimax_m3::load_minimax_m3_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                )?,
            )),
            _ => unreachable!(),
        };

        Ok(Self {
            token_embd,
            layers: Vec::new(),
            output_norm,
            output,
            total_gpu_bytes,
            variant,
        })
    }
}

pub(crate) fn cache_path_for(gguf: &GgufFile) -> PathBuf {
    let mut p = gguf.path.clone();
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    p.set_file_name(format!("{name}.uma-cache"));
    p
}

pub(crate) fn read_f32_vector(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes(name)?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, c) in raw[..n * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "1D vector {name} has unsupported type {other:?}"
            )));
        }
    }
    Ok(out)
}

pub(crate) fn prepare_matrix_from_gguf(
    gguf: &GgufFile,
    name: &str,
    repack_soa: bool,
) -> Result<PreparedTensor> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let raw = gguf.tensor_bytes(name)?;
    prepare_raw_slice(name, info.ggml_type, rows, cols, raw, repack_soa)
}

pub(crate) fn prepare_raw_slice(
    name: &str,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    raw: &[u8],
    repack_soa: bool,
) -> Result<PreparedTensor> {
    let dtype = ggml_type.to_dtype()?;

    match dtype {
        DType::F32 => {
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(PreparedTensor {
                name: name.to_owned(),
                dtype: DType::F32,
                rows,
                cols,
                words_a: words,
                words_b: Vec::new(),
                bytes_a: Vec::new(),
                bytes_b: Vec::new(),
                qs_row_stride_u32: 0,
                scales_per_row_u32: 0,
                is_direct_q4k: false,
            })
        }
        DType::F16 => {
            if !cols.is_multiple_of(2) {
                // Convert odd-col F16 to F32 for simplicity.
                let words: Vec<u32> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32().to_bits())
                    .collect();
                return Ok(PreparedTensor {
                    name: name.to_owned(),
                    dtype: DType::F32,
                    rows,
                    cols,
                    words_a: words,
                    words_b: Vec::new(),
                    bytes_a: Vec::new(),
                    bytes_b: Vec::new(),
                    qs_row_stride_u32: 0,
                    scales_per_row_u32: 0,
                    is_direct_q4k: false,
                });
            }
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(PreparedTensor {
                name: name.to_owned(),
                dtype: DType::F16,
                rows,
                cols,
                words_a: words,
                words_b: Vec::new(),
                bytes_a: Vec::new(),
                bytes_b: Vec::new(),
                qs_row_stride_u32: 0,
                scales_per_row_u32: 0,
                is_direct_q4k: false,
            })
        }
        DType::BF16 => {
            // Convert BF16 weights to packed F16 on load for fast portable GPU execution.
            let mut words = Vec::with_capacity((rows * cols) / 2);
            for pair in raw.as_chunks::<4>().0 {
                let v0 = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
                let v1 = bf16::from_le_bytes([pair[2], pair[3]]).to_f32();
                let packed = (f32_to_f16_bits(v0) as u32) | ((f32_to_f16_bits(v1) as u32) << 16);
                words.push(packed);
            }
            Ok(PreparedTensor {
                name: name.to_owned(),
                dtype: DType::F16,
                rows,
                cols,
                words_a: words,
                words_b: Vec::new(),
                bytes_a: Vec::new(),
                bytes_b: Vec::new(),
                qs_row_stride_u32: 0,
                scales_per_row_u32: 0,
                is_direct_q4k: false,
            })
        }
        DType::Q4_0 => {
            let rep = repack_q4_0(raw, rows, cols)?;
            Ok(PreparedTensor {
                name: name.to_owned(),
                dtype: DType::Q4_0,
                rows,
                cols,
                words_a: rep.qs,
                words_b: rep.scales,
                bytes_a: Vec::new(),
                bytes_b: Vec::new(),
                qs_row_stride_u32: 0,
                scales_per_row_u32: rep.scales_per_row_u32,
                is_direct_q4k: false,
            })
        }
        DType::Q8_0 => {
            let rep = repack_q8_0_bytes(raw, rows, cols, true)?;
            Ok(PreparedTensor {
                name: name.to_owned(),
                dtype: DType::Q8_0,
                rows,
                cols,
                words_a: Vec::new(),
                words_b: Vec::new(),
                bytes_a: rep.qs,
                bytes_b: rep.scales,
                qs_row_stride_u32: rep.qs_row_stride_u32,
                scales_per_row_u32: rep.scales_per_row_u32,
                is_direct_q4k: false,
            })
        }
        DType::Q4_K => {
            if repack_soa {
                let rep = repack_q4_k(raw, rows, cols)?;
                Ok(PreparedTensor {
                    name: name.to_owned(),
                    dtype: DType::Q4_K,
                    rows,
                    cols,
                    words_a: rep.qs,
                    words_b: rep.scales_mins,
                    bytes_a: Vec::new(),
                    bytes_b: Vec::new(),
                    qs_row_stride_u32: 0,
                    scales_per_row_u32: 0,
                    is_direct_q4k: false,
                })
            } else {
                let pad = (4 - (raw.len() % 4)) % 4;
                let mut words = Vec::with_capacity((raw.len() + pad) / 4);
                for c in raw.chunks(4) {
                    let mut b = [0u8; 4];
                    b[..c.len()].copy_from_slice(c);
                    words.push(u32::from_le_bytes(b));
                }
                Ok(PreparedTensor {
                    name: name.to_owned(),
                    dtype: DType::Q4_K,
                    rows,
                    cols,
                    words_a: words,
                    words_b: Vec::new(),
                    bytes_a: Vec::new(),
                    bytes_b: Vec::new(),
                    qs_row_stride_u32: 0,
                    scales_per_row_u32: 0,
                    is_direct_q4k: true,
                })
            }
        }
        DType::Q6_K => {
            // Dequantize Q6_K to packed F16 for clean execution (typically only lm_head or small tensors).
            let row_bytes = DType::Q6_K.row_bytes(cols)?;
            let mut f32_row = vec![0.0f32; cols];
            let mut words = Vec::with_capacity((rows * cols) / 2);
            for r in 0..rows {
                uma_core::dequantize_q6_k_row(
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    &mut f32_row,
                )?;
                for pair in f32_row.as_chunks::<2>().0 {
                    let packed = (f32_to_f16_bits(pair[0]) as u32)
                        | ((f32_to_f16_bits(pair[1]) as u32) << 16);
                    words.push(packed);
                }
            }
            Ok(PreparedTensor {
                name: name.to_owned(),
                dtype: DType::F16,
                rows,
                cols,
                words_a: words,
                words_b: Vec::new(),
                bytes_a: Vec::new(),
                bytes_b: Vec::new(),
                qs_row_stride_u32: 0,
                scales_per_row_u32: 0,
                is_direct_q4k: false,
            })
        }
    }
}

pub(crate) fn upload_matrix(dev: &UmaDevice, p: PreparedTensor) -> WeightMatrix {
    match p.dtype {
        DType::F32 => WeightMatrix::F32 {
            buf: dev.create_u32(&p.words_a),
            rows: p.rows,
            cols: p.cols,
        },
        DType::F16 => WeightMatrix::F16Packed {
            buf: dev.create_u32(&p.words_a),
            rows: p.rows,
            cols: p.cols,
        },
        DType::Q4_0 => WeightMatrix::Q4_0SoA {
            qs: dev.create_u32(&p.words_a),
            scales: dev.create_u32(&p.words_b),
            rows: p.rows,
            cols: p.cols,
            scales_per_row_u32: p.scales_per_row_u32,
        },
        DType::Q8_0 => {
            let (qs, scales) = if !p.bytes_a.is_empty() {
                (
                    dev.create_u32_from_vec_u8(p.bytes_a),
                    dev.create_u32_from_vec_u8(p.bytes_b),
                )
            } else {
                (dev.create_u32(&p.words_a), dev.create_u32(&p.words_b))
            };
            WeightMatrix::Q8_0SoA {
                qs,
                scales,
                rows: p.rows,
                cols: p.cols,
                qs_row_stride_u32: if p.qs_row_stride_u32 > 0 {
                    p.qs_row_stride_u32
                } else {
                    p.cols / 4
                },
                scales_per_row_u32: p.scales_per_row_u32,
            }
        }
        DType::Q4_K => {
            if p.is_direct_q4k {
                WeightMatrix::Q4KDirect {
                    raw_u32: dev.create_u32(&p.words_a),
                    rows: p.rows,
                    cols: p.cols,
                }
            } else {
                WeightMatrix::Q4KSoA {
                    qs: dev.create_u32(&p.words_a),
                    scales_mins: dev.create_u32(&p.words_b),
                    rows: p.rows,
                    cols: p.cols,
                }
            }
        }
        DType::BF16 | DType::Q6_K => unreachable!("converted during prepare_matrix_from_gguf"),
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn prepare_qkv_or_merge(
    gguf: &GgufFile,
    q_name: &str,
    k_name: Option<&str>,
    v_name: Option<&str>,
    opts: &LoadOptions,
) -> Result<(
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    bool,
)> {
    let q_info = gguf.tensor_info(q_name)?;
    let (q_rows, q_cols) = q_info.matrix_shape()?;
    let Some(kn) = k_name.filter(|n| gguf.tensors.contains_key(*n)) else {
        let q_raw = gguf.tensor_bytes(q_name)?;
        let q_prep = prepare_raw_slice(
            q_name,
            q_info.ggml_type,
            q_rows,
            q_cols,
            q_raw,
            opts.repack_soa,
        )?;
        return Ok((None, Some(q_prep), None, None, true));
    };

    let k_info = gguf.tensor_info(kn)?;
    let (k_rows, k_cols) = k_info.matrix_shape()?;
    let v_meta = if let Some(vn) = v_name.filter(|n| gguf.tensors.contains_key(*n)) {
        let vi = gguf.tensor_info(vn)?;
        let (vr, vc) = vi.matrix_shape()?;
        Some((vn, vi, vr, vc))
    } else {
        None
    };
    let tie_k_v = v_meta.is_none();

    if opts.repack_soa
        && q_info.ggml_type == GgmlType::Q8_0
        && k_info.ggml_type == GgmlType::Q8_0
        && k_cols == q_cols
        && v_meta
            .as_ref()
            .is_none_or(|(_, vi, _, vc)| vi.ggml_type == GgmlType::Q8_0 && *vc == q_cols)
    {
        let q_raw = gguf.tensor_bytes(q_name)?;
        let k_raw = gguf.tensor_bytes(kn)?;
        let mut parts = Vec::with_capacity(3);
        parts.push((q_raw, q_rows));
        parts.push((k_raw, k_rows));
        if let Some((vn, _, vr, _)) = v_meta {
            parts.push((gguf.tensor_bytes(vn)?, vr));
        }
        let rep = repack_q8_0_multi_bytes(&parts, q_cols, true)?;
        let merged = PreparedTensor {
            name: format!("{q_name}+qkv"),
            dtype: DType::Q8_0,
            rows: rep.rows,
            cols: rep.cols,
            words_a: Vec::new(),
            words_b: Vec::new(),
            bytes_a: rep.qs,
            bytes_b: rep.scales,
            qs_row_stride_u32: rep.qs_row_stride_u32,
            scales_per_row_u32: rep.scales_per_row_u32,
            is_direct_q4k: false,
        };
        return Ok((Some(merged), None, None, None, tie_k_v));
    }

    let load_prep = |name: &str| -> Result<PreparedTensor> {
        let info = gguf.tensor_info(name)?;
        let (rows, cols) = info.matrix_shape()?;
        let raw = gguf.tensor_bytes(name)?;
        prepare_raw_slice(name, info.ggml_type, rows, cols, raw, opts.repack_soa)
    };

    let q_prep = load_prep(q_name)?;
    let k_prep = load_prep(kn)?;
    let v_prep = if let Some((vn, _, _, _)) = v_meta {
        Some(load_prep(vn)?)
    } else {
        None
    };

    let can_merge = opts.repack_soa
        && matches!(q_prep.dtype, DType::Q4_0)
        && k_prep.dtype == q_prep.dtype
        && !q_prep.words_b.is_empty()
        && !k_prep.words_b.is_empty()
        && q_prep.cols == k_prep.cols
        && q_prep.scales_per_row_u32 == k_prep.scales_per_row_u32
        && v_prep.as_ref().is_none_or(|vp| {
            vp.dtype == q_prep.dtype
                && !vp.words_b.is_empty()
                && vp.cols == q_prep.cols
                && vp.scales_per_row_u32 == q_prep.scales_per_row_u32
        });

    if can_merge {
        let v_a_len = v_prep.as_ref().map_or(0, |vp| vp.words_a.len());
        let v_b_len = v_prep.as_ref().map_or(0, |vp| vp.words_b.len());
        let mut total_rows = q_prep.rows + k_prep.rows;
        let mut words_a = Vec::with_capacity(q_prep.words_a.len() + k_prep.words_a.len() + v_a_len);
        words_a.extend_from_slice(&q_prep.words_a);
        words_a.extend_from_slice(&k_prep.words_a);
        let mut words_b = Vec::with_capacity(q_prep.words_b.len() + k_prep.words_b.len() + v_b_len);
        words_b.extend_from_slice(&q_prep.words_b);
        words_b.extend_from_slice(&k_prep.words_b);
        if let Some(vp) = v_prep {
            total_rows += vp.rows;
            words_a.extend_from_slice(&vp.words_a);
            words_b.extend_from_slice(&vp.words_b);
        }
        let merged = PreparedTensor {
            name: format!("{q_name}+qkv"),
            dtype: q_prep.dtype,
            rows: total_rows,
            cols: q_prep.cols,
            words_a,
            words_b,
            bytes_a: Vec::new(),
            bytes_b: Vec::new(),
            qs_row_stride_u32: 0,
            scales_per_row_u32: q_prep.scales_per_row_u32,
            is_direct_q4k: false,
        };
        Ok((Some(merged), None, None, None, tie_k_v))
    } else {
        Ok((None, Some(q_prep), Some(k_prep), v_prep, tie_k_v))
    }
}
