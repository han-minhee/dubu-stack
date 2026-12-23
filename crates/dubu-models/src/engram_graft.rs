//! Pure-Rust runtime for post-hoc cross-architecture Layer-1 Engram conditional memory grafts.
//!
//! Supports `bline-engram-graft-v1` safetensors adapters paired with DeepSeek-V4.1-Flash-1214
//! MXFP8 (`F8_E4M3` + `F8_E8M0`) `.dubu` lookup tables streamed via [`HostEmbeddingTable`].

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dubu_core::{ShardFile, SsdOffloadConfig, SsdOffloadStats};
use dubu_kernels::{Device, GpuBuffer, norm};
use half::{bf16, f16};
use serde_json::Value;

use crate::arch::{HostEmbeddingTable, RowPrefetchHandle, engram_graft_sparse_gate_add};
use crate::config::{ModelConfig, ModelError, Result};
use crate::scratch::{ExecutionScratch, WeightMatrix};

/// Configuration for loading a post-hoc Layer-1 Engram graft adapter and donor table.
#[derive(Debug, Clone)]
pub struct EngramGraftSpec {
    pub adapter_path: PathBuf,
    pub table_path: PathBuf,
    pub donor_tokenizer_path: Option<PathBuf>,
    pub alpha: f32,
    pub tau_override: Option<f32>,
    pub shuffle: bool,
    pub shuffle_seed: u64,
    pub layer_idx: usize,
}

impl EngramGraftSpec {
    pub const DEFAULT_SHUFFLE_SEED: u64 = 0x5EED_CAFE_2026_1223;
}

/// Abstract plain-text donor tokenizer injected by `dubu-engine` (keeps `dubu-models` acyclic).
pub trait DonorTokenizer: Send + Sync {
    fn encode_plain(&self, text: &str) -> Vec<u32>;
}

/// RFC 3629 causal byte-to-UTF-8 suffix window with incomplete-codepoint holdback.
#[derive(Debug, Clone)]
pub struct CausalUtf8Bridge {
    max_bytes: usize,
    win: Vec<u8>,
    pend: Vec<u8>,
}

impl CausalUtf8Bridge {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(4),
            win: Vec::with_capacity(max_bytes.max(4)),
            pend: Vec::with_capacity(4),
        }
    }

    pub fn reset(&mut self) {
        self.win.clear();
        self.pend.clear();
    }

    #[inline]
    fn exp_len(lead: u8) -> usize {
        if lead <= 0x7F {
            1
        } else if (0xC2..=0xDF).contains(&lead) {
            2
        } else if (0xE0..=0xEF).contains(&lead) {
            3
        } else if (0xF0..=0xF4).contains(&lead) {
            4
        } else {
            0
        }
    }

    #[inline]
    fn valid_cont(pend: &[u8], b: u8) -> bool {
        if !(0x80..=0xBF).contains(&b) {
            return false;
        }
        if pend.len() == 1 {
            let lead = pend[0];
            if (lead == 0xE0 && b < 0xA0) || (lead == 0xED && b > 0x9F) {
                return false;
            }
            if (lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b > 0x8F) {
                return false;
            }
        }
        true
    }

    /// Feed one token's raw bytes and return the current valid UTF-8 suffix window, if complete.
    pub fn step(&mut self, token_bytes: &[u8]) -> Option<String> {
        for &b in token_bytes {
            if self.pend.is_empty() {
                let n = Self::exp_len(b);
                if n == 1 {
                    self.win.push(b);
                } else if n > 1 {
                    self.pend.push(b);
                } else {
                    self.win.clear();
                }
            } else if Self::valid_cont(&self.pend, b) {
                self.pend.push(b);
                if self.pend.len() == Self::exp_len(self.pend[0]) {
                    self.win.extend_from_slice(&self.pend);
                    self.pend.clear();
                }
            } else {
                self.pend.clear();
                self.win.clear();
                let n = Self::exp_len(b);
                if n == 1 {
                    self.win.push(b);
                } else if n > 1 {
                    self.pend.push(b);
                }
            }
        }
        if self.win.len() > self.max_bytes {
            let mut cut = self.win.len() - self.max_bytes;
            while cut < self.win.len() && (self.win[cut] & 0xC0) == 0x80 {
                cut += 1;
            }
            self.win.drain(..cut);
        }
        if !self.pend.is_empty() || self.win.is_empty() {
            return None;
        }
        std::str::from_utf8(&self.win).ok().map(str::to_owned)
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// DeepSeek-V4.1 Layer-1 exact 24-head signed multiplicative-XOR rolling hasher.
#[derive(Debug, Clone)]
pub struct DeepSeekL1Hasher {
    pub primes: [u64; 24],
    pub offsets: [u64; 24],
    pub mult: [u64; 4],
    pub pad_id: u32,
    pub token_map: Vec<i32>,
    pub shuffle: bool,
    pub shuffle_seed: u64,
}

impl DeepSeekL1Hasher {
    pub fn from_shard_metadata(metadata: &Value, shuffle: bool, shuffle_seed: u64) -> Result<Self> {
        let ds = metadata
            .get("config")
            .and_then(|v| v.get("frontier"))
            .and_then(|v| v.get("deepseek41"))
            .ok_or_else(|| {
                ModelError::Unsupported(
                    "engram table .dubu missing metadata_json.config.frontier.deepseek41".into(),
                )
            })?;

        let mult_arr = ds
            .get("engram_layer_multipliers")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_array())
            .or_else(|| ds.get("engram_multipliers").and_then(|v| v.as_array()))
            .ok_or_else(|| {
                ModelError::Unsupported("engram metadata missing layer multipliers".into())
            })?;
        if mult_arr.len() < 4 {
            return Err(ModelError::Unsupported(format!(
                "expected >= 4 engram multipliers, got {}",
                mult_arr.len()
            )));
        }
        let mut mult = [0u64; 4];
        for (i, slot) in mult.iter_mut().enumerate() {
            *slot = mult_arr[i].as_u64().ok_or_else(|| {
                ModelError::Unsupported(format!("invalid engram multiplier at index {i}"))
            })?;
        }

        let prime_arr = ds
            .get("engram_layer_vocab_sizes")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_array())
            .or_else(|| ds.get("engram_vocab_sizes").and_then(|v| v.as_array()))
            .ok_or_else(|| {
                ModelError::Unsupported("engram metadata missing layer vocab sizes".into())
            })?;
        if prime_arr.len() < 24 {
            return Err(ModelError::Unsupported(format!(
                "expected >= 24 engram primes, got {}",
                prime_arr.len()
            )));
        }
        let mut primes = [0u64; 24];
        let mut offsets = [0u64; 24];
        let mut run = 0u64;
        for i in 0..24 {
            let p = prime_arr[i].as_u64().filter(|&v| v > 0).ok_or_else(|| {
                ModelError::Unsupported(format!("invalid engram prime at index {i}"))
            })?;
            primes[i] = p;
            offsets[i] = run;
            run = run.saturating_add(p);
        }

        let pad_id = ds
            .get("engram_eos_token")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                ModelError::Unsupported("engram metadata missing engram_eos_token".into())
            })? as u32;

        let map_arr = ds
            .get("engram_token_map")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                ModelError::Unsupported("engram metadata missing engram_token_map".into())
            })?;
        let mut token_map = Vec::with_capacity(map_arr.len());
        for (i, v) in map_arr.iter().enumerate() {
            let mapped = v.as_i64().ok_or_else(|| {
                ModelError::Unsupported(format!("invalid engram_token_map entry at {i}"))
            })? as i32;
            token_map.push(mapped);
        }

        Ok(Self {
            primes,
            offsets,
            mult,
            pad_id,
            token_map,
            shuffle,
            shuffle_seed,
        })
    }

    /// Hash compressed donor token IDs into 24 Layer-1 table row indices.
    ///
    /// Uses signed 64-bit Euclidean remainder `(rolling as i64).rem_euclid(prime as i64)` to
    /// match Python's `%` semantics in `run_engram_pytorch.py::Layer1EngramReader.hash_window`.
    pub fn hash_donor_tokens(&self, donor_ids: &[u32]) -> Option<[u32; 24]> {
        if donor_ids.is_empty() {
            return None;
        }
        let pos = donor_ids.len() - 1;
        let map_id = |id: u32| -> i32 { self.token_map.get(id as usize).copied().unwrap_or(-1) };
        let first_comp = map_id(donor_ids[0]);
        let mut tok = [0u64; 4];
        let mut blocked = false;
        for (s, slot) in tok.iter_mut().enumerate() {
            let src = if pos >= s {
                map_id(donor_ids[pos - s])
            } else {
                first_comp
            };
            blocked = blocked || (pos < s) || (src == -1);
            *slot = if blocked {
                self.pad_id as u64
            } else {
                src as u64
            };
        }

        let mut rolling = tok[0].wrapping_mul(self.mult[0]);
        let mut out = [0u32; 24];
        for i in 1..4 {
            rolling ^= tok[i].wrapping_mul(self.mult[i]);
            let sr = rolling as i64;
            let b0 = (i - 1) * 8;
            for h in 0..8 {
                let p = self.primes[b0 + h] as i64;
                let mut idx = sr.rem_euclid(p) as u64;
                if self.shuffle {
                    let mixed = idx
                        ^ self.shuffle_seed
                        ^ ((b0 + h) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    idx = splitmix64(mixed) % (p as u64);
                }
                out[b0 + h] = (idx + self.offsets[b0 + h]) as u32;
            }
        }
        Some(out)
    }
}

/// Active async prefetch handle launched before Layer 0 executes.
pub struct EngramPrefetch {
    valid_positions: Vec<usize>,
    valid_mask: Vec<f32>,
    tokens: Vec<u32>,
    handle: Option<RowPrefetchHandle>,
    n_heads: usize,
    row_dim: usize,
    first_hids: Option<[u32; 24]>,
}

/// Device-resident Layer-1 Engram graft adapter + SSD-backed donor lookup table.
pub struct EngramGraftRuntime {
    pub layer_idx: usize,
    pub d_engram: usize,
    pub hidden_size: usize,
    pub eps: f32,
    pub tau: f32,
    pub gamma: f32,
    pub gate_bias: f32,
    pub alpha: f32,
    pub inv_sqrt_d: f32,
    pub adapter_gpu_bytes: u64,
    pub bos_id: Option<u32>,
    pub norm_e: GpuBuffer,
    pub norm_h: GpuBuffer,
    pub norm_k: GpuBuffer,
    pub w_val: WeightMatrix,
    pub w_key: WeightMatrix,
    table: HostEmbeddingTable,
    hasher: DeepSeekL1Hasher,
    donor_tok: Arc<dyn DonorTokenizer>,
    recipient_id_to_bytes: Vec<Option<Vec<u8>>>,
    total_steps: AtomicU64,
    valid_tokens: AtomicU64,
    debug_level: u8,
}

fn read_st_header(bytes: &[u8]) -> Result<(Value, usize)> {
    if bytes.len() < 8 {
        return Err(ModelError::Unsupported(
            "truncated engram graft safetensors header".into(),
        ));
    }
    let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let end = 8usize
        .checked_add(hlen)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| {
            ModelError::Unsupported("engram graft safetensors header exceeds file length".into())
        })?;
    let val: Value = serde_json::from_slice(&bytes[8..end]).map_err(|e| {
        ModelError::Unsupported(format!("invalid engram graft safetensors JSON header: {e}"))
    })?;
    Ok((val, end))
}

fn extract_st_tensor<'a>(
    header: &'a Value,
    data: &'a [u8],
    base: usize,
    name: &str,
) -> Result<(&'a str, Vec<usize>, &'a [u8])> {
    let entry = header.get(name).and_then(Value::as_object).ok_or_else(|| {
        ModelError::Unsupported(format!("engram graft adapter missing tensor '{name}'"))
    })?;
    let dtype = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| {
        ModelError::Unsupported(format!("engram graft tensor '{name}' missing dtype"))
    })?;
    let shape: Vec<usize> = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ModelError::Unsupported(format!("engram graft tensor '{name}' missing shape"))
        })?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| ModelError::Unsupported(format!("invalid shape dim in '{name}'")))
                .map(|d| d as usize)
        })
        .collect::<Result<Vec<_>>>()?;
    let offs = entry
        .get("data_offsets")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| {
            ModelError::Unsupported(format!(
                "engram graft tensor '{name}' missing valid data_offsets"
            ))
        })?;
    let s0 = offs[0]
        .as_u64()
        .ok_or_else(|| ModelError::Unsupported(format!("invalid start offset in '{name}'")))?
        as usize;
    let s1 = offs[1]
        .as_u64()
        .ok_or_else(|| ModelError::Unsupported(format!("invalid end offset in '{name}'")))?
        as usize;
    let lo = base
        .checked_add(s0)
        .ok_or_else(|| ModelError::Unsupported(format!("offset overflow in '{name}'")))?;
    let hi = base
        .checked_add(s1)
        .ok_or_else(|| ModelError::Unsupported(format!("offset overflow in '{name}'")))?;
    if hi > data.len() || lo > hi {
        return Err(ModelError::Unsupported(format!(
            "tensor '{name}' offsets [{lo}, {hi}) out of bounds (file len {})",
            data.len()
        )));
    }
    Ok((dtype, shape, &data[lo..hi]))
}

fn decode_st_to_f32(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        "BF16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        "F16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(ModelError::Unsupported(format!(
            "unsupported dtype '{other}' for engram graft tensor '{name}'"
        ))),
    }
}

fn encode_st_to_bf16_bytes(dtype: &str, raw: &[u8], name: &str) -> Result<Vec<u8>> {
    match dtype {
        "BF16" => Ok(raw.to_vec()),
        "F32" | "F16" => {
            let vals = decode_st_to_f32(dtype, raw, name)?;
            let mut out = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(ModelError::Unsupported(format!(
            "unsupported matrix dtype '{other}' for engram graft tensor '{name}'"
        ))),
    }
}

fn upload_bf16_matrix(
    dev: &Device,
    dtype: &str,
    shape: &[usize],
    raw: &[u8],
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<WeightMatrix> {
    if shape.len() != 2 || shape[0] != expected_rows || shape[1] != expected_cols {
        return Err(ModelError::Unsupported(format!(
            "engram graft tensor '{name}' expected shape [{expected_rows}, {expected_cols}], got {shape:?}"
        )));
    }
    let bf_bytes = encode_st_to_bf16_bytes(dtype, raw, name)?;
    let buf = dev.create_u32_from_vec_u8(bf_bytes);
    Ok(WeightMatrix::Bf16Packed {
        buf,
        rows: expected_rows,
        cols: expected_cols,
    })
}

impl EngramGraftRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        dev: &Device,
        cfg: &ModelConfig,
        spec: &EngramGraftSpec,
        ssd_cfg: &SsdOffloadConfig,
        other_resident_bytes: u64,
        allocatable_uma_bytes: u64,
        donor_tok: Arc<dyn DonorTokenizer>,
        recipient_id_to_bytes: Vec<Option<Vec<u8>>>,
        bos_id: Option<u32>,
    ) -> Result<Self> {
        let shard = ShardFile::open(&spec.table_path)?;
        let table_tensor = format!("blk.{}.engram_embd.weight", spec.layer_idx);
        let table = HostEmbeddingTable::load_shard_opt_any_with_budget(
            &shard,
            &[table_tensor.as_str(), "blk.1.engram_embd.weight"],
            ssd_cfg,
            other_resident_bytes,
            allocatable_uma_bytes,
        )?
        .ok_or_else(|| {
            ModelError::Unsupported(format!(
                "engram table {} missing tensor '{table_tensor}' or 'blk.1.engram_embd.weight'",
                spec.table_path.display()
            ))
        })?;
        let hasher = DeepSeekL1Hasher::from_shard_metadata(
            &shard.header.metadata_json,
            spec.shuffle,
            spec.shuffle_seed,
        )?;
        let d_engram = 24usize * table.cols();
        let h = cfg.hidden_size;

        let st_bytes = std::fs::read(&spec.adapter_path).map_err(|e| {
            ModelError::Unsupported(format!(
                "failed to read engram graft adapter {}: {e}",
                spec.adapter_path.display()
            ))
        })?;
        let (header, data_base) = read_st_header(&st_bytes)?;
        let meta_tau = header
            .get("__metadata__")
            .and_then(|m| m.get("calibrated_tau"))
            .and_then(Value::as_str)
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.40);
        let tau = spec.tau_override.unwrap_or(meta_tau);
        let eps = 1e-5f32;

        let load_f32_vec = |name: &str, expected_len: usize| -> Result<Vec<f32>> {
            let (dt, shape, raw) = extract_st_tensor(&header, &st_bytes, data_base, name)?;
            let vals = decode_st_to_f32(dt, raw, name)?;
            if vals.len() != expected_len {
                return Err(ModelError::Unsupported(format!(
                    "engram graft tensor '{name}' expected {expected_len} elements (shape {shape:?}), got {}",
                    vals.len()
                )));
            }
            Ok(vals)
        };

        let norm_e_v = load_f32_vec("layer1.engram_graft.norm_e.weight", d_engram)?;
        let norm_h_v = load_f32_vec("layer1.engram_graft.norm_h.weight", h)?;
        let norm_k_v = load_f32_vec("layer1.engram_graft.norm_k.weight", h)?;
        let gate_bias = load_f32_vec("layer1.engram_graft.gate_bias", 1)?[0];
        let gamma = load_f32_vec("layer1.engram_graft.gamma", 1)?[0];

        let (wv_dt, wv_shape, wv_raw) = extract_st_tensor(
            &header,
            &st_bytes,
            data_base,
            "layer1.engram_graft.w_val.weight",
        )?;
        let (wk_dt, wk_shape, wk_raw) = extract_st_tensor(
            &header,
            &st_bytes,
            data_base,
            "layer1.engram_graft.w_key.weight",
        )?;

        let (norm_e, norm_h, norm_k, w_val, w_key) = dev.with_persistent_allocations(|| {
            let ne = dev.create_f32(&norm_e_v);
            let nh = dev.create_f32(&norm_h_v);
            let nk = dev.create_f32(&norm_k_v);
            let wv = upload_bf16_matrix(
                dev,
                wv_dt,
                &wv_shape,
                wv_raw,
                "layer1.engram_graft.w_val.weight",
                h,
                d_engram,
            )?;
            let wk = upload_bf16_matrix(
                dev,
                wk_dt,
                &wk_shape,
                wk_raw,
                "layer1.engram_graft.w_key.weight",
                h,
                d_engram,
            )?;
            Ok::<_, ModelError>((ne, nh, nk, wv, wk))
        })?;

        let adapter_gpu_bytes = norm_e.byte_len() as u64
            + norm_h.byte_len() as u64
            + norm_k.byte_len() as u64
            + w_val.gpu_bytes()
            + w_key.gpu_bytes();
        let debug_level = match std::env::var("DUBU_ENGRAM_GRAFT_DEBUG") {
            Ok(v) => v.trim().parse::<u8>().unwrap_or(1),
            Err(_) => 0,
        };

        tracing::info!(
            adapter = %spec.adapter_path.display(),
            table = %spec.table_path.display(),
            layer_idx = spec.layer_idx,
            d_engram,
            hidden_size = h,
            alpha = spec.alpha,
            tau,
            gamma,
            gate_bias,
            shuffle = spec.shuffle,
            ssd_offloaded = table.is_ssd_offloaded(),
            adapter_mib = adapter_gpu_bytes as f64 / (1024.0 * 1024.0),
            table_ram_mib = table.resident_ram_bytes() as f64 / (1024.0 * 1024.0),
            table_ssd_gib = table.ssd_offload_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            "loaded Layer-1 Engram graft runtime"
        );

        Ok(Self {
            layer_idx: spec.layer_idx,
            d_engram,
            hidden_size: h,
            eps,
            tau,
            gamma,
            gate_bias,
            alpha: spec.alpha,
            inv_sqrt_d: 1.0f32 / (h as f32).sqrt(),
            adapter_gpu_bytes,
            bos_id,
            norm_e,
            norm_h,
            norm_k,
            w_val,
            w_key,
            table,
            hasher,
            donor_tok,
            recipient_id_to_bytes,
            total_steps: AtomicU64::new(0),
            valid_tokens: AtomicU64::new(0),
            debug_level,
        })
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.alpha != 0.0
    }

    pub fn adapter_gpu_bytes(&self) -> u64 {
        self.adapter_gpu_bytes
    }

    pub fn table_resident_ram_bytes(&self) -> u64 {
        self.table.resident_ram_bytes()
    }

    pub fn table_ssd_offload_bytes(&self) -> u64 {
        self.table.ssd_offload_bytes()
    }

    pub fn ssd_stats(&self) -> Option<SsdOffloadStats> {
        self.table.stats()
    }

    pub fn total_steps(&self) -> u64 {
        self.total_steps.load(Ordering::Relaxed)
    }

    pub fn valid_tokens(&self) -> u64 {
        self.valid_tokens.load(Ordering::Relaxed)
    }

    /// Reconstruct causal UTF-8 window from `prev_history`, hash each token in `tokens`, and
    /// launch an async SSD row prefetch before Layer 0 runs.
    pub fn start_prefetch(&self, prev_history: &[u32], tokens: &[u32]) -> EngramPrefetch {
        let mut bridge = CausalUtf8Bridge::new(256);
        // Replay enough trailing history tokens to saturate the 256-byte causal suffix window.
        let hist_start = prev_history.len().saturating_sub(512);
        for &tid in &prev_history[hist_start..] {
            if Some(tid) == self.bos_id {
                continue;
            }
            if let Some(Some(raw)) = self.recipient_id_to_bytes.get(tid as usize)
                && !raw.is_empty()
            {
                let _ = bridge.step(raw);
            }
        }

        let n_heads = 24usize;
        let row_dim = self.table.cols();
        let mut valid_positions = Vec::new();
        let mut valid_mask = vec![0.0f32; tokens.len()];
        let mut flat_indices = Vec::new();
        let mut first_hids = None;

        for (i, &tid) in tokens.iter().enumerate() {
            if Some(tid) == self.bos_id {
                continue;
            }
            let Some(Some(raw)) = self.recipient_id_to_bytes.get(tid as usize) else {
                continue;
            };
            if raw.is_empty() {
                continue;
            }
            if let Some(win) = bridge.step(raw) {
                let donor_ids = self.donor_tok.encode_plain(&win);
                if let Some(hids) = self.hasher.hash_donor_tokens(&donor_ids) {
                    if first_hids.is_none() {
                        first_hids = Some(hids);
                    }
                    valid_positions.push(i);
                    valid_mask[i] = 1.0;
                    flat_indices.extend_from_slice(&hids);
                }
            }
        }

        self.total_steps.fetch_add(1, Ordering::Relaxed);
        self.valid_tokens
            .fetch_add(valid_positions.len() as u64, Ordering::Relaxed);

        let handle = if flat_indices.is_empty() {
            None
        } else {
            Some(self.table.prefetch_rows_async(flat_indices, 1.0))
        };
        EngramPrefetch {
            valid_positions,
            valid_mask,
            tokens: tokens.to_vec(),
            handle,
            n_heads,
            row_dim,
            first_hids,
        }
    }

    /// Await the prefetched Engram rows and apply the sparse-gated residual injection in place.
    pub fn apply_layer_pre(
        &self,
        dev: &Device,
        prefetch: EngramPrefetch,
        batch: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let Some(handle) = prefetch.handle else {
            return Ok(());
        };
        if prefetch.valid_positions.is_empty() {
            return Ok(());
        }
        let gathered = handle.wait()?;
        let d_e = self.d_engram;
        let h = self.hidden_size;
        let stride = prefetch.n_heads * prefetch.row_dim;
        debug_assert_eq!(stride, d_e);

        let mut e_rows = vec![0.0f32; batch * d_e];
        for (vi, &pos) in prefetch.valid_positions.iter().enumerate() {
            let src = &gathered[vi * stride..(vi + 1) * stride];
            let dst = &mut e_rows[pos * d_e..(pos + 1) * d_e];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = if s.is_finite() { s } else { 0.0 };
            }
        }

        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_rows, batch * d_e);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_normed, batch * d_e);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_valid, batch);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.hy4_engram_kv, batch * h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.x, batch * h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.ffn_out, batch * h);
        ExecutionScratch::ensure_gpu_f32(dev, &mut scratch.normed, batch * h);

        dev.write_bytes(&scratch.hy4_engram_rows, bytemuck::cast_slice(&e_rows));
        dev.write_bytes(
            &scratch.hy4_engram_valid,
            bytemuck::cast_slice(&prefetch.valid_mask),
        );

        norm::rms_norm(
            dev,
            &scratch.hy4_engram_rows,
            &self.norm_e,
            &scratch.hy4_engram_normed,
            batch,
            d_e,
            self.eps,
        );
        let e_norm = scratch.hy4_engram_normed.clone();
        let v_buf = scratch.x.clone();
        let k_buf = scratch.ffn_out.clone();
        self.w_val
            .linear(dev, &e_norm, &v_buf, &scratch.partial_scratch, batch);
        self.w_key
            .linear(dev, &e_norm, &k_buf, &scratch.partial_scratch, batch);

        let h_norm = scratch.normed.clone();
        let k_norm = scratch.hy4_engram_kv.clone();
        norm::rms_norm(
            dev,
            &scratch.residual,
            &self.norm_h,
            &h_norm,
            batch,
            h,
            self.eps,
        );
        norm::rms_norm(dev, &k_buf, &self.norm_k, &k_norm, batch, h, self.eps);

        if self.debug_level >= 1 {
            let hn = dev.read_f32(&h_norm)?;
            let kn = dev.read_f32(&k_norm)?;
            let (h_vec, v_vec) = if self.debug_level >= 2 {
                (
                    Some(dev.read_f32(&scratch.residual)?),
                    Some(dev.read_f32(&v_buf)?),
                )
            } else {
                (None, None)
            };
            let mut max_g = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut active_cnt = 0usize;
            for (t, &mask) in prefetch.valid_mask.iter().enumerate().take(batch) {
                let off = t * h;
                let mut dot = 0.0f32;
                for d in 0..h {
                    dot += hn[off + d] * kn[off + d];
                }
                let z = dot * self.inv_sqrt_d + self.gate_bias;
                let sig = 1.0f32 / (1.0f32 + (-z).exp());
                let g = (sig - self.tau).max(0.0) * mask;
                if g > 0.0 {
                    active_cnt += 1;
                }
                max_g = max_g.max(g);
                sum_g += g;
                if let (Some(hv), Some(vv)) = (&h_vec, &v_vec)
                    && (batch > 1 || g > 0.0)
                {
                    let h_slice = &hv[off..off + h];
                    let v_slice = &vv[off..off + h];
                    let rms_h = (h_slice.iter().map(|&x| x * x).sum::<f32>() / h as f32).sqrt();
                    let rms_v = (v_slice.iter().map(|&x| x * x).sum::<f32>() / h as f32).sqrt();
                    let dot_hv: f32 = h_slice
                        .iter()
                        .zip(v_slice.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let cos_hv = dot_hv / (rms_h * rms_v * h as f32).max(1e-8);
                    let delta_ratio = (self.alpha * self.gamma * g * rms_v) / rms_h.max(1e-8);
                    let tid = prefetch.tokens.get(t).copied().unwrap_or(0);
                    let tok_owned: String;
                    let tok_str = if Some(tid) == self.bos_id {
                        "<bos>"
                    } else if let Some(Some(raw)) = self.recipient_id_to_bytes.get(tid as usize) {
                        tok_owned = String::from_utf8_lossy(raw).into_owned();
                        tok_owned.as_str()
                    } else {
                        "<special>"
                    };
                    eprintln!(
                        "[engram-graft-tok] pos={t} tid={tid} tok={tok_str:?} valid={mask:.0} sig={sig:.5} g={g:.5} rms_h={rms_h:.4} rms_v={rms_v:.4} delta_ratio={delta_ratio:.4} cos_hv={cos_hv:.4}",
                    );
                }
            }
            eprintln!(
                "[engram-graft-dbg] batch={batch} valid={} active={active_cnt} g_mean={:.5} g_max={:.5} first_hids={:?}",
                prefetch.valid_positions.len(),
                sum_g / (batch.max(1) as f32),
                max_g,
                prefetch.first_hids.map(|h| [h[0], h[1], h[2], h[3]]),
            );
        }

        engram_graft_sparse_gate_add(
            dev,
            &h_norm,
            &k_norm,
            &v_buf,
            &scratch.hy4_engram_valid,
            &scratch.residual,
            batch,
            h,
            self.inv_sqrt_d,
            self.gate_bias,
            self.tau,
            self.alpha * self.gamma,
        );
        Ok(())
    }
}

/// CPU FP32 reference for the sparse-gate residual addition (used in unit tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn cpu_engram_graft_sparse_gate_add(
    h_norm: &[f32],
    k_norm: &[f32],
    v_t: &[f32],
    valid_mask: &[f32],
    residual: &mut [f32],
    batch: usize,
    hidden: usize,
    inv_sqrt_d: f32,
    gate_bias: f32,
    tau: f32,
    alpha_gamma: f32,
) {
    for (t, &mask) in valid_mask.iter().enumerate().take(batch) {
        let off = t * hidden;
        let mut dot = 0.0f32;
        for d in 0..hidden {
            dot += h_norm[off + d] * k_norm[off + d];
        }
        let z = dot * inv_sqrt_d + gate_bias;
        let sig = 1.0f32 / (1.0f32 + (-z).exp());
        let g = (sig - tau).max(0.0) * mask;
        let mult = alpha_gamma * g;
        if mult > 0.0 {
            for d in 0..hidden {
                residual[off + d] += mult * v_t[off + d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_kernels::BackendPreference;

    #[test]
    fn causal_utf8_bridge_holds_incomplete_multibyte_and_truncates() {
        let mut bridge = CausalUtf8Bridge::new(8);
        let euro = "€".as_bytes(); // E2 82 AC
        assert_eq!(bridge.step(&euro[..1]), None);
        assert_eq!(bridge.step(&euro[1..2]), None);
        assert_eq!(bridge.step(&euro[2..3]), Some("€".to_owned()));
        assert_eq!(bridge.step(b"abcdef"), Some("abcdef".to_owned()));
        // Invalid lead resets window.
        assert_eq!(bridge.step(&[0xFF]), None);
        assert_eq!(bridge.step(b"ok"), Some("ok".to_owned()));
    }

    #[test]
    fn engram_graft_sparse_gate_kernel_matches_cpu_ref() {
        let dev = Device::init(BackendPreference::Auto).expect("init GPU device");
        let batch = 4usize;
        let h = 256usize;
        let h_norm: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32 * 0.071).sin()) * 0.8)
            .collect();
        let k_norm: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32 * 0.043).cos()) * 0.9)
            .collect();
        let v_t: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32 * 0.019).sin()) * 1.2)
            .collect();
        let valid_mask = vec![1.0f32, 0.0, 1.0, 1.0];
        let residual_init: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32 * 0.011).cos()) * 0.5)
            .collect();
        let inv_sqrt_d = 1.0f32 / (h as f32).sqrt();
        let gate_bias = 0.35f32;
        let tau = 0.40f32;
        let alpha_gamma = 0.40613073f32;

        let mut cpu_res = residual_init.clone();
        cpu_engram_graft_sparse_gate_add(
            &h_norm,
            &k_norm,
            &v_t,
            &valid_mask,
            &mut cpu_res,
            batch,
            h,
            inv_sqrt_d,
            gate_bias,
            tau,
            alpha_gamma,
        );

        let g_h = dev.create_f32(&h_norm);
        let g_k = dev.create_f32(&k_norm);
        let g_v = dev.create_f32(&v_t);
        let g_m = dev.create_f32(&valid_mask);
        let g_r = dev.create_f32(&residual_init);
        engram_graft_sparse_gate_add(
            &dev,
            &g_h,
            &g_k,
            &g_v,
            &g_m,
            &g_r,
            batch,
            h,
            inv_sqrt_d,
            gate_bias,
            tau,
            alpha_gamma,
        );
        let gpu_res = dev.read_f32(&g_r).expect("read residual");
        let max_diff = cpu_res
            .iter()
            .zip(gpu_res.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "max_diff={max_diff}");
    }

    #[test]
    fn bf16_packed_linear_matches_f32_ref_b1_and_b8() {
        let dev = Device::init(BackendPreference::Auto).expect("init GPU device");
        let rows = 64usize;
        let cols = 128usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.031).sin()) * 0.25)
            .collect();
        let mut bf_bytes = Vec::with_capacity(rows * cols * 2);
        let mut w_q = Vec::with_capacity(rows * cols);
        for &v in &w_f32 {
            let bv = bf16::from_f32(v);
            bf_bytes.extend_from_slice(&bv.to_le_bytes());
            w_q.push(bv.to_f32());
        }
        let wm = WeightMatrix::Bf16Packed {
            buf: dev.create_u32_from_vec_u8(bf_bytes),
            rows,
            cols,
        };
        let partial = dev.empty_f32(8 * rows * 16);
        for batch in [1usize, 8usize] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32 * 0.057).cos()) * 0.5)
                .collect();
            let gx = dev.create_f32(&x);
            let go = dev.empty_f32(batch * rows);
            wm.linear(&dev, &gx, &go, &partial, batch);
            let got = dev.read_f32(&go).expect("read bf16 linear out");
            let mut max_diff = 0.0f32;
            for b in 0..batch {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += x[b * cols + c] * w_q[r * cols + c];
                    }
                    max_diff = max_diff.max((got[b * rows + r] - acc).abs());
                }
            }
            assert!(max_diff < 1e-3, "batch={batch} bf16 max_diff={max_diff}");
        }
    }

    #[test]
    fn deepseek_l1_hasher_matches_python_reference_when_fixture_present() {
        let path = std::path::Path::new(
            r"C:\Users\han-m\data\dubu\models\muse-engram-l1-graft-v3\hash_parity_fixtures.json",
        );
        if !path.is_file() {
            return;
        }
        let raw = std::fs::read_to_string(path).expect("read hash parity fixtures");
        let doc: Value = serde_json::from_str(&raw).expect("parse hash parity JSON");
        let cfg = &doc["cfg"];
        let meta = serde_json::json!({
            "config": {
                "frontier": {
                    "deepseek41": {
                        "engram_layer_vocab_sizes": [cfg["primes"].clone()],
                        "engram_layer_multipliers": [cfg["mult"].clone()],
                        "engram_eos_token": cfg["pad_id"].clone(),
                        "engram_token_map": cfg["token_map"].clone(),
                    }
                }
            }
        });
        let hasher = DeepSeekL1Hasher::from_shard_metadata(&meta, false, 0).expect("build hasher");
        for case in doc["cases"].as_array().expect("cases array") {
            let text = case["text"].as_str().unwrap();
            let ids: Vec<u32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let expected: Vec<u32> = case["hids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let actual = hasher.hash_donor_tokens(&ids).expect("non-empty hash");
            assert_eq!(
                actual.as_slice(),
                expected.as_slice(),
                "mismatch for {text:?}"
            );
        }
    }
}
