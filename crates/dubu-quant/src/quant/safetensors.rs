use anyhow::{Context, Result, bail};
use dubu_core::core::{KVALUES_FP4, ue4m3_to_f32};
use half::{bf16, f16};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::encode::*;
use super::*;

pub(super) use dubu_core::core::media_quant::fp8_e4m3fn_to_f32;

#[derive(Clone)]
pub(super) struct StTensorMeta {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(super) struct MappedStShard {
    pub(super) data: Vec<u8>,
    pub(super) data_base: usize,
    pub(super) tensors: HashMap<String, StTensorMeta>,
}

pub(super) struct SafeTensorsSource {
    pub(super) dir: PathBuf,
    pub(super) weight_map: HashMap<String, String>,
    pub(super) open_order: VecDeque<String>,
    pub(super) shards: HashMap<String, MappedStShard>,
    pub(super) header_cache:
        std::cell::RefCell<HashMap<String, (u64, HashMap<String, StTensorMeta>)>>,
    pub(super) use_gemma_norm: bool,
}

impl SafeTensorsSource {
    pub(super) fn open(dir: &Path) -> Result<Self> {
        let idx_raw = std::fs::read(dir.join("model.safetensors.index.json"))?;
        let idx: Value = serde_json::from_slice(&idx_raw)?;
        let wm_obj = idx
            .get("weight_map")
            .and_then(|v| v.as_object())
            .context("invalid model.safetensors.index.json")?;
        let mut weight_map = HashMap::with_capacity(wm_obj.len());
        for (k, v) in wm_obj {
            if let Some(s) = v.as_str() {
                weight_map.insert(k.clone(), s.to_owned());
            }
        }
        let cfg_raw = std::fs::read(dir.join("config.json"))?;
        let cfg_val: Value = serde_json::from_slice(&cfg_raw)?;
        let tc = cfg_val.get("text_config").unwrap_or(&cfg_val);
        let mt = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| cfg_val.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("");
        let is_dsv41 = mt == "deepseek_v41"
            || cfg_val
                .get("architectures")
                .and_then(|a| a.as_array())
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|s| s.as_str() == Some("DeepseekV41ForCausalLM"))
                });
        let is_hy4 = matches!(mt, "hy_v4_flash" | "hy_v4_flash_text")
            || cfg_val
                .get("architectures")
                .and_then(|a| a.as_array())
                .is_some_and(|arr| {
                    arr.iter().any(|s| {
                        s.as_str()
                            .is_some_and(|n| n.to_ascii_lowercase().contains("hyv4flash"))
                    })
                });
        let is_ling3 = matches!(
            mt,
            "bailing_moe_v3_vl" | "bailing_moe_v3" | "bailing_hybrid" | "ling3"
        ) || cfg_val
            .get("architectures")
            .and_then(|a| a.as_array())
            .is_some_and(|arr| {
                arr.iter().any(|s| {
                    s.as_str()
                        .is_some_and(|n| n.to_ascii_lowercase().contains("bailingmoev3"))
                })
            });
        let use_gemma_norm = tc
            .get("use_gemma_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(!is_dsv41 && !is_hy4 && !is_ling3);
        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map,
            open_order: VecDeque::new(),
            shards: HashMap::new(),
            header_cache: std::cell::RefCell::new(HashMap::new()),
            use_gemma_norm,
        })
    }

    pub(super) fn resolve_key(&self, candidates: &[&str]) -> Option<String> {
        candidates
            .iter()
            .find(|&&k| self.weight_map.contains_key(k))
            .map(|&s| s.to_owned())
    }

    pub(super) fn resolve_linear_base(&self, candidates: &[&str]) -> Option<String> {
        candidates
            .iter()
            .find(|&&k| {
                self.weight_map.contains_key(&format!("{k}.weight"))
                    || self.weight_map.contains_key(&format!("{k}.weight_packed"))
            })
            .map(|&s| s.to_owned())
    }

    pub(super) fn ensure_shard(&mut self, file_name: &str) -> Result<()> {
        if self.shards.contains_key(file_name) {
            return Ok(());
        }
        // Keep at most 1 full shard in RAM so NAS stays well below swap while eliminating
        // random mmap page-fault seeks across spinning disks.
        while !self.open_order.is_empty() {
            if let Some(evict) = self.open_order.pop_front() {
                self.shards.remove(&evict);
            }
        }
        let path = self.dir.join(file_name);
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len() as usize;
        if file_len < 8 {
            bail!("truncated safetensors {}", path.display());
        }
        let mut data = Vec::with_capacity(file_len);
        let mut chunk = vec![0u8; 8 * 1024 * 1024];
        loop {
            let n = file.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            data.extend_from_slice(&chunk[..n]);
        }
        let header_end = parse_header_len(&data, &path.display().to_string())?;
        let header: Value = serde_json::from_slice(&data[8..header_end])?;
        let obj = header
            .as_object()
            .context("safetensors header not object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_owned();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|a| a.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let offs = v
                .get("data_offsets")
                .and_then(|a| a.as_array())
                .context("missing data_offsets")?;
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(
                k.clone(),
                StTensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        self.shards.insert(
            file_name.to_owned(),
            MappedStShard {
                data,
                data_base: header_end,
                tensors,
            },
        );
        self.open_order.push_back(file_name.to_owned());
        Ok(())
    }

    pub(super) fn raw_tensor_ref(&mut self, name: &str) -> Result<(StTensorMeta, &[u8])> {
        let shard_name = self
            .weight_map
            .get(name)
            .with_context(|| format!("missing safetensors tensor {name}"))?
            .clone();
        self.ensure_shard(&shard_name)?;
        let shard = self.get_shard(&shard_name, name)?;
        let meta = shard
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} missing in {shard_name}"))?
            .clone();
        let bytes = &shard.data[shard.data_base + meta.start..shard.data_base + meta.end];
        Ok((meta, bytes))
    }

    fn get_shard(&self, shard_name: &str, tensor_name: &str) -> Result<&MappedStShard> {
        self.shards.get(shard_name).ok_or_else(|| {
            anyhow::anyhow!("safetensors shard {shard_name} not loaded for {tensor_name}")
        })
    }

    pub(super) fn raw_tensor(&mut self, name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (meta, bytes) = self.raw_tensor_ref(name)?;
        Ok((meta, bytes.to_vec()))
    }

    pub(super) fn load_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (meta, bytes) = self.raw_tensor_ref(name)?;
        let n: usize = meta.shape.iter().product();
        let out: Vec<f32> = match meta.dtype.as_str() {
            "F32" => bytes
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "BF16" => bytes
                .par_chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            "F16" => bytes
                .par_chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => bail!("load_f32 unsupported dtype {other} for {name}"),
        };
        debug_assert_eq!(out.len(), n);
        Ok((meta.shape, out))
    }

    pub(super) fn load_norm_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (shape, mut vals) = self.load_f32(name)?;
        if self.use_gemma_norm {
            for v in &mut vals {
                *v += 1.0;
            }
        }
        Ok((shape, vals))
    }

    pub(super) fn tensor_file_region(
        &self,
        name: &str,
    ) -> Result<(PathBuf, StTensorMeta, u64, u64)> {
        let shard_name = self
            .weight_map
            .get(name)
            .with_context(|| format!("missing safetensors tensor {name}"))?;
        let path = self.dir.join(shard_name);
        {
            let cache = self.header_cache.borrow();
            if let Some((data_base, tensors)) = cache.get(shard_name)
                && let Some(meta) = tensors.get(name)
            {
                let file_off = data_base + meta.start as u64;
                let byte_len = (meta.end - meta.start) as u64;
                return Ok((path, meta.clone(), file_off, byte_len));
            }
        }
        let mut file = File::open(&path)?;
        let mut hlen_buf = [0u8; 8];
        file.read_exact(&mut hlen_buf)?;
        let hlen = u64::from_le_bytes(hlen_buf) as usize;
        let mut hdr_bytes = vec![0u8; hlen];
        file.read_exact(&mut hdr_bytes)?;
        let header: Value = serde_json::from_slice(&hdr_bytes)?;
        let obj = header
            .as_object()
            .context("safetensors header not object")?;
        let data_base = 8u64 + hlen as u64;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_owned();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|a| a.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let Some(offs) = v.get("data_offsets").and_then(|a| a.as_array()) else {
                continue;
            };
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(
                k.clone(),
                StTensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        let meta = tensors
            .get(name)
            .with_context(|| format!("tensor {name} missing in {shard_name}"))?
            .clone();
        let file_off = data_base + meta.start as u64;
        let byte_len = (meta.end - meta.start) as u64;
        self.header_cache
            .borrow_mut()
            .insert(shard_name.clone(), (data_base, tensors));
        Ok((path, meta, file_off, byte_len))
    }

    pub(super) fn load_tensor_direct(&self, name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (path, meta, off, byte_len) = self.tensor_file_region(name)?;
        let mut file = File::open(&path)?;
        file.seek(SeekFrom::Start(off))?;
        let mut buf = vec![0u8; byte_len as usize];
        file.read_exact(&mut buf)?;
        Ok((meta, buf))
    }

    pub(super) fn load_f32_direct(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (meta, bytes) = self.load_tensor_direct(name)?;
        let vals = decode_float_bytes(&meta.dtype, &bytes, name)?;
        Ok((meta.shape, vals))
    }

    pub(super) fn load_norm_f32_direct(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (shape, mut vals) = self.load_f32_direct(name)?;
        if self.use_gemma_norm {
            for v in &mut vals {
                *v += 1.0;
            }
        }
        Ok((shape, vals))
    }

    pub(super) fn load_i32_direct(&self, name: &str) -> Result<(Vec<usize>, Vec<i32>)> {
        let (meta, bytes) = self.load_tensor_direct(name)?;
        if meta.dtype != "I32" {
            bail!("expected I32 dtype for {name}, got {}", meta.dtype);
        }
        if !bytes.len().is_multiple_of(4) {
            bail!("invalid I32 byte length {} for {name}", bytes.len());
        }
        let vals = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        Ok((meta.shape, vals))
    }

    fn linear_scale_key(&self, base: &str) -> Option<String> {
        [".weight_scale", ".scale", ".weight_scale_inv"]
            .into_iter()
            .map(|suffix| format!("{base}{suffix}"))
            .find(|key| self.weight_map.contains_key(key))
    }

    pub(super) fn load_linear_f32_direct(&self, base: &str) -> Result<(usize, usize, Vec<f32>)> {
        let packed_name = format!("{base}.weight_packed");
        if self.weight_map.contains_key(&packed_name) {
            let (p_meta, p_bytes) = self.load_tensor_direct(&packed_name)?;
            let (s_meta, s_bytes) = self.load_tensor_direct(&format!("{base}.weight_scale"))?;
            let gscale_name = format!("{base}.weight_global_scale");
            return dequant_packed_linear_f32(
                &packed_name,
                &p_meta,
                &p_bytes,
                &s_meta,
                &s_bytes,
                || {
                    if self.weight_map.contains_key(&gscale_name) {
                        let (_, gs) = self.load_f32_direct(&gscale_name)?;
                        gs.first().copied().map(Some).ok_or_else(|| {
                            anyhow::anyhow!("empty weight_global_scale tensor {gscale_name}")
                        })
                    } else {
                        Ok(None)
                    }
                },
            );
        }
        let w_name = format!("{base}.weight");
        let (w_meta, w_bytes) = self.load_tensor_direct(&w_name)?;
        let scale_opt = match self.linear_scale_key(base) {
            Some(key) => Some(self.load_tensor_direct(&key)?),
            None => None,
        };
        dequant_linear_bytes(&w_name, &w_meta, &w_bytes, scale_opt.as_ref())
    }

    pub(super) fn load_linear_f32(&mut self, base: &str) -> Result<(usize, usize, Vec<f32>)> {
        let packed_name = format!("{base}.weight_packed");
        if self.weight_map.contains_key(&packed_name) {
            let (p_meta, p_bytes) = self.raw_tensor(&packed_name)?;
            let (s_meta, s_bytes) = self.raw_tensor(&format!("{base}.weight_scale"))?;
            let gscale_name = format!("{base}.weight_global_scale");
            return dequant_packed_linear_f32(
                &packed_name,
                &p_meta,
                &p_bytes,
                &s_meta,
                &s_bytes,
                || {
                    if self.weight_map.contains_key(&gscale_name) {
                        let (_, gs) = self.load_f32(&gscale_name)?;
                        gs.first().copied().map(Some).ok_or_else(|| {
                            anyhow::anyhow!("empty weight_global_scale tensor {gscale_name}")
                        })
                    } else {
                        Ok(None)
                    }
                },
            );
        }
        let w_name = format!("{base}.weight");
        let (w_meta, w_bytes) = self.raw_tensor(&w_name)?;
        let scale_opt = match self.linear_scale_key(base) {
            Some(key) => Some(self.raw_tensor(&key)?),
            None => None,
        };
        dequant_linear_bytes(&w_name, &w_meta, &w_bytes, scale_opt.as_ref())
    }
}

fn dequant_packed_linear_f32<F>(
    packed_name: &str,
    p_meta: &StTensorMeta,
    p_bytes: &[u8],
    s_meta: &StTensorMeta,
    s_bytes: &[u8],
    load_global_scale: F,
) -> Result<(usize, usize, Vec<f32>)>
where
    F: FnOnce() -> Result<Option<f32>>,
{
    if p_meta.shape.len() != 2 || s_meta.shape.len() != 2 {
        bail!(
            "packed linear tensors must be rank-2 for {packed_name}: packed {:?}, scale {:?}",
            p_meta.shape,
            s_meta.shape
        );
    }
    if p_meta.shape[0] != s_meta.shape[0] {
        bail!(
            "incompatible scale shape {:?} for {packed_name} {:?}",
            s_meta.shape,
            p_meta.shape
        );
    }
    if p_meta.dtype == "I32" {
        let rows = p_meta.shape[0];
        let packed_cols = p_meta.shape[1];
        let n_sc = s_meta.shape[1];
        if packed_cols == 0 || n_sc == 0 {
            bail!("packed INT4 dimensions must be non-zero for {packed_name}");
        }
        let cols = packed_cols
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("INT4 col count overflow for {packed_name}"))?;
        let packed_bytes = rows
            .checked_mul(packed_cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("INT4 packed len overflow for {packed_name}"))?;
        let scale_elems = rows
            .checked_mul(n_sc)
            .ok_or_else(|| anyhow::anyhow!("INT4 scale len overflow for {packed_name}"))?;
        if p_bytes.len() < packed_bytes {
            bail!(
                "packed INT4 slice too short for {packed_name}: got {}, expected at least {packed_bytes}",
                p_bytes.len()
            );
        }
        if s_bytes.len() < scale_elems {
            bail!(
                "INT4 scale slice too short for {packed_name}: got {}, expected at least {scale_elems}",
                s_bytes.len()
            );
        }
        let out = unpack_int4_i32_matrix(p_bytes, rows, packed_cols, &s_meta.dtype, s_bytes, n_sc)?;
        return Ok((rows, cols, out));
    }
    let rows = p_meta.shape[0];
    let half_cols = p_meta.shape[1];
    let cols = half_cols
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("FP4 col count overflow for {packed_name}"))?;
    let n_sc = s_meta.shape[1];
    let packed_len = rows
        .checked_mul(half_cols)
        .ok_or_else(|| anyhow::anyhow!("FP4 packed len overflow for {packed_name}"))?;
    let scale_len = rows
        .checked_mul(n_sc)
        .ok_or_else(|| anyhow::anyhow!("FP4 scale len overflow for {packed_name}"))?;
    if cols == 0 {
        bail!("packed FP4 columns must be non-zero for {packed_name}");
    }
    if p_bytes.len() < packed_len {
        bail!(
            "packed slice too short for {packed_name}: got {}, expected at least {packed_len}",
            p_bytes.len()
        );
    }
    if s_bytes.len() < scale_len {
        bail!(
            "scale slice too short for {packed_name}: got {}, expected at least {scale_len}",
            s_bytes.len()
        );
    }
    let needed_sc = cols.div_ceil(16);
    if n_sc < needed_sc {
        bail!(
            "scale row too short for {packed_name}: got {n_sc} scales, need {needed_sc} for {cols} FP4 values"
        );
    }
    let out_len = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("FP4 output len overflow for {packed_name}"))?;
    let inv_global = match load_global_scale()? {
        Some(gs) => {
            if !gs.is_finite() || gs == 0.0 {
                bail!("invalid weight_global_scale {gs} for {packed_name}");
            }
            1.0 / gs
        }
        None => 1.0,
    };
    let mut out = vec![0.0f32; out_len];
    out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
        let pr = &p_bytes[r * half_cols..(r + 1) * half_cols];
        let sr = &s_bytes[r * n_sc..(r + 1) * n_sc];
        for j in 0..half_cols {
            let b = pr[j];
            let s0 = ue4m3_to_f32(sr[(2 * j) / 16] & 0x7F) * inv_global;
            let s1 = ue4m3_to_f32(sr[(2 * j + 1) / 16] & 0x7F) * inv_global;
            dst[2 * j] = KVALUES_FP4[(b & 0x0F) as usize] * s0;
            dst[2 * j + 1] = KVALUES_FP4[(b >> 4) as usize] * s1;
        }
    });
    Ok((rows, cols, out))
}

fn parse_header_len(data: &[u8], label: &str) -> Result<usize> {
    let bytes: [u8; 8] = data
        .get(0..8)
        .and_then(|s| s.try_into().ok())
        .with_context(|| format!("truncated safetensors {label}"))?;
    let hlen = usize::try_from(u64::from_le_bytes(bytes))
        .with_context(|| format!("safetensors header length overflow in {label}"))?;
    8usize
        .checked_add(hlen)
        .filter(|&end| end <= data.len())
        .with_context(|| format!("truncated safetensors header in {label}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_header_len_rejects_truncated_and_overflowed_headers() {
        assert!(parse_header_len(&[], "empty").is_err());
        assert!(parse_header_len(&[1, 2, 3, 4], "short").is_err());

        let mut buf = Vec::new();
        buf.extend_from_slice(&16u64.to_le_bytes());
        buf.extend_from_slice(b"{}");
        assert!(parse_header_len(&buf, "short-body").is_err());

        let overflow = u64::MAX.to_le_bytes();
        assert!(parse_header_len(&overflow, "overflow").is_err());

        let mut ok_buf = Vec::new();
        ok_buf.extend_from_slice(&2u64.to_le_bytes());
        ok_buf.extend_from_slice(b"{}");
        assert_eq!(parse_header_len(&ok_buf, "ok").unwrap(), 10);
    }

    #[test]
    fn get_shard_returns_error_when_shard_missing() {
        let src = SafeTensorsSource {
            dir: PathBuf::from("."),
            weight_map: HashMap::new(),
            open_order: VecDeque::new(),
            shards: HashMap::new(),
            header_cache: std::cell::RefCell::new(HashMap::new()),
            use_gemma_norm: false,
        };
        let err = match src.get_shard("missing.safetensors", "blk.0.attn_q.weight") {
            Ok(_) => panic!("expected error for missing shard"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("missing.safetensors"));
    }

    #[test]
    fn ensure_shard_rejects_truncated_header_file() {
        let dir = std::env::temp_dir().join(format!(
            "dubu_quant_st_trunc_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let shard_path = dir.join("model-00001-of-00001.safetensors");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&64u64.to_le_bytes());
        bytes.extend_from_slice(b"{}");
        std::fs::write(&shard_path, &bytes).unwrap();

        let mut src = SafeTensorsSource {
            dir: dir.clone(),
            weight_map: HashMap::new(),
            open_order: VecDeque::new(),
            shards: HashMap::new(),
            header_cache: std::cell::RefCell::new(HashMap::new()),
            use_gemma_norm: false,
        };
        let res = src.ensure_shard("model-00001-of-00001.safetensors");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(res.is_err());
    }
}
