use crate::core::{KVALUES_FP4, ue4m3_to_f32};
use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::encode::*;
use super::*;

#[inline]
pub(super) fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 7) as f32;
    let val = if exp == 0 {
        man * (-9.0f32).exp2()
    } else {
        (1.0 + man * 0.125) * ((exp - 7) as f32).exp2()
    };
    sign * val
}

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
        if data.len() < 8 {
            bail!("truncated safetensors {}", path.display());
        }
        let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&data[8..8 + hlen])?;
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
                data_base: 8 + hlen,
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
        let shard = self.shards.get(&shard_name).unwrap();
        let meta = shard
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} missing in {shard_name}"))?
            .clone();
        let bytes = &shard.data[shard.data_base + meta.start..shard.data_base + meta.end];
        Ok((meta, bytes))
    }

    pub(super) fn raw_tensor(&mut self, name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (meta, bytes) = self.raw_tensor_ref(name)?;
        Ok((meta, bytes.to_vec()))
    }

    pub(super) fn load_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (meta, bytes) = self.raw_tensor_ref(name)?;
        let n: usize = meta.shape.iter().product::<usize>().max(1);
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

    pub(super) fn load_linear_f32_direct(&self, base: &str) -> Result<(usize, usize, Vec<f32>)> {
        let packed_name = format!("{base}.weight_packed");
        if self.weight_map.contains_key(&packed_name) {
            let (p_meta, p_bytes) = self.load_tensor_direct(&packed_name)?;
            if p_meta.dtype == "I32" && p_meta.shape.len() == 2 {
                let (s_meta, s_bytes) = self.load_tensor_direct(&format!("{base}.weight_scale"))?;
                if s_meta.shape.len() != 2 || s_meta.shape[0] != p_meta.shape[0] {
                    bail!(
                        "incompatible INT4 scale shape {:?} for {packed_name} {:?}",
                        s_meta.shape,
                        p_meta.shape
                    );
                }
                let out = unpack_int4_i32_matrix(
                    &p_bytes,
                    p_meta.shape[0],
                    p_meta.shape[1],
                    &s_meta.dtype,
                    &s_bytes,
                    s_meta.shape[1],
                )?;
                return Ok((p_meta.shape[0], p_meta.shape[1] * 8, out));
            }
            let rows = p_meta.shape[0];
            let half_cols = p_meta.shape[1];
            let cols = half_cols * 2;
            let (s_meta, s_bytes) = self.load_tensor_direct(&format!("{base}.weight_scale"))?;
            let n_sc = s_meta.shape[1];
            let gscale_name = format!("{base}.weight_global_scale");
            let inv_global = if self.weight_map.contains_key(&gscale_name) {
                let (_, gs) = self.load_f32_direct(&gscale_name)?;
                if gs[0] != 0.0 { 1.0 / gs[0] } else { 1.0 }
            } else {
                1.0
            };
            let mut out = vec![0.0f32; rows * cols];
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
            return Ok((rows, cols, out));
        }
        let w_name = format!("{base}.weight");
        let (w_meta, w_bytes) = self.load_tensor_direct(&w_name)?;
        let weight_scale_key = format!("{base}.weight_scale");
        let scale_key = format!("{base}.scale");
        let scale_inv_key = format!("{base}.weight_scale_inv");
        let scale_opt = if self.weight_map.contains_key(&weight_scale_key) {
            Some(self.load_tensor_direct(&weight_scale_key)?)
        } else if self.weight_map.contains_key(&scale_key) {
            Some(self.load_tensor_direct(&scale_key)?)
        } else if self.weight_map.contains_key(&scale_inv_key) {
            Some(self.load_tensor_direct(&scale_inv_key)?)
        } else {
            None
        };
        dequant_linear_bytes(&w_name, &w_meta, &w_bytes, scale_opt.as_ref())
    }

    pub(super) fn load_linear_f32(
        &mut self,
        base_without_weight: &str,
    ) -> Result<(usize, usize, Vec<f32>)> {
        let packed_name = format!("{base_without_weight}.weight_packed");
        if self.weight_map.contains_key(&packed_name) {
            let (p_meta, p_bytes) = self.raw_tensor(&packed_name)?;
            if p_meta.dtype == "I32" && p_meta.shape.len() == 2 {
                let (s_meta, s_bytes) =
                    self.raw_tensor(&format!("{base_without_weight}.weight_scale"))?;
                if s_meta.shape.len() != 2 || s_meta.shape[0] != p_meta.shape[0] {
                    bail!(
                        "incompatible INT4 scale shape {:?} for {packed_name} {:?}",
                        s_meta.shape,
                        p_meta.shape
                    );
                }
                let out = unpack_int4_i32_matrix(
                    &p_bytes,
                    p_meta.shape[0],
                    p_meta.shape[1],
                    &s_meta.dtype,
                    &s_bytes,
                    s_meta.shape[1],
                )?;
                return Ok((p_meta.shape[0], p_meta.shape[1] * 8, out));
            }
            let rows = p_meta.shape[0];
            let half_cols = p_meta.shape[1];
            let cols = half_cols * 2;
            let (s_meta, s_bytes) =
                self.raw_tensor(&format!("{base_without_weight}.weight_scale"))?;
            let n_sc = s_meta.shape[1];
            let gscale_name = format!("{base_without_weight}.weight_global_scale");
            let inv_global = if self.weight_map.contains_key(&gscale_name) {
                let (_, gs) = self.load_f32(&gscale_name)?;
                if gs[0] != 0.0 { 1.0 / gs[0] } else { 1.0 }
            } else {
                1.0
            };
            let mut out = vec![0.0f32; rows * cols];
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
            return Ok((rows, cols, out));
        }

        let w_name = format!("{base_without_weight}.weight");
        let (w_meta, w_bytes) = self.raw_tensor(&w_name)?;
        let weight_scale_key = format!("{base_without_weight}.weight_scale");
        let scale_key = format!("{base_without_weight}.scale");
        let sinv_name = format!("{base_without_weight}.weight_scale_inv");
        let scale_opt = if self.weight_map.contains_key(&weight_scale_key) {
            Some(self.raw_tensor(&weight_scale_key)?)
        } else if self.weight_map.contains_key(&scale_key) {
            Some(self.raw_tensor(&scale_key)?)
        } else if self.weight_map.contains_key(&sinv_name) {
            Some(self.raw_tensor(&sinv_name)?)
        } else {
            None
        };
        dequant_linear_bytes(&w_name, &w_meta, &w_bytes, scale_opt.as_ref())
    }
}
