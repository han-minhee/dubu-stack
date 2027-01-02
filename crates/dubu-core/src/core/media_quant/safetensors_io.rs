//! Single-file safetensors analysis and ComfyUI-compatible media quantization writer.

use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use super::fp8_convrot::{
    dequantize_fp8_e4m3_scaled, dequantize_w8a8_int8_convrot, quantize_fp8_e4m3_scaled,
    quantize_w8a8_int8_convrot,
};
use super::metrics::{distortion_metrics_from_stats, distortion_stats};
use super::svdquant::{quantize_svdquant_w4a4, reconstruct_svdquant_w4a4};
use super::{
    MediaQuantConfig, MediaQuantFormat, MediaQuantPlan, MediaQuantReport, MediaTensorStat,
    effective_matrix_dims, select_convrot_group_size, should_quantize_media_tensor,
    validate_svdquant_rank,
};

fn f16_slice_to_le_bytes(values: &[f16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>()
}

#[derive(Debug, Clone)]
pub(super) struct InputTensorEntry {
    pub(super) name: String,
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(super) fn read_single_safetensors_header(
    path: &Path,
) -> Result<(u64, BTreeMap<String, String>, Vec<InputTensorEntry>)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hlen_buf = [0u8; 8];
    file.read_exact(&mut hlen_buf)
        .with_context(|| format!("read safetensors header length {}", path.display()))?;
    let hlen = u64::from_le_bytes(hlen_buf) as usize;
    ensure!(
        hlen > 0 && hlen < 128 * 1024 * 1024,
        "invalid header length {hlen}"
    );
    let mut hdr_bytes = vec![0u8; hlen];
    file.read_exact(&mut hdr_bytes)?;
    let header: Value = serde_json::from_slice(&hdr_bytes)?;
    let obj = header
        .as_object()
        .context("safetensors header is not a JSON object")?;

    let mut metadata = BTreeMap::new();
    if let Some(meta_obj) = obj.get("__metadata__").and_then(Value::as_object) {
        for (k, v) in meta_obj {
            if let Some(s) = v.as_str() {
                metadata.insert(k.clone(), s.to_owned());
            }
        }
    }

    let mut entries = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(Value::as_str)
            .context("missing tensor dtype")?
            .to_owned();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .context("missing tensor shape")?
            .iter()
            .map(|x| x.as_u64().unwrap_or(0) as usize)
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(Value::as_array)
            .context("missing data_offsets")?;
        ensure!(offs.len() == 2, "invalid data_offsets for {k}");
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        entries.push(InputTensorEntry {
            name: k.clone(),
            dtype,
            shape,
            start,
            end,
        });
    }
    entries.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.name.cmp(&b.name)));
    Ok((8 + hlen as u64, metadata, entries))
}

fn decode_to_f32(dtype: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            ensure!(bytes.len().is_multiple_of(4), "unaligned F32 tensor {name}");
            Ok(bytes
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        "BF16" => {
            ensure!(
                bytes.len().is_multiple_of(2),
                "unaligned BF16 tensor {name}"
            );
            Ok(bytes
                .par_chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        "F16" => {
            ensure!(bytes.len().is_multiple_of(2), "unaligned F16 tensor {name}");
            Ok(bytes
                .par_chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        other => bail!("unsupported floating dtype {other} for media tensor {name}"),
    }
}

fn validate_media_quant_config(cfg: &MediaQuantConfig) -> Result<()> {
    if let MediaQuantFormat::SvdQuantW4A4 { rank } = cfg.format {
        validate_svdquant_rank(rank)?;
    }
    Ok(())
}

/// Analyze a single `.safetensors` DiT or text-encoder file without writing output.
pub fn analyze_media_safetensors(input: &Path, cfg: &MediaQuantConfig) -> Result<MediaQuantPlan> {
    validate_media_quant_config(cfg)?;
    let (_data_base, _meta, entries) = read_single_safetensors_header(input)?;
    let mut quantized_tensors = 0usize;
    let mut preserved_tensors = 0usize;
    let mut input_payload_bytes = 0u64;
    let mut estimated_output_payload_bytes = 0u64;

    for e in &entries {
        let len = (e.end - e.start) as u64;
        input_payload_bytes += len;
        if should_quantize_media_tensor(&e.name, &e.dtype, &e.shape, cfg) {
            quantized_tensors += 1;
            let (rows_u, cols_u) = effective_matrix_dims(&e.shape);
            let rows = rows_u as u64;
            let cols = cols_u as u64;
            // 1 byte per weight + FP32 scale(s) + ~72 bytes comfy_quant JSON
            match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { .. } => {
                    estimated_output_payload_bytes += rows
                        .saturating_mul(cols)
                        .saturating_add(rows.saturating_mul(4) + 72);
                }
                MediaQuantFormat::Fp8E4M3Scaled => {
                    estimated_output_payload_bytes +=
                        rows.saturating_mul(cols).saturating_add(4 + 32);
                }
                MediaQuantFormat::SvdQuantW4A4 { rank } => {
                    let packed_cols = cols_u.div_ceil(2) as u64;
                    let rank_u = rank as u64;
                    let residual_bytes = rows.saturating_mul(packed_cols);
                    let scale_bytes = rows.saturating_mul(4);
                    let l_bytes = rows.saturating_mul(rank_u.saturating_mul(2));
                    let r_bytes = cols.saturating_mul(rank_u.saturating_mul(2));
                    estimated_output_payload_bytes += residual_bytes
                        .saturating_add(scale_bytes)
                        .saturating_add(l_bytes)
                        .saturating_add(r_bytes)
                        .saturating_add(120);
                }
            }
        } else {
            preserved_tensors += 1;
            estimated_output_payload_bytes += len;
        }
    }

    Ok(MediaQuantPlan {
        input_path: input.display().to_string(),
        format: cfg.format.id().to_owned(),
        total_tensors: entries.len(),
        quantized_tensors,
        preserved_tensors,
        input_payload_bytes,
        estimated_output_payload_bytes,
    })
}

struct OutTensorSpec {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    byte_len: usize,
    comfy_quant_json: Option<Vec<u8>>,
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            written: 0,
        }
    }

    fn write_all_hashed(&mut self, buf: &[u8]) -> Result<()> {
        self.inner.write_all(buf)?;
        self.hasher.update(buf);
        self.written += buf.len() as u64;
        Ok(())
    }

    fn finish(mut self) -> Result<(u64, String)> {
        self.inner.flush()?;
        Ok((self.written, hex::encode(self.hasher.finalize())))
    }
}

/// Resolve output `.safetensors` path from `--output` (either a direct `.safetensors` file path
/// or an output directory).
pub fn resolve_media_output_path(input: &Path, output: &Path, format: MediaQuantFormat) -> PathBuf {
    if output
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        return output.to_path_buf();
    }
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let clean_stem = stem
        .trim_end_matches("_bf16")
        .trim_end_matches("_fp16")
        .trim_end_matches("-bf16")
        .trim_end_matches("-fp16");
    output.join(format!(
        "{clean_stem}_{}.safetensors",
        format.filename_suffix()
    ))
}

/// Stream-quantize a single `.safetensors` DiT or text-encoder checkpoint into a ComfyUI- and
/// `dubu`-compatible speed-first `W8A8 INT8 (convrot)` or `FP8 E4M3FN` safetensors file.
///
/// Writes atomically via a temporary sibling `.tmp` file, computes the exact output SHA-256 while
/// streaming (no second read pass), and measures weight reconstruction PSNR / SQNR.
pub fn quantize_media_safetensors(
    input: &Path,
    output: &Path,
    cfg: &MediaQuantConfig,
) -> Result<MediaQuantReport> {
    validate_media_quant_config(cfg)?;
    let input_bytes = std::fs::metadata(input)
        .with_context(|| format!("stat {}", input.display()))?
        .len();
    let (data_base, mut metadata, entries) = read_single_safetensors_header(input)?;

    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    // Pass 1: Build exact deterministic output safetensors header so we can stream payloads in
    // one sequential pass without holding the whole model in RAM.
    let mut out_specs: Vec<OutTensorSpec> = Vec::with_capacity(entries.len() * 2);
    let mut plan_is_quant: Vec<Option<usize>> = Vec::with_capacity(entries.len());

    for e in &entries {
        if should_quantize_media_tensor(&e.name, &e.dtype, &e.shape, cfg) {
            let (rows, cols) = effective_matrix_dims(&e.shape);
            let scale_shape = if e.shape.len() == 3 {
                vec![e.shape[0], e.shape[1], 1]
            } else {
                vec![rows, 1]
            };
            let prefix = e.name.strip_suffix(".weight").unwrap_or(&e.name);
            match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { group_size } => {
                    let g = select_convrot_group_size(cols, group_size)
                        .context("selected tensor must have valid convrot group size")?;
                    plan_is_quant.push(Some(g));
                    let cq_json = json!({
                        "format": "int8_tensorwise",
                        "convrot": true,
                        "convrot_groupsize": g,
                    })
                    .to_string()
                    .into_bytes();
                    out_specs.push(OutTensorSpec {
                        name: e.name.clone(),
                        dtype: "I8",
                        shape: e.shape.clone(),
                        byte_len: rows * cols,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F32",
                        shape: scale_shape,
                        byte_len: rows * 4,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_json.len()],
                        byte_len: cq_json.len(),
                        comfy_quant_json: Some(cq_json),
                    });
                }
                MediaQuantFormat::Fp8E4M3Scaled => {
                    plan_is_quant.push(Some(0));
                    let cq_json = json!({
                        "format": "float8_e4m3fn",
                    })
                    .to_string()
                    .into_bytes();
                    out_specs.push(OutTensorSpec {
                        name: e.name.clone(),
                        dtype: "F8_E4M3",
                        shape: e.shape.clone(),
                        byte_len: rows * cols,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F32",
                        shape: vec![],
                        byte_len: 4,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_json.len()],
                        byte_len: cq_json.len(),
                        comfy_quant_json: Some(cq_json),
                    });
                }
                MediaQuantFormat::SvdQuantW4A4 { rank } => {
                    validate_svdquant_rank(rank)?;
                    plan_is_quant.push(Some(rank));
                    let packed_cols = cols.div_ceil(2);
                    let packed_shape = if e.shape.len() == 3 {
                        vec![e.shape[0], e.shape[1], packed_cols]
                    } else {
                        vec![rows, packed_cols]
                    };
                    let cq_json = json!({
                        "format": "svdquant_w4a4",
                        "rank": rank,
                        "weight_bits": 4,
                        "symmetric": true,
                        "weight_scale": "per_row_f32",
                        "low_rank_dtype": "f16",
                    })
                    .to_string()
                    .into_bytes();
                    out_specs.push(OutTensorSpec {
                        name: e.name.clone(),
                        dtype: "U8",
                        shape: packed_shape,
                        byte_len: rows * packed_cols,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F32",
                        shape: scale_shape,
                        byte_len: rows * 4,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.svd_l"),
                        dtype: "F16",
                        shape: vec![rows, rank],
                        byte_len: rows * rank * 2,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.svd_r"),
                        dtype: "F16",
                        shape: vec![rank, cols],
                        byte_len: rank * cols * 2,
                        comfy_quant_json: None,
                    });
                    out_specs.push(OutTensorSpec {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_json.len()],
                        byte_len: cq_json.len(),
                        comfy_quant_json: Some(cq_json),
                    });
                }
            }
        } else {
            plan_is_quant.push(None);
            let static_dtype: &'static str = match e.dtype.as_str() {
                "F32" => "F32",
                "F16" => "F16",
                "BF16" => "BF16",
                "I8" => "I8",
                "U8" => "U8",
                "I16" => "I16",
                "U16" => "U16",
                "I32" => "I32",
                "U32" => "U32",
                "I64" => "I64",
                "U64" => "U64",
                "F64" => "F64",
                "F8_E4M3" => "F8_E4M3",
                "F8_E5M2" => "F8_E5M2",
                "BOOL" => "BOOL",
                other => bail!(
                    "unsupported passthrough safetensors dtype {other} for {}",
                    e.name
                ),
            };
            out_specs.push(OutTensorSpec {
                name: e.name.clone(),
                dtype: static_dtype,
                shape: e.shape.clone(),
                byte_len: e.end - e.start,
                comfy_quant_json: None,
            });
        }
    }

    metadata.insert("dubu.quant_recipe".into(), "media-speed".into());
    metadata.insert("dubu.quant_format".into(), cfg.format.id().into());
    if let MediaQuantFormat::SvdQuantW4A4 { rank } = cfg.format {
        metadata.insert("dubu.svdquant_rank".into(), rank.to_string());
    }

    let mut header_map = Map::new();
    let mut meta_map = Map::new();
    for (k, v) in &metadata {
        meta_map.insert(k.clone(), Value::String(v.clone()));
    }
    header_map.insert("__metadata__".into(), Value::Object(meta_map));

    let mut offset = 0usize;
    for spec in &out_specs {
        let next = offset + spec.byte_len;
        header_map.insert(
            spec.name.clone(),
            json!({
                "dtype": spec.dtype,
                "shape": spec.shape,
                "data_offsets": [offset, next],
            }),
        );
        offset = next;
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    let header_len_bytes = (header_bytes.len() as u64).to_le_bytes();

    // Pass 2: Stream tensor payloads through quantizer into atomic tmp file while hashing.
    let tmp_path = output.with_extension("safetensors.tmp");
    let out_file =
        File::create(&tmp_path).with_context(|| format!("create {}", tmp_path.display()))?;
    let mut writer = HashingWriter::new(BufWriter::with_capacity(8 * 1024 * 1024, out_file));
    writer.write_all_hashed(&header_len_bytes)?;
    writer.write_all_hashed(&header_bytes)?;

    let mut in_file = File::open(input)?;
    let mut spec_cursor = 0usize;
    let mut quantized_tensors = 0usize;
    let mut preserved_tensors = 0usize;
    let mut total_elems = 0u64;
    let mut total_err2 = 0.0f64;
    let mut total_sig2 = 0.0f64;
    let mut global_peak = 0.0f64;
    let mut worst_psnr = f64::INFINITY;
    let mut global_max_err = 0.0f32;
    let mut sample_tensors = Vec::new();

    for (entry, quant_opt) in entries.iter().zip(plan_is_quant.iter()) {
        in_file.seek(SeekFrom::Start(data_base + entry.start as u64))?;
        let mut raw = vec![0u8; entry.end - entry.start];
        in_file.read_exact(&mut raw)?;

        if let Some(group_size) = *quant_opt {
            quantized_tensors += 1;
            let (rows, cols) = effective_matrix_dims(&entry.shape);
            let f32_vals = decode_to_f32(&entry.dtype, &raw, &entry.name)?;

            let (reconstructed, used_group) = match cfg.format {
                MediaQuantFormat::W8A8Int8ConvRot { .. } => {
                    let (q_i8, scales) =
                        quantize_w8a8_int8_convrot(&f32_vals, rows, cols, group_size)?;
                    let q_bytes: &[u8] = bytemuck::cast_slice(&q_i8);
                    let scale_bytes: &[u8] = bytemuck::cast_slice(&scales);
                    writer.write_all_hashed(q_bytes)?;
                    writer.write_all_hashed(scale_bytes)?;
                    let cq = out_specs[spec_cursor + 2]
                        .comfy_quant_json
                        .as_deref()
                        .context("missing comfy_quant payload")?;
                    writer.write_all_hashed(cq)?;
                    spec_cursor += 3;
                    let recon =
                        dequantize_w8a8_int8_convrot(&q_i8, &scales, rows, cols, group_size)?;
                    (recon, Some(group_size))
                }
                MediaQuantFormat::Fp8E4M3Scaled => {
                    let (q_fp8, scale) = quantize_fp8_e4m3_scaled(&f32_vals);
                    writer.write_all_hashed(&q_fp8)?;
                    writer.write_all_hashed(&scale.to_le_bytes())?;
                    let cq = out_specs[spec_cursor + 2]
                        .comfy_quant_json
                        .as_deref()
                        .context("missing comfy_quant payload")?;
                    writer.write_all_hashed(cq)?;
                    spec_cursor += 3;
                    let recon = dequantize_fp8_e4m3_scaled(&q_fp8, scale);
                    (recon, None)
                }
                MediaQuantFormat::SvdQuantW4A4 { rank } => {
                    let result = quantize_svdquant_w4a4(&f32_vals, rows, cols, rank)?;
                    writer.write_all_hashed(&result.packed_q)?;
                    writer.write_all_hashed(bytemuck::cast_slice(&result.scales))?;
                    let l_bytes = f16_slice_to_le_bytes(&result.l_f16);
                    let r_bytes = f16_slice_to_le_bytes(&result.r_f16);
                    writer.write_all_hashed(&l_bytes)?;
                    writer.write_all_hashed(&r_bytes)?;
                    let cq = out_specs[spec_cursor + 4]
                        .comfy_quant_json
                        .as_deref()
                        .context("missing svdquant comfy_quant payload")?;
                    writer.write_all_hashed(cq)?;
                    spec_cursor += 5;
                    let recon = reconstruct_svdquant_w4a4(&result)?;
                    (recon, Some(rank))
                }
            };

            let stats = distortion_stats(&f32_vals, &reconstructed)?;
            let (psnr_db, sqnr_db, max_abs_err) =
                distortion_metrics_from_stats(&stats, f32_vals.len());
            total_elems += f32_vals.len() as u64;
            total_err2 += stats.sum_err2;
            total_sig2 += stats.sum_sig2;
            global_peak = global_peak.max(stats.max_ref);
            worst_psnr = worst_psnr.min(psnr_db);
            global_max_err = global_max_err.max(max_abs_err);

            if sample_tensors.len() < 12 {
                sample_tensors.push(MediaTensorStat {
                    name: entry.name.clone(),
                    shape: entry.shape.clone(),
                    src_dtype: entry.dtype.clone(),
                    dst_format: cfg.format.id().to_owned(),
                    group_size: used_group,
                    psnr_db,
                    sqnr_db,
                    max_abs_err,
                });
            }
        } else {
            preserved_tensors += 1;
            writer.write_all_hashed(&raw)?;
            spec_cursor += 1;
        }
    }

    ensure!(
        spec_cursor == out_specs.len(),
        "internal safetensors stream mismatch: wrote {spec_cursor} of {} specs",
        out_specs.len()
    );

    let (output_bytes, output_sha256) = writer.finish()?;
    std::fs::rename(&tmp_path, output)
        .with_context(|| format!("rename {} -> {}", tmp_path.display(), output.display()))?;

    let aggregate_psnr_db = if total_elems == 0 || total_err2 <= 1e-30 {
        120.0
    } else {
        let mse = total_err2 / (total_elems as f64);
        20.0 * global_peak.max(1e-12).log10() - 10.0 * mse.log10()
    };
    let aggregate_sqnr_db = if total_elems == 0 || total_err2 <= 1e-30 {
        120.0
    } else {
        10.0 * (total_sig2.max(1e-30) / total_err2).log10()
    };

    let report = MediaQuantReport {
        recipe: "media-speed".to_owned(),
        format: cfg.format.id().to_owned(),
        input_path: input.display().to_string(),
        output_path: output.display().to_string(),
        input_bytes,
        output_bytes,
        output_sha256,
        total_tensors: entries.len(),
        quantized_tensors,
        preserved_tensors,
        aggregate_psnr_db,
        aggregate_sqnr_db,
        worst_tensor_psnr_db: if worst_psnr.is_finite() {
            worst_psnr
        } else {
            120.0
        },
        max_abs_err: global_max_err,
        sample_tensors,
    };

    if cfg.write_receipt {
        let receipt_path = output.with_extension("receipt.json");
        let receipt_bytes = serde_json::to_vec_pretty(&report)?;
        std::fs::write(&receipt_path, receipt_bytes)?;
    }

    Ok(report)
}
