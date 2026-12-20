//! Carving a GGUF down to one stage's tensors.
//!
//! A worker only runs a span of transformer blocks, so shipping it the whole
//! model is wasteful — and on a phone, impossible. This module writes a valid
//! GGUF containing only the tensors that stage will read, copying the
//! **already-quantized** blocks byte-for-byte. Nothing is dequantized,
//! re-quantized, or otherwise touched, so a stage loaded from a shard is
//! bit-identical to the same stage loaded from the full file.
//!
//! Tensor sizes are derived from the gaps between consecutive data offsets
//! rather than from a ggml type-size table. GGUF pads every tensor to
//! `general.alignment`, so the gap is the tensor plus its padding — copying the
//! whole run is exact and, unlike a hand-written type table, cannot silently
//! rot when a new quantization format appears.

use std::collections::BTreeMap;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use cobble_core::gguf::{GgufMetadata, TensorInfo, Value};
use cobble_core::{ModelConfig, StageAssignment};

const GGUF_MAGIC: u32 = 0x4655_4747;
/// Copy buffer for moving tensor blocks. Large enough that a 200 MB shard is
/// a few hundred reads, small enough to be irrelevant on a phone.
const COPY_CHUNK: usize = 1 << 20;

#[derive(Debug, thiserror::Error)]
pub enum ShardError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Gguf(#[from] cobble_core::gguf::GgufError),
    #[error("model is missing tensor `{0}`, which this stage needs")]
    MissingTensor(String),
    #[error("tensor `{name}` starts at {offset}, which is not a multiple of the {alignment}-byte alignment")]
    Misaligned {
        name: String,
        offset: u64,
        alignment: u64,
    },
    #[error("tensors `{a}` and `{b}` share data offset {offset}")]
    DuplicateOffset { a: String, b: String, offset: u64 },
    #[error("tensor data section is truncated: need {need} bytes, file has {have}")]
    Truncated { need: u64, have: u64 },
    #[error("metadata key `{0}` is an empty array, so its element type is unknowable")]
    EmptyArray(String),
}

/// The tensors a stage reads, in the order the backends ask for them.
///
/// Mirrors `CpuBackend::load` exactly: the embedding when the stage owns it,
/// the final norm and LM head when it owns the head (falling back to the
/// embedding matrix for tied models), and every block in its span.
pub fn tensors_for(assignment: &StageAssignment, cfg: &ModelConfig) -> Vec<String> {
    let mut names = Vec::new();
    if assignment.owns_embedding || (assignment.owns_head && cfg.tied_embeddings) {
        names.push("token_embd.weight".to_string());
    }
    if assignment.owns_head {
        names.push("output_norm.weight".to_string());
        if !cfg.tied_embeddings {
            names.push("output.weight".to_string());
        }
    }
    for layer in assignment.span.start..assignment.span.end {
        names.push(format!("blk.{layer}."));
    }
    names
}

/// Resolve [`tensors_for`] against a model's actual tensor table.
///
/// Block entries are prefixes (`blk.3.`) because the per-layer tensor set
/// differs by architecture — qwen2 carries QKV biases, llama does not — and the
/// shard must not depend on knowing which.
fn select<'a>(
    meta: &'a GgufMetadata,
    assignment: &StageAssignment,
    cfg: &ModelConfig,
) -> Result<Vec<&'a TensorInfo>, ShardError> {
    let mut chosen: Vec<&TensorInfo> = Vec::new();
    for want in tensors_for(assignment, cfg) {
        if let Some(prefix) = want.strip_suffix('.') {
            let prefix = format!("{prefix}.");
            let before = chosen.len();
            chosen.extend(meta.tensors.iter().filter(|t| t.name.starts_with(&prefix)));
            if chosen.len() == before {
                return Err(ShardError::MissingTensor(format!("{prefix}*")));
            }
        } else {
            chosen.push(
                meta.tensor(&want)
                    .ok_or_else(|| ShardError::MissingTensor(want.clone()))?,
            );
        }
    }
    // A tied model asks for token_embd.weight twice (embedding and head).
    chosen.sort_by_key(|t| t.offset);
    chosen.dedup_by_key(|t| t.offset);
    Ok(chosen)
}

/// Byte length of every tensor's data block, keyed by data offset.
///
/// Derived from the distance to the next block, so the value includes the
/// tensor's alignment padding.
fn block_lengths(meta: &GgufMetadata, file_len: u64) -> Result<BTreeMap<u64, u64>, ShardError> {
    let mut ordered: Vec<&TensorInfo> = meta.tensors.iter().collect();
    ordered.sort_by_key(|t| t.offset);

    let data_len = file_len
        .checked_sub(meta.data_offset)
        .ok_or(ShardError::Truncated {
            need: meta.data_offset,
            have: file_len,
        })?;

    let mut lengths = BTreeMap::new();
    for (i, t) in ordered.iter().enumerate() {
        if t.offset % meta.alignment != 0 {
            return Err(ShardError::Misaligned {
                name: t.name.clone(),
                offset: t.offset,
                alignment: meta.alignment,
            });
        }
        let end = match ordered.get(i + 1) {
            Some(next) => {
                if next.offset == t.offset {
                    return Err(ShardError::DuplicateOffset {
                        a: t.name.clone(),
                        b: next.name.clone(),
                        offset: t.offset,
                    });
                }
                next.offset
            }
            None => data_len,
        };
        if end > data_len {
            return Err(ShardError::Truncated {
                need: meta.data_offset + end,
                have: file_len,
            });
        }
        lengths.insert(t.offset, end - t.offset);
    }
    Ok(lengths)
}

/// Serialize a metadata value, tag first, exactly as GGUF expects it.
fn write_value(out: &mut Vec<u8>, key: &str, value: &Value) -> Result<(), ShardError> {
    fn tag(v: &Value) -> u32 {
        match v {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::String(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }
    fn body(out: &mut Vec<u8>, key: &str, v: &Value) -> Result<(), ShardError> {
        match v {
            Value::U8(x) => out.push(*x),
            Value::I8(x) => out.push(*x as u8),
            Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
            Value::Bool(x) => out.push(*x as u8),
            Value::String(s) => write_string(out, s),
            Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
            Value::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
            Value::Array(items) => {
                // The element type lives in the array header, not per item, so
                // an empty array carries no way to recover it.
                let elem = items
                    .first()
                    .ok_or_else(|| ShardError::EmptyArray(key.to_string()))?;
                out.extend_from_slice(&tag(elem).to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    body(out, key, item)?;
                }
            }
        }
        Ok(())
    }
    out.extend_from_slice(&tag(value).to_le_bytes());
    body(out, key, value)
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Write a shard for `assignment` to `out`, returning the bytes written.
///
/// Output is deterministic — metadata keys are emitted in sorted order and
/// tensors in source-offset order — so the same (model, span) always produces
/// the same bytes, and the shard can be addressed by its hash.
pub fn write_shard(
    source: &Path,
    assignment: &StageAssignment,
    cfg: &ModelConfig,
    out: &mut impl Write,
) -> Result<u64, ShardError> {
    let meta = cobble_core::gguf::read_metadata(source)?;
    let file_len = std::fs::metadata(source)?.len();
    let lengths = block_lengths(&meta, file_len)?;
    let chosen = select(&meta, assignment, cfg)?;

    // Lay the selected blocks out back to back. Every length is a multiple of
    // the alignment (it is the gap between two aligned offsets), so contiguous
    // placement keeps every tensor aligned without inserting new padding.
    let mut new_offsets = Vec::with_capacity(chosen.len());
    let mut cursor = 0u64;
    for t in &chosen {
        new_offsets.push(cursor);
        cursor += lengths[&t.offset];
    }
    let data_bytes = cursor;

    let mut header = Vec::with_capacity(1 << 16);
    header.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    header.extend_from_slice(&meta.version.to_le_bytes());
    header.extend_from_slice(&(chosen.len() as u64).to_le_bytes());
    header.extend_from_slice(&(meta.kv.len() as u64).to_le_bytes());

    // BTreeMap: sorted keys make the output byte-for-byte reproducible, which a
    // HashMap's iteration order would not.
    for (key, value) in meta.kv.iter().collect::<BTreeMap<_, _>>() {
        write_string(&mut header, key);
        write_value(&mut header, key, value)?;
    }

    for (t, offset) in chosen.iter().zip(&new_offsets) {
        write_string(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
    }

    let data_start = (header.len() as u64).div_ceil(meta.alignment) * meta.alignment;
    header.resize(data_start as usize, 0);
    out.write_all(&header)?;

    let mut src = std::fs::File::open(source)?;
    let mut buf = vec![0u8; COPY_CHUNK];
    for t in &chosen {
        let len = lengths[&t.offset];
        src.seek(SeekFrom::Start(meta.data_offset + t.offset))?;
        let mut left = len;
        while left > 0 {
            let n = (left as usize).min(buf.len());
            src.read_exact(&mut buf[..n])?;
            out.write_all(&buf[..n])?;
            left -= n as u64;
        }
    }

    Ok(data_start + data_bytes)
}

/// Write a shard to a file. Returns its size in bytes.
pub fn write_shard_file(
    source: &Path,
    assignment: &StageAssignment,
    cfg: &ModelConfig,
    dest: &Path,
) -> Result<u64, ShardError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = BufWriter::new(std::fs::File::create(dest)?);
    let n = write_shard(source, assignment, cfg, &mut file)?;
    file.flush()?;
    Ok(n)
}

/// Stable identifier for a (model, span) pair, used as the cache key.
pub fn shard_id(model_id: &str, assignment: &StageAssignment) -> String {
    format!(
        "{model_id}-{}-{}{}{}",
        assignment.span.start,
        assignment.span.end,
        if assignment.owns_embedding { "-e" } else { "" },
        if assignment.owns_head { "-h" } else { "" },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cobble_core::LayerSpan;

    fn cfg(tied: bool) -> ModelConfig {
        ModelConfig {
            arch: "qwen2".into(),
            n_layers: 4,
            n_heads: 2,
            n_kv_heads: 1,
            hidden_size: 8,
            ffn_hidden: 16,
            head_dim: 4,
            rope_theta: 1e6,
            rms_eps: 1e-6,
            vocab_size: 3,
            rope_neox: true,
            qkv_bias: true,
            tied_embeddings: tied,
        }
    }

    fn assignment(start: usize, end: usize, embed: bool, head: bool) -> StageAssignment {
        StageAssignment {
            span: LayerSpan { start, end },
            owns_embedding: embed,
            owns_head: head,
        }
    }

    #[test]
    fn selects_only_the_span_plus_owned_tensors() {
        let a = assignment(1, 3, false, false);
        assert_eq!(
            tensors_for(&a, &cfg(true)),
            vec!["blk.1.".to_string(), "blk.2.".to_string()]
        );

        // Tied model: the head reuses the embedding matrix, so no output.weight.
        let a = assignment(0, 2, true, true);
        let names = tensors_for(&a, &cfg(true));
        assert!(names.contains(&"token_embd.weight".to_string()));
        assert!(names.contains(&"output_norm.weight".to_string()));
        assert!(!names.contains(&"output.weight".to_string()));

        // Untied model: the head needs its own matrix.
        let names = tensors_for(&assignment(0, 2, false, true), &cfg(false));
        assert!(names.contains(&"output.weight".to_string()));
        assert!(!names.contains(&"token_embd.weight".to_string()));
    }

    #[test]
    fn shard_id_distinguishes_spans_and_roles() {
        let base = shard_id("m", &assignment(0, 12, true, true));
        assert_ne!(base, shard_id("m", &assignment(0, 12, false, false)));
        assert_ne!(base, shard_id("m", &assignment(0, 13, true, true)));
        assert_ne!(base, shard_id("other", &assignment(0, 12, true, true)));
        // Same inputs must always agree, or caches would never hit.
        assert_eq!(base, shard_id("m", &assignment(0, 12, true, true)));
    }
}
