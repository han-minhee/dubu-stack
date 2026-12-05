use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

pub const ACT_MAGIC: &[u8; 8] = b"DUBUACT1";
pub const ACT_FORMAT_VERSION: u32 = 1;
const ACT_PREAMBLE_BYTES: u64 = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActRecordMeta {
    pub layer_idx: usize,
    pub layer_kind: String,
    pub n_tokens: usize,
    pub hidden_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActSnapshotHeader {
    pub version: u32,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub hidden_dim: usize,
    pub prompt_tokens: Vec<u32>,
    pub layer_indices: Vec<usize>,
    pub records: Vec<ActRecordMeta>,
}

/// Per-layer hidden-state drift metrics comparing a quantized/modified candidate
/// against a saved `.dubu-acts` reference snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerDriftMetrics {
    pub layer_idx: usize,
    pub layer_kind: String,
    pub n_elements: usize,
    pub cosine_similarity: f64,
    pub rel_l2_error: f64,
    pub sqnr_db: f64,
    pub max_abs_err: f64,
    pub ref_rms: f64,
    pub cand_rms: f64,
    pub rms_ratio: f64,
}

/// Streaming writer for `.dubu-acts` v1 binary layer-activation snapshot files (`DUBUACT1`).
pub struct ActSnapshotWriter {
    writer: BufWriter<File>,
    header: ActSnapshotHeader,
    cursor: u64,
}

impl ActSnapshotWriter {
    pub fn create(path: &Path, mut header: ActSnapshotHeader) -> Result<Self> {
        header.version = ACT_FORMAT_VERSION;
        header.records.clear();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("failed to create activation snapshot {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        writer.write_all(ACT_MAGIC)?;
        writer.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            writer,
            header,
            cursor: ACT_PREAMBLE_BYTES,
        })
    }

    pub fn write_record(
        &mut self,
        layer_idx: usize,
        layer_kind: impl Into<String>,
        data: &[f32],
    ) -> Result<()> {
        let hidden_dim = self.header.hidden_dim;
        if hidden_dim == 0 || !data.len().is_multiple_of(hidden_dim) {
            bail!(
                "activation vector length {} is not divisible by hidden_dim {}",
                data.len(),
                hidden_dim
            );
        }
        let n_tokens = data.len() / hidden_dim;
        for &v in data {
            self.writer.write_all(&v.to_le_bytes())?;
        }
        self.cursor += (data.len() as u64) * 4;
        self.header.records.push(ActRecordMeta {
            layer_idx,
            layer_kind: layer_kind.into(),
            n_tokens,
            hidden_dim,
        });
        Ok(())
    }

    pub fn finish(mut self) -> Result<ActSnapshotHeader> {
        let header_offset = self.cursor;
        let json = serde_json::to_vec(&self.header)?;
        self.writer.write_all(&json)?;
        self.writer.flush()?;

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| anyhow::anyhow!("flush failed: {}", e.error()))?;
        file.seek(SeekFrom::Start(8))?;
        file.write_all(&header_offset.to_le_bytes())?;
        file.flush()?;
        Ok(self.header)
    }
}

/// Streaming reader for `.dubu-acts` v1 binary layer-activation snapshot files (`DUBUACT1`).
pub struct ActSnapshotReader {
    reader: BufReader<File>,
    pub header: ActSnapshotHeader,
    next_idx: usize,
}

impl ActSnapshotReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open activation snapshot {}", path.display()))?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != ACT_MAGIC {
            bail!(
                "invalid activation snapshot magic in {} (expected DUBUACT1)",
                path.display()
            );
        }
        let mut off_bytes = [0u8; 8];
        file.read_exact(&mut off_bytes)?;
        let header_offset = u64::from_le_bytes(off_bytes);
        let file_len = file.metadata()?.len();
        if header_offset < ACT_PREAMBLE_BYTES || header_offset >= file_len {
            bail!(
                "corrupt activation snapshot header offset {} (file_len={})",
                header_offset,
                file_len
            );
        }
        file.seek(SeekFrom::Start(header_offset))?;
        let mut header_bytes = vec![0u8; (file_len - header_offset) as usize];
        file.read_exact(&mut header_bytes)?;
        let header: ActSnapshotHeader =
            serde_json::from_slice(&header_bytes).context("failed to parse .dubu-acts header")?;
        if header.version != ACT_FORMAT_VERSION {
            bail!(
                "unsupported activation snapshot version {} (expected {})",
                header.version,
                ACT_FORMAT_VERSION
            );
        }
        file.seek(SeekFrom::Start(ACT_PREAMBLE_BYTES))?;
        Ok(Self {
            reader: BufReader::with_capacity(1024 * 1024, file),
            header,
            next_idx: 0,
        })
    }

    pub fn read_next_record(&mut self) -> Result<Option<(ActRecordMeta, Vec<f32>)>> {
        if self.next_idx >= self.header.records.len() {
            return Ok(None);
        }
        let meta = self.header.records[self.next_idx].clone();
        self.next_idx += 1;
        let len = meta.n_tokens * meta.hidden_dim;
        let mut raw = vec![0u8; len * 4];
        self.reader.read_exact(&mut raw)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(Some((meta, out)))
    }

    pub fn read_all(mut self) -> Result<Vec<(ActRecordMeta, Vec<f32>)>> {
        let mut out = Vec::with_capacity(self.header.records.len());
        while let Some(rec) = self.read_next_record()? {
            out.push(rec);
        }
        Ok(out)
    }
}

/// Compare candidate layer output activations against reference `.dubu-acts` activations.
pub fn compute_vector_drift(
    layer_idx: usize,
    layer_kind: impl Into<String>,
    reference: &[f32],
    candidate: &[f32],
) -> Result<LayerDriftMetrics> {
    if reference.len() != candidate.len() {
        bail!(
            "layer {} activation length mismatch: reference {} vs candidate {}",
            layer_idx,
            reference.len(),
            candidate.len()
        );
    }
    if reference.is_empty() {
        bail!("layer {} activation vector is empty", layer_idx);
    }

    let mut dot = 0.0f64;
    let mut ref_norm_sq = 0.0f64;
    let mut cand_norm_sq = 0.0f64;
    let mut err_norm_sq = 0.0f64;
    let mut max_abs_err = 0.0f64;

    for (&r_f32, &c_f32) in reference.iter().zip(candidate.iter()) {
        let r = r_f32 as f64;
        let c = c_f32 as f64;
        let diff = c - r;
        dot += r * c;
        ref_norm_sq += r * r;
        cand_norm_sq += c * c;
        err_norm_sq += diff * diff;
        max_abs_err = max_abs_err.max(diff.abs());
    }

    let n = reference.len() as f64;
    let cosine_similarity = if ref_norm_sq > 0.0 && cand_norm_sq > 0.0 {
        (dot / (ref_norm_sq.sqrt() * cand_norm_sq.sqrt())).clamp(-1.0, 1.0)
    } else if err_norm_sq == 0.0 {
        1.0
    } else {
        0.0
    };
    let rel_l2_error = if ref_norm_sq > 0.0 {
        (err_norm_sq / ref_norm_sq).sqrt()
    } else {
        err_norm_sq.sqrt()
    };
    let sqnr_db = if err_norm_sq > 1e-30 && ref_norm_sq > 0.0 {
        10.0 * (ref_norm_sq / err_norm_sq).log10()
    } else if err_norm_sq <= 1e-30 {
        120.0
    } else {
        0.0
    };
    let ref_rms = (ref_norm_sq / n).sqrt();
    let cand_rms = (cand_norm_sq / n).sqrt();
    let rms_ratio = if ref_rms > 0.0 {
        cand_rms / ref_rms
    } else if cand_rms == 0.0 {
        1.0
    } else {
        0.0
    };

    Ok(LayerDriftMetrics {
        layer_idx,
        layer_kind: layer_kind.into(),
        n_elements: reference.len(),
        cosine_similarity,
        rel_l2_error,
        sqnr_db,
        max_abs_err,
        ref_rms,
        cand_rms,
        rms_ratio,
    })
}
