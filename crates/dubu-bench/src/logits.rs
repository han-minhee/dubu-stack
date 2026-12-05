use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use half::f16;
use serde::{Deserialize, Serialize};

pub const LOGIT_MAGIC: &[u8; 8] = b"DUBULGT1";
pub const LOGIT_FORMAT_VERSION: u32 = 1;
const LOGIT_PREAMBLE_BYTES: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogitStorageMode {
    FullF16,
    TopKTail { k: u16 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogitChunkMeta {
    pub domain: String,
    pub chunk_idx: usize,
    pub corpus_sha256: String,
    pub token_ids: Vec<u32>,
    pub eval_start: usize,
    pub n_scored: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogitSnapshotHeader {
    pub version: u32,
    pub mode: LogitStorageMode,
    pub vocab_size: usize,
    pub model_id: String,
    pub model_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub kv_dtype: Option<String>,
    pub ctx_len: usize,
    pub chunks: Vec<LogitChunkMeta>,
}

#[derive(Debug, Clone)]
pub enum RefStepRecord {
    FullF16 {
        target_token: u32,
        top1_token: u32,
        max_logit: f32,
        lse: f32,
        /// Shifted `(logit - max_logit)` stored in IEEE f16 for every vocab entry.
        shifted_f16: Vec<f16>,
    },
    TopKTail {
        target_token: u32,
        ref_target_logp: f32,
        tail_prob: f32,
        top_k: Vec<(u32, f32)>,
    },
}

/// Streaming writer for `.dubu-logits` v1 binary snapshot files (`DUBULGT1`).
pub struct LogitSnapshotWriter {
    writer: BufWriter<File>,
    header: LogitSnapshotHeader,
    cursor: u64,
}

impl LogitSnapshotWriter {
    pub fn create(path: &Path, mut header: LogitSnapshotHeader) -> Result<Self> {
        header.version = LOGIT_FORMAT_VERSION;
        header.chunks.clear();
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
            .with_context(|| format!("failed to create logit snapshot {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        writer.write_all(LOGIT_MAGIC)?;
        writer.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            writer,
            header,
            cursor: LOGIT_PREAMBLE_BYTES,
        })
    }

    pub fn mode(&self) -> LogitStorageMode {
        self.header.mode
    }

    pub fn begin_chunk(&mut self, meta: LogitChunkMeta) {
        self.header.chunks.push(meta);
    }

    /// Encode and append one step's reference logits according to the configured storage mode.
    pub fn write_step(&mut self, target_token: u32, logits: &[f32]) -> Result<()> {
        if logits.len() != self.header.vocab_size {
            bail!(
                "logit length {} != snapshot vocab_size {}",
                logits.len(),
                self.header.vocab_size
            );
        }
        match self.header.mode {
            LogitStorageMode::FullF16 => {
                let (max_logit, top1_token, lse) = compute_max_top1_lse(logits);
                self.writer.write_all(&target_token.to_le_bytes())?;
                self.writer.write_all(&(top1_token as u32).to_le_bytes())?;
                self.writer.write_all(&max_logit.to_le_bytes())?;
                self.writer.write_all(&lse.to_le_bytes())?;
                for &v in logits {
                    let shifted = (v - max_logit).clamp(-65_504.0, 0.0);
                    let h = f16::from_f32(shifted);
                    self.writer.write_all(&h.to_bits().to_le_bytes())?;
                }
                self.cursor += 16 + (logits.len() as u64) * 2;
            }
            LogitStorageMode::TopKTail { k } => {
                let k_actual = (k as usize).min(logits.len()).max(1);
                let (max_logit, _top1, lse) = compute_max_top1_lse(logits);
                let log_norm = (max_logit as f64) + (lse as f64);
                let ref_target_logp = ((logits[target_token as usize] as f64) - log_norm) as f32;

                let mut pairs: Vec<(u32, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u32, v))
                    .collect();
                if k_actual < pairs.len() {
                    pairs.select_nth_unstable_by(k_actual, |a, b| b.1.total_cmp(&a.1));
                    pairs.truncate(k_actual);
                }
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

                let mut top_prob_sum = 0.0f64;
                for (id, raw_logit) in &mut pairs {
                    let lp = (*raw_logit as f64) - log_norm;
                    *raw_logit = lp as f32;
                    top_prob_sum += lp.exp();
                    let _ = id;
                }
                let tail_prob = (1.0 - top_prob_sum).clamp(0.0, 1.0) as f32;

                self.writer.write_all(&target_token.to_le_bytes())?;
                self.writer.write_all(&ref_target_logp.to_le_bytes())?;
                self.writer.write_all(&tail_prob.to_le_bytes())?;
                self.writer.write_all(&(k_actual as u16).to_le_bytes())?;
                for &(tok, lp) in &pairs {
                    self.writer.write_all(&tok.to_le_bytes())?;
                    self.writer.write_all(&lp.to_le_bytes())?;
                }
                self.cursor += 14 + (k_actual as u64) * 8;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<LogitSnapshotHeader> {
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

/// Streaming reader for `.dubu-logits` v1 binary snapshot files (`DUBULGT1`).
pub struct LogitSnapshotReader {
    reader: BufReader<File>,
    pub header: LogitSnapshotHeader,
}

impl LogitSnapshotReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .with_context(|| format!("failed to open logit snapshot {}", path.display()))?;
        let mut preamble = [0u8; 16];
        file.read_exact(&mut preamble)?;
        if &preamble[0..8] != LOGIT_MAGIC {
            bail!(
                "invalid logit snapshot magic in {} (expected DUBULGT1)",
                path.display()
            );
        }
        let header_offset = u64::from_le_bytes(preamble[8..16].try_into().unwrap());
        let file_len = file.metadata()?.len();
        if header_offset < LOGIT_PREAMBLE_BYTES || header_offset > file_len {
            bail!("corrupt logit snapshot header_offset={header_offset}");
        }
        file.seek(SeekFrom::Start(header_offset))?;
        let mut header_bytes = vec![0u8; (file_len - header_offset) as usize];
        file.read_exact(&mut header_bytes)?;
        let header: LogitSnapshotHeader = serde_json::from_slice(&header_bytes)
            .context("failed to decode logit snapshot header JSON")?;
        if header.version != LOGIT_FORMAT_VERSION {
            bail!(
                "unsupported logit snapshot version {} (expected {})",
                header.version,
                LOGIT_FORMAT_VERSION
            );
        }
        file.seek(SeekFrom::Start(LOGIT_PREAMBLE_BYTES))?;
        Ok(Self {
            reader: BufReader::with_capacity(1024 * 1024, file),
            header,
        })
    }

    pub fn read_step(&mut self) -> Result<RefStepRecord> {
        match self.header.mode {
            LogitStorageMode::FullF16 => {
                let mut hdr = [0u8; 16];
                self.reader.read_exact(&mut hdr)?;
                let target_token = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                let top1_token = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                let max_logit = f32::from_le_bytes(hdr[8..12].try_into().unwrap());
                let lse = f32::from_le_bytes(hdr[12..16].try_into().unwrap());
                let mut raw = vec![0u8; self.header.vocab_size * 2];
                self.reader.read_exact(&mut raw)?;
                let shifted_f16 = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                Ok(RefStepRecord::FullF16 {
                    target_token,
                    top1_token,
                    max_logit,
                    lse,
                    shifted_f16,
                })
            }
            LogitStorageMode::TopKTail { .. } => {
                let mut hdr = [0u8; 14];
                self.reader.read_exact(&mut hdr)?;
                let target_token = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                let ref_target_logp = f32::from_le_bytes(hdr[4..8].try_into().unwrap());
                let tail_prob = f32::from_le_bytes(hdr[8..12].try_into().unwrap());
                let k = u16::from_le_bytes(hdr[12..14].try_into().unwrap()) as usize;
                let mut raw = vec![0u8; k * 8];
                self.reader.read_exact(&mut raw)?;
                let mut top_k = Vec::with_capacity(k);
                for chunk in raw.as_chunks::<8>().0 {
                    let tok = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                    let lp = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
                    top_k.push((tok, lp));
                }
                Ok(RefStepRecord::TopKTail {
                    target_token,
                    ref_target_logp,
                    tail_prob,
                    top_k,
                })
            }
        }
    }
}

pub fn compute_max_top1_lse(logits: &[f32]) -> (f32, usize, f32) {
    let mut max_v = f32::NEG_INFINITY;
    let mut top1 = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > max_v {
            max_v = v;
            top1 = i;
        }
    }
    if !max_v.is_finite() {
        return (0.0, 0, (logits.len().max(1) as f32).ln());
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        let x = if v.is_finite() { v } else { f32::NEG_INFINITY };
        sum_exp += ((x - max_v) as f64).exp();
    }
    let lse = sum_exp.max(1e-30).ln() as f32;
    (max_v, top1, lse)
}
