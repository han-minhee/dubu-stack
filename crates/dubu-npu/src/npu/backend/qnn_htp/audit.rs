//! Pure-Rust SHA-256 + 20x bitwise determinism audit harness for Hexagon V81 HMX QNN HTP.
//!
//! No external hashing dependency is required here: FIPS 180-4 SHA-256 is implemented directly so
//! the deterministic audit works on every host target without feature gating.

use std::collections::BTreeSet;

use crate::npu::error::{NpuError, Result};

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Incremental FIPS 180-4 SHA-256 state.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let y = w[i - 2];
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..].fill(0);
            self.buffer_len = 64;
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }
        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let bytes = self.finalize();
        let mut s = String::with_capacity(64);
        for b in bytes {
            use core::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

/// Compute lowercase hex FIPS 180-4 SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize_hex()
}

/// Compute SHA-256 over IEEE-754 `f32` bit patterns in little-endian byte order.
pub fn sha256_f32_hex(values: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in values {
        h.update(&v.to_bits().to_le_bytes());
    }
    h.finalize_hex()
}

/// Deterministic logit-stage reduction over a matmul result `[m, n]`.
///
/// Fixed serial accumulation order and binary-exact projection weights make this reducer a
/// bitwise-stable stand-in for the engine logit projection stage.
pub fn deterministic_logit_projection(y: &[f32], m: usize, n: usize) -> Vec<f32> {
    debug_assert_eq!(y.len(), m * n);
    let mut logits = vec![0.0f32; n];
    for i in 0..m {
        let row = &y[i * n..(i + 1) * n];
        for j in 0..n {
            let q = ((i * 131 + j * 17) % 97) as i32 - 48;
            let w = (q as f32) * (1.0 / 64.0);
            logits[j] += row[j] * w;
        }
    }
    logits
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeterminismDiff {
    pub iteration: usize,
    pub element_index: usize,
    pub byte_offset: usize,
    pub expected_bits: u32,
    pub actual_bits: u32,
    pub expected: f32,
    pub actual: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeterminismIterationRecord {
    pub iteration: usize,
    pub output_sha256: String,
    pub logit_sha256: String,
    pub max_abs_diff_vs_baseline: f32,
    pub first_diff: Option<DeterminismDiff>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeterminismAuditReport {
    pub iterations: usize,
    pub m: usize,
    pub n: usize,
    pub records: Vec<DeterminismIterationRecord>,
    pub baseline_sha256: String,
    pub baseline_logit_sha256: String,
    pub unique_hashes: usize,
    pub unique_logit_hashes: usize,
    pub max_abs_diff: f32,
    pub first_mismatch: Option<DeterminismDiff>,
    pub passed: bool,
}

impl DeterminismAuditReport {
    /// Structured telemetry line consumed by win01/win02 harnesses.
    pub fn telemetry_line(&self, vtcm_mb: usize, arch: &str, shm: bool, mode: &str) -> String {
        format!(
            "[qnn-htp-audit] pass={}/{} unique_hashes={} logit_unique_hashes={} max_abs_diff={:.8e} vtcm_mb={} arch={} shm={} mode={} first_hash={}",
            if self.passed { self.iterations } else { 0 },
            self.iterations,
            self.unique_hashes,
            self.unique_logit_hashes,
            self.max_abs_diff,
            vtcm_mb,
            arch,
            shm,
            mode,
            self.baseline_sha256
        )
    }

    /// Exact variance details for every mismatch (iteration, element/byte offset, bits, hashes).
    pub fn failure_details(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "determinism audit FAILED: passed={} iterations={} unique_hashes={} unique_logit_hashes={} max_abs_diff={:.8e}\n",
            self.passed, self.iterations, self.unique_hashes, self.unique_logit_hashes, self.max_abs_diff
        ));
        out.push_str(&format!(
            "  baseline_hash={} baseline_logit_hash={}\n",
            self.baseline_sha256, self.baseline_logit_sha256
        ));
        for rec in &self.records {
            if rec.output_sha256 != self.baseline_sha256
                || rec.logit_sha256 != self.baseline_logit_sha256
                || rec.max_abs_diff_vs_baseline != 0.0
            {
                out.push_str(&format!(
                    "  iteration={} hash={} logit_hash={} max_abs_diff={:.8e}",
                    rec.iteration,
                    rec.output_sha256,
                    rec.logit_sha256,
                    rec.max_abs_diff_vs_baseline
                ));
                if let Some(diff) = &rec.first_diff {
                    out.push_str(&format!(
                        " first_diff_index={} byte_offset={} expected_bits=0x{:08x} actual_bits=0x{:08x} expected={:.8e} actual={:.8e}",
                        diff.element_index,
                        diff.byte_offset,
                        diff.expected_bits,
                        diff.actual_bits,
                        diff.expected,
                        diff.actual
                    ));
                }
                out.push('\n');
            }
        }
        out
    }
}

/// Execute `iterations` consecutive identical runs of a matmul + deterministic logit reduction.
///
/// Records every iteration's SHA-256 digest, max_abs_diff vs iteration 0, and the exact first
/// differing element/byte offset/bits when any variance appears.
pub fn run_determinism_audit(
    iterations: usize,
    m: usize,
    n: usize,
    mut run_matmul: impl FnMut(usize) -> Result<Vec<f32>>,
) -> Result<DeterminismAuditReport> {
    if iterations == 0 {
        return Err(NpuError::ShapeMismatch(
            "determinism audit requires iterations >= 1".into(),
        ));
    }
    if m == 0 || n == 0 {
        return Err(NpuError::ShapeMismatch(
            "determinism audit requires non-empty matmul output".into(),
        ));
    }
    let expected_len = m
        .checked_mul(n)
        .ok_or_else(|| NpuError::ShapeMismatch("determinism audit shape overflow".into()))?;

    let mut baseline_output: Option<Vec<f32>> = None;
    let mut baseline_logits: Option<Vec<f32>> = None;
    let mut baseline_hash = String::new();
    let mut baseline_logit_hash = String::new();
    let mut unique_hashes = BTreeSet::new();
    let mut unique_logit_hashes = BTreeSet::new();
    let mut records = Vec::with_capacity(iterations);
    let mut max_abs_diff = 0.0f32;
    let mut first_mismatch: Option<DeterminismDiff> = None;

    for iteration in 0..iterations {
        let output = run_matmul(iteration)?;
        if output.len() != expected_len {
            return Err(NpuError::ShapeMismatch(format!(
                "determinism audit iteration {iteration} returned {} elements, expected {expected_len}",
                output.len()
            )));
        }
        let logits = deterministic_logit_projection(&output, m, n);
        let output_hash = sha256_f32_hex(&output);
        let logit_hash = sha256_f32_hex(&logits);

        if iteration == 0 {
            baseline_output = Some(output.clone());
            baseline_logits = Some(logits.clone());
            baseline_hash = output_hash.clone();
            baseline_logit_hash = logit_hash.clone();
        }

        let base = baseline_output
            .as_ref()
            .expect("baseline set on iteration 0");
        let mut iter_max_diff = 0.0f32;
        let mut iter_first_diff: Option<DeterminismDiff> = None;
        for (idx, (&actual, &expected)) in output.iter().zip(base.iter()).enumerate() {
            let expected_bits = expected.to_bits();
            let actual_bits = actual.to_bits();
            if expected_bits != actual_bits {
                let diff = (actual - expected).abs();
                if diff > iter_max_diff {
                    iter_max_diff = diff;
                }
                if iter_first_diff.is_none() {
                    iter_first_diff = Some(DeterminismDiff {
                        iteration,
                        element_index: idx,
                        byte_offset: idx * core::mem::size_of::<f32>(),
                        expected_bits,
                        actual_bits,
                        expected,
                        actual,
                    });
                }
            }
        }
        let base_logits = baseline_logits
            .as_ref()
            .expect("baseline logits set on iteration 0");
        if let Some(logit_diff) = logits
            .iter()
            .zip(base_logits.iter())
            .position(|(a, b)| a.to_bits() != b.to_bits())
        {
            let expected_bits = base_logits[logit_diff].to_bits();
            let actual_bits = logits[logit_diff].to_bits();
            let diff = (logits[logit_diff] - base_logits[logit_diff]).abs();
            if diff > iter_max_diff {
                iter_max_diff = diff;
            }
            if iter_first_diff.is_none() {
                iter_first_diff = Some(DeterminismDiff {
                    iteration,
                    element_index: output.len() + logit_diff,
                    byte_offset: (output.len() + logit_diff) * core::mem::size_of::<f32>(),
                    expected_bits,
                    actual_bits,
                    expected: base_logits[logit_diff],
                    actual: logits[logit_diff],
                });
            }
        }

        unique_hashes.insert(output_hash.clone());
        unique_logit_hashes.insert(logit_hash.clone());
        max_abs_diff = max_abs_diff.max(iter_max_diff);
        if first_mismatch.is_none() {
            first_mismatch = iter_first_diff.clone();
        }
        records.push(DeterminismIterationRecord {
            iteration,
            output_sha256: output_hash,
            logit_sha256: logit_hash,
            max_abs_diff_vs_baseline: iter_max_diff,
            first_diff: iter_first_diff,
        });
    }

    let passed = unique_hashes.len() == 1
        && unique_logit_hashes.len() == 1
        && max_abs_diff == 0.0
        && first_mismatch.is_none();
    Ok(DeterminismAuditReport {
        iterations,
        m,
        n,
        records,
        baseline_sha256: baseline_hash,
        baseline_logit_sha256: baseline_logit_hash,
        unique_hashes: unique_hashes.len(),
        unique_logit_hashes: unique_logit_hashes.len(),
        max_abs_diff,
        first_mismatch,
        passed,
    })
}

/// Explicit `DUBU_NPU__MODE` validation for the determinism audit: never silently falls back
/// when the mode disables the NPU or is invalid.
pub fn parse_npu_mode_for_audit(raw: Option<&str>) -> std::result::Result<Option<String>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "off" | "none" | "disabled" => Err(
            "DUBU_NPU__MODE=off disables Hexagon HTP; determinism audit refuses to silently fall back"
                .into(),
        ),
        "auto" | "draft" | "prefill" | "hybrid" | "eco" => Ok(Some(lower)),
        other => Err(format!(
            "invalid DUBU_NPU__MODE='{other}' for determinism audit (expected auto/off/draft/prefill/hybrid/eco)"
        )),
    }
}

pub fn resolve_audit_npu_mode_from_env() -> std::result::Result<Option<String>, String> {
    let raw = std::env::var("DUBU_NPU__MODE").ok();
    parse_npu_mode_for_audit(raw.as_deref())
}

pub fn audit_npu_mode_label(mode: &Option<String>) -> &str {
    mode.as_deref().unwrap_or("unset")
}

/// Deterministic W8A16 fixture weights + activations for the live 20x audit.
pub struct W8A16Fixture {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub block_size: usize,
    pub x_f32: Vec<f32>,
    pub w_q8: Vec<i8>,
    pub w_scales_f16: Vec<u16>,
    pub w_kn_f16: Vec<u16>,
}

/// Build a deterministic W8A16 matmul fixture: INT8 weights `[n, k]` + FP16 block scales `[n, k/bs]`
/// dequantized to `[k, n]` FP16 weights and FP16-exact `[m, k]` activations.
pub fn build_w8a16_fixture(
    m: usize,
    k: usize,
    n: usize,
    block_size: usize,
) -> Result<W8A16Fixture> {
    if m == 0 || k == 0 || n == 0 {
        return Err(NpuError::ShapeMismatch(
            "W8A16 fixture requires non-zero m/k/n".into(),
        ));
    }
    let bs = block_size.max(16);
    let n_blocks = k.div_ceil(bs);

    let x_f32: Vec<f32> = (0..m * k)
        .map(|i| ((((i * 17 + 3) % 31) as i32 - 15) as f32) * (1.0 / 32.0))
        .collect();
    let w_q8: Vec<i8> = (0..n * k)
        .map(|i| ((((i * 13 + 7) % 127) as i32) - 63) as i8)
        .collect();
    let mut w_scales_f16 = Vec::with_capacity(n * n_blocks);
    for r in 0..n {
        for b in 0..n_blocks {
            let s = 0.015 + ((r * 3 + b) % 5) as f32 * 0.005;
            w_scales_f16.push(dubu_core::core::f32_to_f16_bits(s));
        }
    }
    let w_kn_f16 = super::ort::dequant_q8_to_f16_kn(&w_q8, &w_scales_f16, k, n, bs)?;
    Ok(W8A16Fixture {
        m,
        k,
        n,
        block_size: bs,
        x_f32,
        w_q8,
        w_scales_f16,
        w_kn_f16,
    })
}
