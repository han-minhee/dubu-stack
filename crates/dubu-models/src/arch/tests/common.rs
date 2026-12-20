#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::deepseek41::CpuDeepSeekV41Model;
#[allow(unused_imports)]
use crate::arch::gemma4::CpuGemma4Model;
#[allow(unused_imports)]
use crate::arch::hy4_flash::CpuHy4FlashModel;
#[allow(unused_imports)]
use crate::arch::inkling2::CpuInkling2Model;
#[allow(unused_imports)]
use crate::arch::minimax_m3::CpuMiniMaxM3Model;
#[allow(unused_imports)]
use crate::arch::qwen4::CpuQwen4Model;
#[allow(unused_imports)]
use crate::config::{ModelArch, ModelConfig};
#[allow(unused_imports)]
use crate::model::TransformerModel;
#[allow(unused_imports)]
use crate::scratch::ExecutionScratch;
#[allow(unused_imports)]
use crate::weights::LoadOptions;
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
#[allow(unused_imports)]
use dubu_kernels::{BackendPreference, UmaDevice};
#[allow(unused_imports)]
use dubu_kv::{KvDType, PagedKvCache};
#[allow(unused_imports)]
use std::path::PathBuf;

pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    pub(super) fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    pub(super) fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32(scale)).collect()
    }

    pub(super) fn norm_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| 0.8 + 0.4 * ((self.next_u32() as f32) / (u32::MAX as f32)))
            .collect()
    }
}

pub(super) struct TempGguf(pub(super) PathBuf);

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Owned GGUF builder that stores backing byte buffers and writes them through `GgufWriter`.
pub(super) struct GgufBuilder {
    pub(super) kvs: Vec<(String, GgufValue)>,
    pub(super) tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl GgufBuilder {
    pub(super) fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub(super) fn add_str(&mut self, k: &str, v: &str) {
        self.kvs
            .push((k.to_owned(), GgufValue::String(v.to_owned())));
    }

    pub(super) fn add_u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_owned(), GgufValue::U32(v)));
    }

    pub(super) fn add_f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_owned(), GgufValue::F32(v)));
    }

    pub(super) fn add_bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.to_owned(), GgufValue::Bool(v)));
    }

    pub(super) fn add_u32_array(&mut self, k: &str, v: &[u32]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::U32).collect()),
        ));
    }

    pub(super) fn add_i32_array(&mut self, k: &str, v: &[i32]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::I32).collect()),
        ));
    }

    pub(super) fn add_u64_array(&mut self, k: &str, v: &[u64]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::U64).collect()),
        ));
    }

    pub(super) fn add_bool_array(&mut self, k: &str, v: &[bool]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::Bool).collect()),
        ));
    }

    pub(super) fn add_f32_array(&mut self, k: &str, v: &[f32]) {
        self.kvs.push((
            k.to_owned(),
            GgufValue::Array(v.iter().copied().map(GgufValue::F32).collect()),
        ));
    }

    pub(super) fn add_vec(&mut self, name: &str, v: &[f32]) {
        self.tensors
            .push((name.to_owned(), vec![v.len()], GgmlType::F32, f32_bytes(v)));
    }

    pub(super) fn add_mat(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        rng: &mut Rng,
        scale: f32,
    ) {
        let data = rng.vec(rows * cols, scale);
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows],
            GgmlType::F32,
            f32_bytes(&data),
        ));
    }

    pub(super) fn add_3d(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        slices: usize,
        rng: &mut Rng,
        scale: f32,
    ) {
        let data = rng.vec(slices * rows * cols, scale);
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::F32,
            f32_bytes(&data),
        ));
    }

    pub(super) fn add_mat_q8(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        rng: &mut Rng,
        scale: f32,
    ) {
        let mut raw = Vec::new();
        for _ in 0..rows {
            let row = rng.vec(cols, scale);
            raw.extend_from_slice(&dubu_core::quantize_q8_0_row(&row).unwrap());
        }
        self.tensors
            .push((name.to_owned(), vec![cols, rows], GgmlType::Q8_0, raw));
    }

    pub(super) fn add_3d_q8(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        slices: usize,
        rng: &mut Rng,
        scale: f32,
    ) {
        let mut raw = Vec::new();
        for _ in 0..slices * rows {
            let row = rng.vec(cols, scale);
            raw.extend_from_slice(&dubu_core::quantize_q8_0_row(&row).unwrap());
        }
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::Q8_0,
            raw,
        ));
    }

    pub(super) fn add_3d_mxfp4(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        slices: usize,
        rng: &mut Rng,
    ) {
        assert!(cols.is_multiple_of(32));
        let blocks_per_row = cols / 32;
        let mut raw = Vec::with_capacity(slices * rows * blocks_per_row * 17);
        for _ in 0..slices * rows * blocks_per_row {
            let e = 123u8 + ((rng.next_u32() % 5) as u8);
            raw.push(e);
            for _ in 0..16 {
                raw.push((rng.next_u32() & 0xFF) as u8);
            }
        }
        self.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::MXFP4,
            raw,
        ));
    }

    pub(super) fn open(&self, tag: &str) -> (TempGguf, GgufFile) {
        let mut w = GgufWriter::new();
        for (k, v) in &self.kvs {
            w.add_kv(k, v.clone());
        }
        for (name, dims, dt, bytes) in &self.tensors {
            w.add_tensor(name, dims.clone(), *dt, bytes);
        }
        let path = std::env::temp_dir().join(format!(
            "uma_frontier_test_{tag}_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).expect("write temp synthetic gguf");
        let gguf = GgufFile::open(&path).expect("open temp synthetic gguf");
        (TempGguf(path), gguf)
    }
}

pub(super) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub(super) fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub(super) fn assert_logits_close(tag: &str, gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{tag}: logit length mismatch");
    let mut max_diff = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        assert!(g.is_finite(), "{tag}: GPU logit[{i}] is non-finite ({g})");
        assert!(c.is_finite(), "{tag}: CPU logit[{i}] is non-finite ({c})");
        let d = (g - c).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    assert!(
        max_diff < tol,
        "{tag}: max_abs_diff={max_diff:.6} >= {tol:.6} at idx {max_idx} (gpu={}, cpu={})",
        gpu[max_idx],
        cpu[max_idx]
    );
    assert_eq!(
        argmax(gpu),
        argmax(cpu),
        "{tag}: argmax mismatch (gpu={}, cpu={}, max_diff={max_diff:.6})",
        argmax(gpu),
        argmax(cpu)
    );
}

pub(super) fn gpu_device() -> UmaDevice {
    UmaDevice::init(BackendPreference::Auto).expect("GPU device required for frontier parity tests")
}

pub(super) fn make_raw_3d(
    dt: dubu_core::DType,
    n_exp: usize,
    name: &str,
    rows: usize,
    cols: usize,
    seed: u8,
    b: &mut GgufBuilder,
) -> Vec<f32> {
    use dubu_core::{DType, dequantize_row};
    let row_b = dt.row_bytes(cols).unwrap();
    let total_rows = n_exp * rows;
    let mut raw = vec![0u8; total_rows * row_b];
    let mut f32_all = vec![0.0f32; total_rows * cols];
    let bs = dt.block_bytes();
    let nb = cols / dt.block_size();
    for r in 0..total_rows {
        for blk in 0..nb {
            let off = r * row_b + blk * bs;
            for k in 0..bs {
                raw[off + k] = ((r as u8).wrapping_mul(11)
                    ^ (blk as u8).wrapping_mul(7)
                    ^ (k as u8).wrapping_mul(5)
                    ^ seed)
                    | 0x01;
            }
            let s_bits =
                half::f16::from_f32(0.002 + (((r + blk) % 5) as f32) * 0.0005).to_le_bytes();
            match dt {
                DType::Q6_K => {
                    raw[off + 208] = s_bits[0];
                    raw[off + 209] = s_bits[1];
                }
                DType::Q4_K | DType::Q5_K | DType::Q5_1 => {
                    raw[off] = s_bits[0];
                    raw[off + 1] = s_bits[1];
                    raw[off + 2] = s_bits[0];
                    raw[off + 3] = s_bits[1];
                }
                DType::IQ3_XXS | DType::IQ4_NL | DType::Q8_0 => {
                    raw[off..off + 2].copy_from_slice(&s_bits)
                }
                _ => {}
            }
        }
        dequantize_row(
            dt,
            &raw[r * row_b..(r + 1) * row_b],
            &mut f32_all[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    b.tensors.push((
        name.to_owned(),
        vec![cols, rows, n_exp],
        GgmlType::from_dtype(dt).unwrap(),
        raw,
    ));
    f32_all
}
