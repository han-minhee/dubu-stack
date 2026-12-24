use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::core::align_up;

use crate::gguf::types::{GgmlType, GgufError, GgufValue, Result};

struct PendingTensor<'a> {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: &'a [u8],
}

/// Minimal GGUF v3 writer used for generating deterministic synthetic GGUF models in tests.
pub struct GgufWriter<'a> {
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<PendingTensor<'a>>,
    alignment: usize,
}

impl<'a> GgufWriter<'a> {
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }

    pub fn add_kv(&mut self, key: impl Into<String>, val: GgufValue) {
        let key = key.into();
        if key == "general.alignment"
            && let Some(align) = val.as_u32()
            && align > 0
            && align.is_power_of_two()
        {
            self.alignment = align as usize;
        }
        self.kv.push((key, val));
    }

    pub fn add_bool(&mut self, key: impl Into<String>, val: bool) {
        self.add_kv(key, GgufValue::Bool(val));
    }

    pub fn add_u32(&mut self, key: impl Into<String>, val: u32) {
        self.add_kv(key, GgufValue::U32(val));
    }

    pub fn add_u64(&mut self, key: impl Into<String>, val: u64) {
        self.add_kv(key, GgufValue::U64(val));
    }

    pub fn add_f32(&mut self, key: impl Into<String>, val: f32) {
        self.add_kv(key, GgufValue::F32(val));
    }

    pub fn add_str(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.add_kv(key, GgufValue::String(val.into()));
    }

    pub fn add_u32_array(&mut self, key: impl Into<String>, vals: &[u32]) {
        self.add_kv(
            key,
            GgufValue::Array(vals.iter().copied().map(GgufValue::U32).collect()),
        );
    }

    pub fn add_i32_array(&mut self, key: impl Into<String>, vals: &[i32]) {
        self.add_kv(
            key,
            GgufValue::Array(vals.iter().copied().map(GgufValue::I32).collect()),
        );
    }

    pub fn add_u64_array(&mut self, key: impl Into<String>, vals: &[u64]) {
        self.add_kv(
            key,
            GgufValue::Array(vals.iter().copied().map(GgufValue::U64).collect()),
        );
    }

    pub fn add_f32_array(&mut self, key: impl Into<String>, vals: &[f32]) {
        self.add_kv(
            key,
            GgufValue::Array(vals.iter().copied().map(GgufValue::F32).collect()),
        );
    }

    pub fn add_bool_array(&mut self, key: impl Into<String>, vals: &[bool]) {
        self.add_kv(
            key,
            GgufValue::Array(vals.iter().copied().map(GgufValue::Bool).collect()),
        );
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<usize>,
        ggml_type: GgmlType,
        data: &'a [u8],
    ) {
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.into_iter().map(|d| d as u64).collect(),
            ggml_type,
            data,
        });
    }

    pub fn add_tensor_3d(
        &mut self,
        name: impl Into<String>,
        ggml_type: GgmlType,
        cols: usize,
        rows: usize,
        slices: usize,
        data: &'a [u8],
    ) {
        self.add_tensor(name, vec![cols, rows, slices], ggml_type, data);
    }

    pub fn write_to(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(b"GGUF")?;
        w.write_all(&3u32.to_le_bytes())?;
        w.write_all(&(self.tensors.len() as u64).to_le_bytes())?;
        w.write_all(&(self.kv.len() as u64).to_le_bytes())?;

        let mut cursor = 24usize;
        for (k, v) in &self.kv {
            cursor += write_str(&mut w, k)?;
            cursor += write_value(&mut w, v)?;
        }

        let mut data_offset = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let aligned = align_up(data_offset, self.alignment);
            offsets.push(aligned);
            data_offset = aligned + t.data.len();

            cursor += write_str(&mut w, &t.name)?;
            w.write_all(&(t.dims.len() as u32).to_le_bytes())?;
            cursor += 4;
            for &d in &t.dims {
                w.write_all(&d.to_le_bytes())?;
                cursor += 8;
            }
            w.write_all(&(t.ggml_type as u32).to_le_bytes())?;
            w.write_all(&(aligned as u64).to_le_bytes())?;
            cursor += 12;
        }

        let data_base = align_up(cursor, self.alignment);
        if data_base > cursor {
            write_zero_pad(&mut w, data_base - cursor)?;
            cursor = data_base;
        }

        for (t, off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_base + *off;
            if target > cursor {
                write_zero_pad(&mut w, target - cursor)?;
                cursor = target;
            }
            w.write_all(t.data)?;
            cursor += t.data.len();
        }
        w.flush()?;
        Ok(())
    }
}

impl<'a> Default for GgufWriter<'a> {
    fn default() -> Self {
        Self::new()
    }
}

fn write_zero_pad<W: Write>(w: &mut W, mut count: usize) -> Result<()> {
    let pad = [0u8; 64];
    while count > 0 {
        let chunk = count.min(pad.len());
        w.write_all(&pad[..chunk])?;
        count -= chunk;
    }
    Ok(())
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<usize> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)?;
    Ok(8 + b.len())
}

fn value_type_code(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value_payload<W: Write>(w: &mut W, v: &GgufValue) -> Result<usize> {
    match v {
        GgufValue::U8(x) => {
            w.write_all(&[*x])?;
            Ok(1)
        }
        GgufValue::I8(x) => {
            w.write_all(&[*x as u8])?;
            Ok(1)
        }
        GgufValue::U16(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(2)
        }
        GgufValue::I16(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(2)
        }
        GgufValue::U32(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(4)
        }
        GgufValue::I32(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(4)
        }
        GgufValue::F32(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(4)
        }
        GgufValue::Bool(x) => {
            w.write_all(&[u8::from(*x)])?;
            Ok(1)
        }
        GgufValue::String(s) => write_str(w, s),
        GgufValue::Array(arr) => {
            let elem_ty = arr.first().map(value_type_code).unwrap_or(8);
            w.write_all(&elem_ty.to_le_bytes())?;
            w.write_all(&(arr.len() as u64).to_le_bytes())?;
            let mut n = 12usize;
            for item in arr {
                if value_type_code(item) != elem_ty {
                    return Err(GgufError::InvalidFormat(
                        "gguf array contains heterogeneous element types".into(),
                    ));
                }
                n += write_value_payload(w, item)?;
            }
            Ok(n)
        }
        GgufValue::U64(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(8)
        }
        GgufValue::I64(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(8)
        }
        GgufValue::F64(x) => {
            w.write_all(&x.to_le_bytes())?;
            Ok(8)
        }
    }
}

fn write_value<W: Write>(w: &mut W, v: &GgufValue) -> Result<usize> {
    let ty = value_type_code(v);
    w.write_all(&ty.to_le_bytes())?;
    Ok(4 + write_value_payload(w, v)?)
}
