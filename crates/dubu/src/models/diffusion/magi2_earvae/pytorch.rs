use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::{Conv1dWeights, ConvTranspose1dWeights, weight_norm_combine};

// Minimal pure-Rust PyTorch `.pyt` (STORE ZIP + Pickle v2) reader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ZipEntry {
    data_offset: u64,
    size: u64,
    method: u16,
}

#[derive(Debug, Clone)]
struct PytTensorEntry {
    storage_key: String,
    dtype: String,
    offset_elems: usize,
    shape: Vec<usize>,
}

pub(super) struct PytZipReader {
    file: File,
    prefix: String,
    entries: BTreeMap<String, ZipEntry>,
    tensors: BTreeMap<String, PytTensorEntry>,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16> {
    let s = buf.get(off..off + 2).context("zip u16 oob")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let s = buf.get(off..off + 4).context("zip u32 oob")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_zip_store_entries(file: &mut File) -> Result<BTreeMap<String, ZipEntry>> {
    let file_len = file.seek(SeekFrom::End(0)).context("zip seek end")?;
    let tail_len = file_len.min(65558) as usize;
    file.seek(SeekFrom::End(-(tail_len as i64)))
        .context("zip seek tail")?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail).context("zip read tail")?;

    let mut eocd_pos = None;
    if tail.len() >= 22 {
        for i in (0..=tail.len() - 22).rev() {
            if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let eocd = eocd_pos.context("zip EOCD signature not found")?;
    let cd_entries = read_u16_le(&tail, eocd + 10)? as usize;
    let cd_size = read_u32_le(&tail, eocd + 12)? as usize;
    let cd_offset = read_u32_le(&tail, eocd + 16)? as u64;

    file.seek(SeekFrom::Start(cd_offset))
        .context("zip seek central directory")?;
    let mut cd = vec![0u8; cd_size];
    file.read_exact(&mut cd).context("zip read central dir")?;

    let mut entries = BTreeMap::new();
    let mut pos = 0usize;
    for _ in 0..cd_entries {
        ensure!(
            cd.get(pos..pos + 4) == Some(&[0x50, 0x4b, 0x01, 0x02]),
            "invalid zip central directory header"
        );
        let method = read_u16_le(&cd, pos + 10)?;
        let uncomp_size = read_u32_le(&cd, pos + 24)? as u64;
        let name_len = read_u16_le(&cd, pos + 28)? as usize;
        let extra_len = read_u16_le(&cd, pos + 30)? as usize;
        let comment_len = read_u16_le(&cd, pos + 32)? as usize;
        let local_off = read_u32_le(&cd, pos + 42)? as u64;
        let name_bytes = cd
            .get(pos + 46..pos + 46 + name_len)
            .context("zip entry name oob")?;
        let name = String::from_utf8(name_bytes.to_vec()).context("zip entry name utf8")?;
        pos += 46 + name_len + extra_len + comment_len;

        // Resolve local header to find exact payload offset.
        file.seek(SeekFrom::Start(local_off))
            .context("zip seek local header")?;
        let mut lhdr = [0u8; 30];
        file.read_exact(&mut lhdr).context("zip read local hdr")?;
        ensure!(
            lhdr[0..4] == [0x50, 0x4b, 0x03, 0x04],
            "invalid zip local header for {name}"
        );
        let l_name_len = read_u16_le(&lhdr, 26)? as u64;
        let l_extra_len = read_u16_le(&lhdr, 28)? as u64;
        entries.insert(
            name,
            ZipEntry {
                data_offset: local_off + 30 + l_name_len + l_extra_len,
                size: uncomp_size,
                method,
            },
        );
    }
    Ok(entries)
}

#[derive(Debug, Clone)]
enum PklVal {
    None,
    #[allow(dead_code)]
    Bool(bool),
    Int(i64),
    Str(String),
    Global(#[allow(dead_code)] String, String),
    Tuple(Vec<PklVal>),
    Dict(BTreeMap<String, PklVal>),
    Storage {
        dtype: String,
        key: String,
    },
    Tensor(PytTensorEntry),
}

fn parse_pytorch_pickle_v2(data: &[u8]) -> Result<BTreeMap<String, PytTensorEntry>> {
    let mut pos = 0usize;
    let mut stack: Vec<PklVal> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    let mut memo: BTreeMap<u32, PklVal> = BTreeMap::new();

    let read_line = |p: &mut usize| -> Result<String> {
        let start = *p;
        let end = data[start..]
            .iter()
            .position(|&b| b == b'\n')
            .context("unterminated pickle line")?
            + start;
        *p = end + 1;
        String::from_utf8(data[start..end].to_vec()).context("pickle line utf8")
    };

    let result = loop {
        let op = *data.get(pos).context("unexpected EOF in pickle")?;
        pos += 1;
        match op {
            0x80 => {
                // PROTO
                let ver = *data.get(pos).context("pickle PROTO eof")?;
                pos += 1;
                ensure!(ver <= 4, "unsupported pickle protocol {ver}");
            }
            b'c' => {
                // GLOBAL
                let module = read_line(&mut pos)?;
                let name = read_line(&mut pos)?;
                stack.push(PklVal::Global(module, name));
            }
            b'}' => stack.push(PklVal::Dict(BTreeMap::new())),
            b')' => stack.push(PklVal::Tuple(Vec::new())),
            b'(' => marks.push(stack.len()),
            b't' => {
                let m = marks.pop().context("pickle TUPLE missing mark")?;
                let items = stack.split_off(m);
                stack.push(PklVal::Tuple(items));
            }
            0x85 => {
                let a = stack.pop().context("pickle TUPLE1 underflow")?;
                stack.push(PklVal::Tuple(vec![a]));
            }
            0x86 => {
                let b = stack.pop().context("pickle TUPLE2 underflow")?;
                let a = stack.pop().context("pickle TUPLE2 underflow")?;
                stack.push(PklVal::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack.pop().context("pickle TUPLE3 underflow")?;
                let b = stack.pop().context("pickle TUPLE3 underflow")?;
                let a = stack.pop().context("pickle TUPLE3 underflow")?;
                stack.push(PklVal::Tuple(vec![a, b, c]));
            }
            b'J' => {
                let s = data.get(pos..pos + 4).context("pickle BININT oob")?;
                pos += 4;
                stack.push(PklVal::Int(
                    i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64
                ));
            }
            b'K' => {
                let v = *data.get(pos).context("pickle BININT1 oob")?;
                pos += 1;
                stack.push(PklVal::Int(v as i64));
            }
            b'M' => {
                let v = read_u16_le(data, pos)?;
                pos += 2;
                stack.push(PklVal::Int(v as i64));
            }
            0x88 => stack.push(PklVal::Bool(true)),
            0x89 => stack.push(PklVal::Bool(false)),
            b'N' => stack.push(PklVal::None),
            b'X' => {
                let len = read_u32_le(data, pos)? as usize;
                pos += 4;
                let s = data.get(pos..pos + len).context("pickle BINUNICODE oob")?;
                pos += len;
                stack.push(PklVal::Str(
                    String::from_utf8(s.to_vec()).context("pickle BINUNICODE utf8")?,
                ));
            }
            b'q' => {
                let idx = *data.get(pos).context("pickle BINPUT oob")? as u32;
                pos += 1;
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            b'r' => {
                let idx = read_u32_le(data, pos)?;
                pos += 4;
                if let Some(top) = stack.last() {
                    memo.insert(idx, top.clone());
                }
            }
            b'h' => {
                let idx = *data.get(pos).context("pickle BINGET oob")? as u32;
                pos += 1;
                let v = memo.get(&idx).cloned().context("pickle BINGET missing")?;
                stack.push(v);
            }
            b'j' => {
                let idx = read_u32_le(data, pos)?;
                pos += 4;
                let v = memo
                    .get(&idx)
                    .cloned()
                    .context("pickle LONG_BINGET missing")?;
                stack.push(v);
            }
            b'Q' => {
                // BINPERSID: ("storage", Global(_, dtype), key, location, numel)
                let pid = stack.pop().context("pickle BINPERSID underflow")?;
                if let PklVal::Tuple(items) = pid
                    && items.len() >= 3
                    && let PklVal::Global(_, dtype) = &items[1]
                    && let PklVal::Str(key) = &items[2]
                {
                    stack.push(PklVal::Storage {
                        dtype: dtype.clone(),
                        key: key.clone(),
                    });
                } else {
                    stack.push(PklVal::None);
                }
            }
            b'R' => {
                let args = stack.pop().context("pickle REDUCE args underflow")?;
                let func = stack.pop().context("pickle REDUCE func underflow")?;
                let PklVal::Tuple(arg_list) = args else {
                    stack.push(PklVal::None);
                    continue;
                };
                match func {
                    PklVal::Global(_, name) if name == "OrderedDict" => {
                        stack.push(PklVal::Dict(BTreeMap::new()));
                    }
                    PklVal::Global(_, name) if name == "_rebuild_tensor_v2" => {
                        if arg_list.len() >= 3
                            && let PklVal::Storage { dtype, key } = &arg_list[0]
                            && let PklVal::Int(off) = arg_list[1]
                            && let PklVal::Tuple(sz) = &arg_list[2]
                        {
                            let mut shape = Vec::with_capacity(sz.len());
                            for d in sz {
                                if let PklVal::Int(v) = *d {
                                    shape.push(v.max(0) as usize);
                                }
                            }
                            stack.push(PklVal::Tensor(PytTensorEntry {
                                storage_key: key.clone(),
                                dtype: dtype.clone(),
                                offset_elems: off.max(0) as usize,
                                shape,
                            }));
                        } else {
                            stack.push(PklVal::None);
                        }
                    }
                    PklVal::Global(_, name) if name == "_rebuild_parameter" => {
                        stack.push(arg_list.into_iter().next().unwrap_or(PklVal::None));
                    }
                    _ => stack.push(PklVal::None),
                }
            }
            b's' => {
                let val = stack.pop().context("pickle SETITEM val")?;
                let key = stack.pop().context("pickle SETITEM key")?;
                if let (Some(PklVal::Dict(d)), PklVal::Str(k)) = (stack.last_mut(), key) {
                    d.insert(k, val);
                }
            }
            b'u' => {
                let m = marks.pop().context("pickle SETITEMS missing mark")?;
                let items = stack.split_off(m);
                if let Some(PklVal::Dict(d)) = stack.last_mut() {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        if let PklVal::Str(ks) = k {
                            d.insert(ks, v);
                        }
                    }
                }
            }
            b'b' => {
                // BUILD (ignore state for OrderedDict)
                let _ = stack.pop();
            }
            b'.' => {
                break stack.pop().context("pickle STOP empty stack")?;
            }
            other => {
                anyhow::bail!(
                    "unsupported pickle opcode 0x{other:02x} at byte {}",
                    pos - 1
                );
            }
        }
    };

    let PklVal::Dict(dict) = result else {
        anyhow::bail!("expected top-level dict in PyTorch state_dict");
    };
    let mut tensors = BTreeMap::new();
    for (k, v) in dict {
        if let PklVal::Tensor(t) = v {
            tensors.insert(k, t);
        }
    }
    Ok(tensors)
}

impl PytZipReader {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let entries = parse_zip_store_entries(&mut file)?;
        let pkl_name = entries
            .keys()
            .find(|k| k.ends_with("/data.pkl") || k.as_str() == "data.pkl")
            .cloned()
            .context("data.pkl not found in .pyt archive")?;
        let prefix = pkl_name.strip_suffix("data.pkl").unwrap_or("").to_string();
        let bo_name = format!("{prefix}byteorder");
        if let Some(bo_entry) = entries.get(&bo_name) {
            ensure!(bo_entry.method == 0, "compressed byteorder unsupported");
            file.seek(SeekFrom::Start(bo_entry.data_offset))?;
            let mut bo = vec![0u8; bo_entry.size as usize];
            file.read_exact(&mut bo)?;
            ensure!(
                bo.trim_ascii() == b"little",
                "only little-endian .pyt checkpoints are supported"
            );
        }
        let pkl_entry = entries
            .get(&pkl_name)
            .cloned()
            .context("missing data.pkl entry")?;
        ensure!(pkl_entry.method == 0, "compressed data.pkl unsupported");
        file.seek(SeekFrom::Start(pkl_entry.data_offset))?;
        let mut pkl_bytes = vec![0u8; pkl_entry.size as usize];
        file.read_exact(&mut pkl_bytes)?;
        let tensors = parse_pytorch_pickle_v2(&pkl_bytes)?;
        Ok(Self {
            file,
            prefix,
            entries,
            tensors,
        })
    }

    pub(super) fn read_f32(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor '{name}' in .pyt"))?
            .clone();
        ensure!(
            meta.dtype == "FloatStorage",
            "unsupported dtype '{}' for '{name}' (expected FloatStorage)",
            meta.dtype
        );
        let entry_name = format!("{}data/{}", self.prefix, meta.storage_key);
        let entry = self
            .entries
            .get(&entry_name)
            .with_context(|| format!("missing zip storage '{entry_name}'"))?;
        ensure!(
            entry.method == 0,
            "compressed zip storage '{entry_name}' unsupported"
        );
        let numel: usize = meta.shape.iter().product();
        let byte_off = entry.data_offset + (meta.offset_elems as u64) * 4;
        let byte_len = numel * 4;
        ensure!(
            byte_off + byte_len as u64 <= entry.data_offset + entry.size,
            "storage read out of bounds for '{name}'"
        );
        self.file.seek(SeekFrom::Start(byte_off))?;
        let mut raw = vec![0u8; byte_len];
        self.file.read_exact(&mut raw)?;
        let mut vals = Vec::with_capacity(numel);
        for &chunk in raw.as_chunks::<4>().0 {
            vals.push(f32::from_le_bytes(chunk));
        }
        Ok((vals, meta.shape))
    }

    pub(super) fn read_wn_conv1d(
        &mut self,
        prefix: &str,
        kernel: usize,
        dilation: usize,
        pad: usize,
        with_bias: bool,
    ) -> Result<Conv1dWeights> {
        let (g, _) = self.read_f32(&format!("{prefix}.weight_g"))?;
        let (v, v_shape) = self.read_f32(&format!("{prefix}.weight_v"))?;
        ensure!(v_shape.len() == 3, "expected 3D weight_v for {prefix}");
        let (out_c, in_c, k) = (v_shape[0], v_shape[1], v_shape[2]);
        ensure!(k == kernel, "kernel mismatch for {prefix}: {k} != {kernel}");
        let weight = weight_norm_combine(&g, &v, out_c, in_c * k)?;
        let bias = if with_bias {
            Some(self.read_f32(&format!("{prefix}.bias"))?.0)
        } else {
            None
        };
        Ok(Conv1dWeights {
            out_c,
            in_c,
            kernel: k,
            dilation,
            pad,
            weight,
            bias,
        })
    }

    pub(super) fn read_wn_conv_t1d(
        &mut self,
        prefix: &str,
        stride: usize,
    ) -> Result<ConvTranspose1dWeights> {
        let (g, _) = self.read_f32(&format!("{prefix}.weight_g"))?;
        let (v, v_shape) = self.read_f32(&format!("{prefix}.weight_v"))?;
        ensure!(v_shape.len() == 3, "expected 3D weight_v for {prefix}");
        let (in_c, out_c, k) = (v_shape[0], v_shape[1], v_shape[2]);
        let weight = weight_norm_combine(&g, &v, in_c, out_c * k)?;
        let bias = self.read_f32(&format!("{prefix}.bias"))?.0;
        Ok(ConvTranspose1dWeights {
            in_c,
            out_c,
            kernel: k,
            stride,
            pad: stride.div_ceil(2),
            weight,
            bias,
        })
    }
}
