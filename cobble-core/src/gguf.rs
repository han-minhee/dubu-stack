//! Minimal pure-Rust GGUF reader: header, metadata KV pairs, and the
//! tensor-info table. It does NOT read tensor data — backends load weights with
//! their own machinery (e.g. candle's `gguf_file`); this module exists so
//! cobble-core can extract `ModelConfig` and plan layer splits without any ML
//! framework dependency.
//!
//! Format reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use std::collections::HashMap;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use crate::config::ModelConfig;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("not a GGUF file (bad magic {0:#010x})")]
    BadMagic(u32),
    #[error("unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    #[error("invalid metadata value type {0}")]
    InvalidValueType(u32),
    #[error("invalid UTF-8 in string")]
    InvalidUtf8,
    #[error("missing metadata key `{0}`")]
    MissingKey(String),
    #[error("metadata key `{key}` has unexpected type (expected {expected})")]
    WrongType { key: String, expected: &'static str },
    #[error("unsupported architecture `{0}`")]
    UnsupportedArch(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Value::U8(v) => Some(v as usize),
            Value::U16(v) => Some(v as usize),
            Value::U32(v) => Some(v as usize),
            Value::U64(v) => usize::try_from(v).ok(),
            Value::I8(v) if v >= 0 => Some(v as usize),
            Value::I16(v) if v >= 0 => Some(v as usize),
            Value::I32(v) if v >= 0 => Some(v as usize),
            Value::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// Entry of the tensor-info table. `offset` is relative to the start of the
/// (aligned) tensor-data section.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGUF order (fastest-varying first, i.e. ggml's ne[]).
    pub dims: Vec<u64>,
    /// Raw ggml type id (0 = F32, 1 = F16, 12 = Q4_K, 14 = Q6_K, ...).
    pub ggml_type: u32,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufMetadata {
    pub version: u32,
    pub kv: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute file offset where the tensor-data section starts.
    pub data_offset: u64,
}

impl GgufMetadata {
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    fn require(&self, key: &str) -> Result<&Value, GgufError> {
        self.kv
            .get(key)
            .ok_or_else(|| GgufError::MissingKey(key.to_string()))
    }

    fn require_usize(&self, key: &str) -> Result<usize, GgufError> {
        self.require(key)?.as_usize().ok_or(GgufError::WrongType {
            key: key.to_string(),
            expected: "integer",
        })
    }
}

struct Reader<R> {
    r: R,
}

impl<R: Read> Reader<R> {
    fn u8(&mut self) -> Result<u8, GgufError> {
        let mut b = [0u8; 1];
        self.r.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        let mut b = [0u8; 2];
        self.r.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()? as usize;
        let mut buf = vec![0u8; len];
        self.r.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
    }
    fn value(&mut self, ty: u32) -> Result<Value, GgufError> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let count = self.u64()? as usize;
                let mut items = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    items.push(self.value(elem_ty)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => return Err(GgufError::InvalidValueType(other)),
        })
    }
}

pub fn read_metadata(path: &Path) -> Result<GgufMetadata, GgufError> {
    let file = std::fs::File::open(path)?;
    let mut rd = Reader {
        r: BufReader::new(file),
    };

    let magic = rd.u32()?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic(magic));
    }
    let version = rd.u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = rd.u64()? as usize;
    let kv_count = rd.u64()? as usize;

    let mut kv = HashMap::with_capacity(kv_count);
    for _ in 0..kv_count {
        let key = rd.string()?;
        let ty = rd.u32()?;
        let value = rd.value(ty)?;
        kv.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = rd.string()?;
        let n_dims = rd.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(rd.u64()?);
        }
        let ggml_type = rd.u32()?;
        let offset = rd.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let alignment = kv
        .get("general.alignment")
        .and_then(Value::as_usize)
        .map(|a| a as u64)
        .unwrap_or(DEFAULT_ALIGNMENT);
    let header_end = rd.r.stream_position()?;
    let data_offset = header_end.div_ceil(alignment) * alignment;

    Ok(GgufMetadata {
        version,
        kv,
        tensors,
        alignment,
        data_offset,
    })
}

/// Extract `ModelConfig` from GGUF metadata. Supports the llama-family
/// architectures cobble targets in milestone 1 ("qwen2", "llama").
pub fn extract_config(meta: &GgufMetadata) -> Result<ModelConfig, GgufError> {
    let arch = meta
        .require("general.architecture")?
        .as_str()
        .ok_or(GgufError::WrongType {
            key: "general.architecture".into(),
            expected: "string",
        })?
        .to_string();

    // Per-architecture conventions that GGUF metadata does not carry explicitly.
    // (llama.cpp hardcodes rope style and bias presence per architecture too.)
    let (rope_neox, qkv_bias) = match arch.as_str() {
        "qwen2" => (true, true),
        "llama" => (false, false),
        other => return Err(GgufError::UnsupportedArch(other.to_string())),
    };

    let k = |suffix: &str| format!("{arch}.{suffix}");

    let n_layers = meta.require_usize(&k("block_count"))?;
    let n_heads = meta.require_usize(&k("attention.head_count"))?;
    let n_kv_heads = meta
        .kv
        .get(&k("attention.head_count_kv"))
        .and_then(Value::as_usize)
        .unwrap_or(n_heads);
    let hidden_size = meta.require_usize(&k("embedding_length"))?;
    let ffn_hidden = meta.require_usize(&k("feed_forward_length"))?;
    let head_dim = meta
        .kv
        .get(&k("attention.key_length"))
        .and_then(Value::as_usize)
        .unwrap_or(hidden_size / n_heads);
    let rope_theta = meta
        .kv
        .get(&k("rope.freq_base"))
        .and_then(Value::as_f64)
        .unwrap_or(10_000.0) as f32;
    let rms_eps = meta
        .kv
        .get(&k("attention.layer_norm_rms_epsilon"))
        .and_then(Value::as_f64)
        .unwrap_or(1e-5);
    let vocab_size = match meta.kv.get(&k("vocab_size")).and_then(Value::as_usize) {
        Some(v) => v,
        None => meta
            .require("tokenizer.ggml.tokens")?
            .as_array()
            .ok_or(GgufError::WrongType {
                key: "tokenizer.ggml.tokens".into(),
                expected: "array",
            })?
            .len(),
    };
    let tied_embeddings = meta.tensor("output.weight").is_none();

    Ok(ModelConfig {
        arch,
        n_layers,
        n_heads,
        n_kv_heads,
        hidden_size,
        ffn_hidden,
        head_dim,
        rope_theta,
        rms_eps,
        vocab_size,
        rope_neox,
        qkv_bias,
        tied_embeddings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny GGUF writer, just enough to build fixtures for the reader.
    struct Writer {
        buf: Vec<u8>,
    }

    impl Writer {
        fn new(tensor_count: u64, kv_count: u64) -> Self {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&tensor_count.to_le_bytes());
            buf.extend_from_slice(&kv_count.to_le_bytes());
            Self { buf }
        }
        fn string(&mut self, s: &str) {
            self.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            self.buf.extend_from_slice(s.as_bytes());
        }
        fn kv_str(&mut self, key: &str, v: &str) {
            self.string(key);
            self.buf.extend_from_slice(&8u32.to_le_bytes());
            self.string(v);
        }
        fn kv_u32(&mut self, key: &str, v: u32) {
            self.string(key);
            self.buf.extend_from_slice(&4u32.to_le_bytes());
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(&mut self, key: &str, v: f32) {
            self.string(key);
            self.buf.extend_from_slice(&6u32.to_le_bytes());
            self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        fn kv_str_array(&mut self, key: &str, items: &[&str]) {
            self.string(key);
            self.buf.extend_from_slice(&9u32.to_le_bytes());
            self.buf.extend_from_slice(&8u32.to_le_bytes());
            self.buf
                .extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                self.string(it);
            }
        }
        fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
            self.string(name);
            self.buf
                .extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                self.buf.extend_from_slice(&d.to_le_bytes());
            }
            self.buf.extend_from_slice(&ggml_type.to_le_bytes());
            self.buf.extend_from_slice(&offset.to_le_bytes());
        }
    }

    fn write_fixture() -> tempdir_path::TempFile {
        let mut w = Writer::new(2, 9);
        w.kv_str("general.architecture", "qwen2");
        w.kv_u32("qwen2.block_count", 24);
        w.kv_u32("qwen2.attention.head_count", 14);
        w.kv_u32("qwen2.attention.head_count_kv", 2);
        w.kv_u32("qwen2.embedding_length", 896);
        w.kv_u32("qwen2.feed_forward_length", 4864);
        w.kv_f32("qwen2.rope.freq_base", 1_000_000.0);
        w.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6);
        w.kv_str_array("tokenizer.ggml.tokens", &["<a>", "<b>", "<c>"]);
        w.tensor("token_embd.weight", &[896, 3], 0, 0);
        w.tensor("blk.0.attn_q.weight", &[896, 896], 12, 10752);
        tempdir_path::TempFile::with_bytes(&w.buf)
    }

    /// Minimal self-cleaning temp file helper.
    mod tempdir_path {
        pub struct TempFile(pub std::path::PathBuf);
        impl TempFile {
            pub fn with_bytes(bytes: &[u8]) -> Self {
                let path = std::env::temp_dir().join(format!(
                    "cobble-gguf-test-{}-{}.gguf",
                    std::process::id(),
                    std::thread::current()
                        .name()
                        .unwrap_or("t")
                        .replace("::", "-"),
                ));
                std::fs::File::create(&path)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, bytes))
                    .unwrap();
                Self(path)
            }
        }
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }

    #[test]
    fn parses_synthetic_qwen2_fixture() {
        let tmp = write_fixture();
        let meta = read_metadata(&tmp.0).unwrap();
        assert_eq!(meta.version, 3);
        assert_eq!(meta.tensors.len(), 2);
        assert_eq!(meta.tensor("blk.0.attn_q.weight").unwrap().ggml_type, 12);
        assert_eq!(meta.data_offset % meta.alignment, 0);

        let cfg = extract_config(&meta).unwrap();
        assert_eq!(cfg.arch, "qwen2");
        assert_eq!(cfg.n_layers, 24);
        assert_eq!(cfg.n_heads, 14);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.hidden_size, 896);
        assert_eq!(cfg.ffn_hidden, 4864);
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.rope_theta, 1_000_000.0);
        assert_eq!(cfg.vocab_size, 3); // from tokens array fallback
        assert!(cfg.rope_neox && cfg.qkv_bias);
        assert!(cfg.tied_embeddings); // no output.weight tensor in fixture
    }

    #[test]
    fn rejects_bad_magic() {
        let tmp = tempdir_path::TempFile::with_bytes(b"NOPEnope");
        assert!(matches!(read_metadata(&tmp.0), Err(GgufError::BadMagic(_))));
    }

    // Run with: cargo test -p cobble-core -- --ignored
    // Requires a real model at $COBBLE_TEST_GGUF.
    #[test]
    #[ignore]
    fn parses_real_model() {
        let path = std::env::var("COBBLE_TEST_GGUF").expect("set COBBLE_TEST_GGUF");
        let meta = read_metadata(Path::new(&path)).unwrap();
        let cfg = extract_config(&meta).unwrap();
        assert!(cfg.n_layers > 0 && cfg.vocab_size > 0);
        eprintln!("{cfg:#?}");
    }
}
