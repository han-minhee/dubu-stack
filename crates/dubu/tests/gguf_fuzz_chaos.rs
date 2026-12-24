use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use dubu::tooling::gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dubu_gguf_chaos_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

#[test]
fn adversarial_gguf_headers_return_err_without_oom_or_panic() {
    let dir = TempDir::new("adv");

    // 1. Huge tensor_count in 24-byte file.
    let mut b1 = Vec::new();
    b1.extend_from_slice(b"GGUF");
    push_u32(&mut b1, 3);
    push_u64(&mut b1, 1u64 << 40);
    push_u64(&mut b1, 0);
    let p1 = dir.0.join("huge_tensors.gguf");
    fs::write(&p1, &b1).unwrap();
    assert!(GgufFile::open(&p1).is_err());

    // 2. Huge string length (u64::MAX) in KV key.
    let mut b2 = Vec::new();
    b2.extend_from_slice(b"GGUF");
    push_u32(&mut b2, 3);
    push_u64(&mut b2, 0);
    push_u64(&mut b2, 1);
    push_u64(&mut b2, u64::MAX);
    let p2 = dir.0.join("huge_str.gguf");
    fs::write(&p2, &b2).unwrap();
    assert!(GgufFile::open(&p2).is_err());

    // 3. Deeply nested array (>16 levels) -> Err instead of stack overflow.
    let mut b3 = Vec::new();
    b3.extend_from_slice(b"GGUF");
    push_u32(&mut b3, 3);
    push_u64(&mut b3, 0);
    push_u64(&mut b3, 1);
    push_str(&mut b3, "deep");
    push_u32(&mut b3, 9);
    for _ in 0..200 {
        push_u32(&mut b3, 9);
        push_u64(&mut b3, 1);
    }
    push_u32(&mut b3, 4);
    push_u64(&mut b3, 1);
    push_u32(&mut b3, 7);
    let p3 = dir.0.join("deep_array.gguf");
    fs::write(&p3, &b3).unwrap();
    assert!(GgufFile::open(&p3).is_err());

    // 4. Huge n_dims (u32::MAX) on tensor.
    let mut b4 = Vec::new();
    b4.extend_from_slice(b"GGUF");
    push_u32(&mut b4, 3);
    push_u64(&mut b4, 1);
    push_u64(&mut b4, 0);
    push_str(&mut b4, "t");
    push_u32(&mut b4, u32::MAX);
    let p4 = dir.0.join("huge_ndims.gguf");
    fs::write(&p4, &b4).unwrap();
    assert!(GgufFile::open(&p4).is_err());

    // 5. Tensor offset wraparound (`offset = u64::MAX`) + dimension overflow `[1<<32, 1<<32]`.
    let mut b5 = Vec::new();
    b5.extend_from_slice(b"GGUF");
    push_u32(&mut b5, 3);
    push_u64(&mut b5, 1);
    push_u64(&mut b5, 0);
    push_str(&mut b5, "t");
    push_u32(&mut b5, 2);
    push_u64(&mut b5, 1u64 << 32);
    push_u64(&mut b5, 1u64 << 32);
    push_u32(&mut b5, 0); // F32
    push_u64(&mut b5, u64::MAX);
    b5.resize(128, 0);
    let p5 = dir.0.join("dim_overflow.gguf");
    fs::write(&p5, &b5).unwrap();
    assert!(GgufFile::open(&p5).is_err());

    // 6. Valid tensor with offset = u64::MAX -> rejected on access or open.
    let mut b6 = Vec::new();
    b6.extend_from_slice(b"GGUF");
    push_u32(&mut b6, 3);
    push_u64(&mut b6, 1);
    push_u64(&mut b6, 0);
    push_str(&mut b6, "t");
    push_u32(&mut b6, 1);
    push_u64(&mut b6, 4);
    push_u32(&mut b6, 0); // F32
    push_u64(&mut b6, u64::MAX);
    b6.resize(128, 0);
    let p6 = dir.0.join("offset_wrap.gguf");
    fs::write(&p6, &b6).unwrap();
    if let Ok(gf) = GgufFile::open(&p6) {
        assert!(gf.tensor_bytes("t").is_err());
    }

    // 7. Filename-triggered OOM in shard discovery.
    let p7 = dir.0.join("model-00001-of-999999999999.gguf");
    fs::write(&p7, b"GGUF").unwrap();
    assert!(GgufFile::open(&p7).is_err());
}

#[test]
fn writer_respects_alignment_and_rejects_heterogeneous_array() {
    let dir = TempDir::new("writer");
    let p = dir.0.join("aligned128.gguf");
    let mut w = GgufWriter::new();
    w.add_u32("general.alignment", 128);
    let data = [0u8; 16];
    w.add_tensor("w", vec![4], GgmlType::F32, &data);
    w.write_to(&p).unwrap();

    let gf = GgufFile::open(&p).unwrap();
    assert_eq!(gf.metadata.alignment, 128);
    assert_eq!(gf.tensor_bytes("w").unwrap(), &data);

    let p_bad = dir.0.join("hetero.gguf");
    let mut w_bad = GgufWriter::new();
    w_bad.add_kv(
        "bad",
        GgufValue::Array(vec![GgufValue::U32(1), GgufValue::String("x".into())]),
    );
    assert!(w_bad.write_to(&p_bad).is_err());
}

#[test]
fn randomized_byte_mutation_chaos_never_panics() {
    let dir = TempDir::new("fuzz");
    let valid_path = dir.0.join("seed.gguf");
    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32_array("nums", &[1, 2, 3, 4]);
    let data = vec![0u8; 64];
    w.add_tensor("blk.0.attn_q.weight", vec![4, 4], GgmlType::F32, &data);
    w.write_to(&valid_path).unwrap();
    let seed = fs::read(&valid_path).unwrap();

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut_path = dir.0.join("mutated.gguf");
    for iter in 0..400 {
        let mut buf = seed.clone();
        if iter % 5 == 0 {
            let cut = (next_u64() as usize) % (buf.len().max(1));
            buf.truncate(cut);
        } else {
            let flips = 1 + (next_u64() as usize) % 6;
            for _ in 0..flips {
                let idx = (next_u64() as usize) % buf.len();
                buf[idx] ^= (next_u64() as u8).max(1);
            }
        }
        fs::write(&mut_path, &buf).unwrap();
        if let Ok(gf) = GgufFile::open(&mut_path) {
            for name in gf.tensors.keys() {
                let _ = gf.tensor_bytes(name);
            }
        }
    }
}
