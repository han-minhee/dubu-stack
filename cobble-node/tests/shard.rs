//! Shard carving: a stage loaded from a carved sub-GGUF must behave exactly
//! like the same stage loaded from the full model.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cobble_core::{gguf, Backend, LayerSpan, ModelConfig, Positions, StageAssignment, TensorData};
use cobble_net::Credential;
use cobble_node::{
    shard, Listener, RemoteBackend, ServerIdentity, ShardCache, ShardProgress, TokenRegistry,
    WorkerConfig,
};
use tokio::runtime::Runtime;

const ALIGN: usize = 32;

// ---------------------------------------------------------------------------
// synthetic fixture — exercises the byte plumbing without a 400 MB download
// ---------------------------------------------------------------------------

/// Minimal GGUF writer that emits tensor *data* as well as the header, so a
/// carved shard can be compared byte-for-byte against its source.
struct Fixture {
    data: Vec<u8>,
    tensors: Vec<(String, Vec<u64>, u32, u64)>,
    kv: Vec<(String, u32, Vec<u8>)>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            tensors: Vec::new(),
            kv: Vec::new(),
        }
    }

    fn kv_str(&mut self, key: &str, v: &str) {
        let mut body = Vec::new();
        body.extend_from_slice(&(v.len() as u64).to_le_bytes());
        body.extend_from_slice(v.as_bytes());
        self.kv.push((key.to_string(), 8, body));
    }

    fn kv_u32(&mut self, key: &str, v: u32) {
        self.kv.push((key.to_string(), 4, v.to_le_bytes().to_vec()));
    }

    /// Append a tensor whose bytes are a recognizable pattern, padded to ALIGN.
    fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, seed: u8, len: usize) {
        let offset = self.data.len() as u64;
        self.data
            .extend((0..len).map(|i| seed.wrapping_add(i as u8)));
        while self.data.len() % ALIGN != 0 {
            self.data.push(0);
        }
        self.tensors
            .push((name.to_string(), dims.to_vec(), ggml_type, offset));
    }

    fn write(self, path: &Path) {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (key, tag, body) in &self.kv {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(body);
        }
        for (name, dims, ty, offset) in &self.tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        while out.len() % ALIGN != 0 {
            out.push(0);
        }
        out.extend_from_slice(&self.data);
        std::fs::File::create(path)
            .and_then(|mut f| f.write_all(&out))
            .unwrap();
    }
}

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!("cobble-shard-{}-{tag}.gguf", std::process::id())))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!("cobble-cache-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn synthetic_config() -> ModelConfig {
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
        tied_embeddings: true,
    }
}

fn write_synthetic(path: &Path) {
    let mut f = Fixture::new();
    f.kv_str("general.architecture", "qwen2");
    f.kv_u32("qwen2.block_count", 4);
    f.kv_u32("qwen2.attention.head_count", 2);
    f.kv_u32("qwen2.embedding_length", 8);
    f.kv_u32("qwen2.feed_forward_length", 16);
    f.kv_u32("qwen2.vocab_size", 3);
    f.tensor("token_embd.weight", &[8, 3], 0, 0x10, 96);
    f.tensor("output_norm.weight", &[8], 0, 0x20, 32);
    for layer in 0..4u32 {
        // Deliberately uneven lengths so an off-by-one in gap arithmetic shows.
        f.tensor(
            &format!("blk.{layer}.attn_q.weight"),
            &[8, 8],
            12,
            0x30 + layer as u8,
            70 + layer as usize,
        );
        f.tensor(
            &format!("blk.{layer}.ffn_up.weight"),
            &[8, 16],
            12,
            0x80 + layer as u8,
            130,
        );
    }
    f.write(path);
}

fn assignment(start: usize, end: usize, embed: bool, head: bool) -> StageAssignment {
    StageAssignment {
        span: LayerSpan { start, end },
        owns_embedding: embed,
        owns_head: head,
    }
}

/// Read a tensor's declared bytes out of a GGUF, using the next tensor's offset
/// (or EOF) to bound it — the same rule the carver uses, applied independently.
fn tensor_bytes(path: &Path, name: &str) -> Vec<u8> {
    let meta = gguf::read_metadata(path).unwrap();
    let file = std::fs::read(path).unwrap();
    let info = meta.tensor(name).unwrap();
    let mut offsets: Vec<u64> = meta.tensors.iter().map(|t| t.offset).collect();
    offsets.sort_unstable();
    let end = offsets
        .iter()
        .find(|&&o| o > info.offset)
        .copied()
        .unwrap_or(file.len() as u64 - meta.data_offset);
    let start = (meta.data_offset + info.offset) as usize;
    file[start..(meta.data_offset + end) as usize].to_vec()
}

#[test]
fn carved_shard_keeps_tensor_bytes_intact() {
    let src = TempFile::new("src");
    write_synthetic(&src.0);
    let cfg = synthetic_config();

    let dest = TempFile::new("mid");
    let assign = assignment(1, 3, false, false);
    shard::write_shard_file(&src.0, &assign, &cfg, &dest.0).unwrap();

    let meta = gguf::read_metadata(&dest.0).unwrap();
    let mut names: Vec<&str> = meta.tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        vec![
            "blk.1.attn_q.weight",
            "blk.1.ffn_up.weight",
            "blk.2.attn_q.weight",
            "blk.2.ffn_up.weight",
        ],
        "shard should hold exactly the span's tensors"
    );

    // Every carried tensor must be byte-identical to the source.
    for name in &names {
        assert_eq!(
            tensor_bytes(&dest.0, name),
            tensor_bytes(&src.0, name),
            "tensor {name} was altered by carving"
        );
    }

    // Metadata survives, so the worker can still introspect the model.
    assert_eq!(
        meta.kv.get("general.architecture").unwrap().as_str(),
        Some("qwen2")
    );
    assert!(meta.data_offset % meta.alignment == 0);
    assert!(
        std::fs::metadata(&dest.0).unwrap().len() < std::fs::metadata(&src.0).unwrap().len(),
        "a two-layer shard should be smaller than the four-layer model"
    );
}

#[test]
fn shard_carries_embedding_and_head_when_owned() {
    let src = TempFile::new("src2");
    write_synthetic(&src.0);
    let cfg = synthetic_config();

    let dest = TempFile::new("head");
    shard::write_shard_file(&src.0, &assignment(0, 1, true, true), &cfg, &dest.0).unwrap();
    let meta = gguf::read_metadata(&dest.0).unwrap();

    assert!(meta.tensor("token_embd.weight").is_some());
    assert!(meta.tensor("output_norm.weight").is_some());
    assert!(meta.tensor("blk.0.attn_q.weight").is_some());
    assert!(
        meta.tensor("blk.1.attn_q.weight").is_none(),
        "layers outside the span must not be shipped"
    );
    assert_eq!(
        tensor_bytes(&dest.0, "token_embd.weight"),
        tensor_bytes(&src.0, "token_embd.weight")
    );
}

#[test]
fn carving_is_deterministic() {
    let src = TempFile::new("src3");
    write_synthetic(&src.0);
    let cfg = synthetic_config();
    let assign = assignment(1, 3, false, false);

    let a = TempFile::new("det-a");
    let b = TempFile::new("det-b");
    shard::write_shard_file(&src.0, &assign, &cfg, &a.0).unwrap();
    shard::write_shard_file(&src.0, &assign, &cfg, &b.0).unwrap();

    // Metadata lives in a HashMap; without sorted emission these would differ
    // run to run and content-addressed caching would never hit.
    assert_eq!(
        std::fs::read(&a.0).unwrap(),
        std::fs::read(&b.0).unwrap(),
        "carving the same span twice must produce identical bytes"
    );
}

#[test]
fn missing_layers_are_reported() {
    let src = TempFile::new("src4");
    write_synthetic(&src.0);
    let dest = TempFile::new("oob");
    let err = shard::write_shard_file(
        &src.0,
        &assignment(3, 9, false, false),
        &synthetic_config(),
        &dest.0,
    )
    .expect_err("a span past the end of the model must fail");
    assert!(
        err.to_string().contains("missing tensor"),
        "unexpected error: {err}"
    );
}

// ---------------------------------------------------------------------------
// shipping a shard to a node
// ---------------------------------------------------------------------------

const CLUSTER: &str = "shard-test";

/// Start a worker whose shard cache is `cache`. Returns its address and pinned
/// certificate fingerprint.
fn start_worker(rt: &Runtime, cache: &Path) -> (std::net::SocketAddr, [u8; 32], String) {
    let identity = ServerIdentity::generate().unwrap();
    let fingerprint = identity.fingerprint();
    let listener = rt
        .block_on(async { Listener::bind("127.0.0.1:0".parse().unwrap(), &identity) })
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let mut registry = TokenRegistry::ephemeral();
    let token = registry.issue_join_token().unwrap();
    let config = WorkerConfig::new(CLUSTER)
        .with_cache(ShardCache::new(cache))
        .with_auth(registry);
    rt.spawn(cobble_node::serve(Arc::new(listener), config));
    (addr, fingerprint, token)
}

#[test]
fn shard_ships_to_a_node_and_is_reused() {
    let src = TempFile::new("ship-src");
    write_synthetic(&src.0);
    let cfg = synthetic_config();
    let assign = assignment(1, 3, false, false);

    let worker_cache = TempDir::new("worker");
    let coord_cache = TempDir::new("coord");
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, &worker_cache.0);

    let mut remote = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "cpu",
        Credential::JoinToken(token),
    )
    .unwrap();

    let mut events = Vec::new();
    remote
        .ship_weights(
            &src.0,
            "synthetic",
            &cfg,
            &assign,
            &ShardCache::new(&coord_cache.0),
            |p| events.push(p),
        )
        .expect("ship weights");

    assert!(
        events.iter().any(|e| matches!(e, ShardProgress::Carving)),
        "first shipment should carve a shard: {events:?}"
    );
    let done = events
        .iter()
        .find_map(|e| match e {
            ShardProgress::Done { total } => Some(*total),
            _ => None,
        })
        .expect("a Done event");

    // The worker must now hold a byte-identical copy.
    let id = cobble_node::shard::shard_id("synthetic", &assign);
    let landed = ShardCache::new(&worker_cache.0).path(&id);
    assert!(landed.is_file(), "shard did not land in the worker's cache");
    assert_eq!(
        std::fs::read(&landed).unwrap(),
        std::fs::read(ShardCache::new(&coord_cache.0).path(&id)).unwrap(),
        "shard was corrupted in transit"
    );
    assert_eq!(std::fs::metadata(&landed).unwrap().len(), done);

    // No `.part` file should survive a successful transfer.
    let leftovers: Vec<_> = std::fs::read_dir(&worker_cache.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "part"))
        .collect();
    assert!(leftovers.is_empty(), "partial file left behind");

    // A second node run must not re-send: the node already has it.
    let mut again = Vec::new();
    remote
        .ship_weights(
            &src.0,
            "synthetic",
            &cfg,
            &assign,
            &ShardCache::new(&coord_cache.0),
            |p| again.push(p),
        )
        .unwrap();
    assert_eq!(
        again,
        vec![ShardProgress::AlreadyPresent],
        "re-shipping should be a no-op once the node has the shard"
    );
}

#[test]
fn loading_an_unshipped_shard_is_refused() {
    let worker_cache = TempDir::new("empty");
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, &worker_cache.0);

    let mut remote = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "cpu",
        Credential::JoinToken(token),
    )
    .unwrap();
    // No ship_weights call, and the path does not exist on the worker either.
    let err = remote
        .load(
            Path::new("/nonexistent/model.gguf"),
            &synthetic_config(),
            &assignment(0, 1, false, false),
        )
        .expect_err("loading without weights must fail");
    assert!(
        err.to_string().contains("No such file")
            || err.to_string().contains("not in this node's cache"),
        "unexpected error: {err}"
    );
}

// ---------------------------------------------------------------------------
// real model — the gate that matters
// ---------------------------------------------------------------------------

fn model_path() -> Option<PathBuf> {
    std::env::var("COBBLE_TEST_GGUF").ok().map(PathBuf::from)
}

/// A stage loaded from a carved shard must produce bit-identical activations to
/// the same stage loaded from the full model. Quantized blocks are copied
/// verbatim, so any difference means the carver corrupted an offset or a length.
#[test]
#[ignore]
fn shard_loaded_stage_matches_full_model() {
    let path = model_path().expect("set COBBLE_TEST_GGUF");
    let meta = gguf::read_metadata(&path).unwrap();
    let cfg = gguf::extract_config(&meta).unwrap();
    let split = cfg.n_layers / 2;
    let assign = assignment(split, cfg.n_layers, false, false);

    let shard_file = TempFile::new("real-upper");
    let bytes = shard::write_shard_file(&path, &assign, &cfg, &shard_file.0).unwrap();
    let full = std::fs::metadata(&path).unwrap().len();
    eprintln!(
        "shard for layers {}..{}: {:.1} MB vs {:.1} MB full ({:.0}%)",
        split,
        cfg.n_layers,
        bytes as f64 / 1e6,
        full as f64 / 1e6,
        100.0 * bytes as f64 / full as f64
    );
    assert!(bytes < full, "shard must be smaller than the whole model");

    let mut from_full = cobble_backend_cpu::CpuBackend::new();
    from_full.load(&path, &cfg, &assign).unwrap();
    let mut from_shard = cobble_backend_cpu::CpuBackend::new();
    from_shard.load(&shard_file.0, &cfg, &assign).unwrap();

    // Prefill a short sequence, then decode a few steps, comparing every tensor.
    let seq = 6;
    let values: Vec<f32> = (0..seq * cfg.hidden_size)
        .map(|i| ((i % 17) as f32 - 8.0) / 32.0)
        .collect();
    let hidden = TensorData::from_f32(vec![1, seq, cfg.hidden_size], &values).unwrap();
    let positions = Positions { start: 0, len: seq };
    assert_eq!(
        from_shard.forward(hidden.clone(), positions).unwrap(),
        from_full.forward(hidden, positions).unwrap(),
        "prefill diverged between shard-loaded and full-loaded stage"
    );

    for step in 0..4 {
        let values: Vec<f32> = (0..cfg.hidden_size)
            .map(|i| ((i + step) % 13) as f32 / 64.0)
            .collect();
        let hidden = TensorData::from_f32(vec![1, 1, cfg.hidden_size], &values).unwrap();
        let positions = Positions {
            start: seq + step,
            len: 1,
        };
        assert_eq!(
            from_shard.forward(hidden.clone(), positions).unwrap(),
            from_full.forward(hidden, positions).unwrap(),
            "decode step {step} diverged"
        );
    }
}

/// The stage that owns the embedding and the head needs those tensors too.
#[test]
#[ignore]
fn shard_with_embedding_and_head_matches_full_model() {
    let path = model_path().expect("set COBBLE_TEST_GGUF");
    let meta = gguf::read_metadata(&path).unwrap();
    let cfg = gguf::extract_config(&meta).unwrap();
    let assign = assignment(0, cfg.n_layers / 2, true, true);

    let shard_file = TempFile::new("real-lower");
    shard::write_shard_file(&path, &assign, &cfg, &shard_file.0).unwrap();

    let mut from_full = cobble_backend_cpu::CpuBackend::new();
    from_full.load(&path, &cfg, &assign).unwrap();
    let mut from_shard = cobble_backend_cpu::CpuBackend::new();
    from_shard.load(&shard_file.0, &cfg, &assign).unwrap();

    let tokens = [151644u32, 872, 198, 9906, 1879];
    let e_shard = from_shard.embed(&tokens).unwrap();
    let e_full = from_full.embed(&tokens).unwrap();
    assert_eq!(e_shard, e_full, "embedding lookup diverged");

    let positions = Positions {
        start: 0,
        len: tokens.len(),
    };
    let h_shard = from_shard.forward(e_shard, positions).unwrap();
    let h_full = from_full.forward(e_full, positions).unwrap();
    assert_eq!(h_shard, h_full, "forward diverged");

    assert_eq!(
        from_shard
            .lm_head(h_shard.last_positions(1).unwrap())
            .unwrap(),
        from_full
            .lm_head(h_full.last_positions(1).unwrap())
            .unwrap(),
        "lm_head diverged"
    );
}
