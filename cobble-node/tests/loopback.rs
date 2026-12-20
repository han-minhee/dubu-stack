//! End-to-end checks that a stage served over QUIC behaves exactly like a local
//! one.
//!
//! These tests are plain `#[test]`, not `#[tokio::test]`, on purpose: the
//! `Backend` trait is synchronous, so a coordinator drives it from an ordinary
//! thread while the runtime lives on other threads. Running them this way
//! exercises the same threading contract a real coordinator uses.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cobble_core::{
    Backend, BackendError, DType, ModelConfig, PipelinePlan, PipelineSession, Positions,
    StageAssignment, TensorData,
};
use cobble_net::Credential;
use cobble_node::worker::BackendFactory;
use cobble_node::{
    serve, Listener, NodeError, RemoteBackend, ServerIdentity, TokenRegistry, WorkerConfig,
};
use tokio::runtime::Runtime;

const CLUSTER: &str = "test-cluster";

/// A backend with no model behind it, so the RPC layer can be tested without a
/// 400 MB GGUF. Every operation is a cheap, deterministic transform whose
/// result a local reference can reproduce exactly.
#[derive(Default)]
struct StubBackend {
    hidden_size: usize,
    vocab_size: usize,
    /// Number of positions seen since the last reset — stands in for a KV cache,
    /// so a missing or duplicated `reset` shows up in the output.
    seen: usize,
}

impl Backend for StubBackend {
    fn name(&self) -> &str {
        "stub"
    }

    fn load(
        &mut self,
        _gguf_path: &Path,
        cfg: &ModelConfig,
        _assignment: &StageAssignment,
    ) -> Result<(), BackendError> {
        self.hidden_size = cfg.hidden_size;
        self.vocab_size = cfg.vocab_size;
        Ok(())
    }

    fn forward(
        &mut self,
        hidden: TensorData,
        positions: Positions,
    ) -> Result<TensorData, BackendError> {
        let values: Vec<f32> = hidden
            .to_f32_vec()?
            .iter()
            .map(|v| v + positions.start as f32 + self.seen as f32)
            .collect();
        self.seen += positions.len;
        TensorData::from_f32(hidden.shape().to_vec(), &values).map_err(BackendError::from)
    }

    fn reset(&mut self) -> Result<(), BackendError> {
        self.seen = 0;
        Ok(())
    }

    fn embed(&mut self, tokens: &[u32]) -> Result<TensorData, BackendError> {
        let mut values = Vec::with_capacity(tokens.len() * self.hidden_size);
        for &t in tokens {
            values.extend((0..self.hidden_size).map(|i| t as f32 + i as f32 / 1024.0));
        }
        TensorData::from_f32(vec![1, tokens.len(), self.hidden_size], &values)
            .map_err(BackendError::from)
    }

    fn lm_head(&mut self, hidden_last: TensorData) -> Result<TensorData, BackendError> {
        let sum: f32 = hidden_last.to_f32_vec()?.iter().sum();
        let values: Vec<f32> = (0..self.vocab_size).map(|i| sum + i as f32).collect();
        TensorData::from_f32(vec![1, self.vocab_size], &values).map_err(BackendError::from)
    }
}

fn stub_factory() -> BackendFactory {
    Arc::new(|kind: &str| match kind {
        "stub" => Ok(Box::new(StubBackend::default()) as Box<dyn Backend>),
        other => Err(NodeError::UnknownBackend(other.to_string())),
    })
}

fn stub_config() -> ModelConfig {
    ModelConfig {
        arch: "qwen2".into(),
        n_layers: 24,
        n_heads: 14,
        n_kv_heads: 2,
        hidden_size: 8,
        ffn_hidden: 32,
        head_dim: 64,
        rope_theta: 1_000_000.0,
        rms_eps: 1e-6,
        vocab_size: 16,
        rope_neox: true,
        qkv_bias: true,
        tied_embeddings: true,
    }
}

/// Start a worker on an ephemeral port. Returns everything a client needs,
/// including a freshly minted single-use join token.
fn start_worker(rt: &Runtime, factory: Option<BackendFactory>) -> (SocketAddr, [u8; 32], String) {
    let identity = ServerIdentity::generate().expect("generate identity");
    let fingerprint = identity.fingerprint();
    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    // Endpoint construction needs to see a tokio runtime.
    let listener = rt
        .block_on(async { Listener::bind(addr, &identity) })
        .expect("bind listener");
    let bound = listener.local_addr().expect("local addr");

    let mut registry = TokenRegistry::ephemeral();
    let token = registry.issue_join_token().expect("issue join token");
    let mut config = WorkerConfig::new(CLUSTER).with_auth(registry);
    if let Some(factory) = factory {
        config = config.with_backend_factory(factory);
    }
    rt.spawn(serve(Arc::new(listener), config));
    (bound, fingerprint, token)
}

fn assignment(start: usize, end: usize) -> StageAssignment {
    StageAssignment {
        span: cobble_core::LayerSpan { start, end },
        owns_embedding: true,
        owns_head: true,
    }
}

#[test]
fn remote_stage_matches_a_local_one() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, Some(stub_factory()));

    let cfg = stub_config();
    let assign = assignment(0, 24);
    let mut remote = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "stub",
        Credential::JoinToken(token),
    )
    .expect("connect to worker");
    let mut local = StubBackend::default();

    let fake_path = PathBuf::from("/nonexistent/model.gguf");
    remote.load(&fake_path, &cfg, &assign).expect("remote load");
    local.load(&fake_path, &cfg, &assign).expect("local load");

    let tokens = [3u32, 7, 1, 0];

    // embed -> forward(prefill) -> lm_head, then several decode steps, comparing
    // every intermediate tensor rather than just the final one.
    let r = remote.embed(&tokens).unwrap();
    let l = local.embed(&tokens).unwrap();
    assert_eq!(r, l, "embed diverged");

    let positions = Positions {
        start: 0,
        len: tokens.len(),
    };
    let r = remote.forward(r, positions).unwrap();
    let l = local.forward(l, positions).unwrap();
    assert_eq!(r, l, "prefill forward diverged");

    let r_last = r.last_positions(1).unwrap();
    let l_last = l.last_positions(1).unwrap();
    assert_eq!(
        remote.lm_head(r_last).unwrap(),
        local.lm_head(l_last).unwrap(),
        "lm_head diverged"
    );

    for step in 0..8 {
        let positions = Positions {
            start: tokens.len() + step,
            len: 1,
        };
        let hidden = TensorData::from_f32(vec![1, 1, cfg.hidden_size], &[step as f32; 8]).unwrap();
        assert_eq!(
            remote.forward(hidden.clone(), positions).unwrap(),
            local.forward(hidden, positions).unwrap(),
            "decode step {step} diverged"
        );
    }

    // Reset must clear the remote stage's accumulated state too.
    remote.reset().unwrap();
    local.reset().unwrap();
    let positions = Positions { start: 0, len: 1 };
    let hidden = TensorData::zeros(vec![1, 1, cfg.hidden_size], DType::F32);
    assert_eq!(
        remote.forward(hidden.clone(), positions).unwrap(),
        local.forward(hidden, positions).unwrap(),
        "state survived reset"
    );
}

#[test]
fn remote_errors_reach_the_coordinator() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, Some(stub_factory()));

    let mut remote = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "stub",
        Credential::JoinToken(token),
    )
    .expect("connect to worker");

    // Forward before load: the worker must answer with an error, not drop the
    // connection, and the coordinator must still be able to use the stage after.
    let hidden = TensorData::zeros(vec![1, 1, 8], DType::F32);
    let err = remote
        .forward(hidden, Positions { start: 0, len: 1 })
        .expect_err("forward before load must fail");
    assert!(
        err.to_string().contains("no stage has been loaded"),
        "unexpected error: {err}"
    );

    // The stream is still healthy.
    let cfg = stub_config();
    remote
        .load(
            Path::new("/nonexistent/model.gguf"),
            &cfg,
            &assignment(0, 24),
        )
        .expect("load after a failed call");
    remote.embed(&[1, 2]).expect("stage usable after error");
}

#[test]
fn unknown_backend_is_reported() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, Some(stub_factory()));

    let mut remote = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "nonsense",
        Credential::JoinToken(token),
    )
    .expect("connect to worker");
    let err = remote
        .load(
            Path::new("/nonexistent/model.gguf"),
            &stub_config(),
            &assignment(0, 24),
        )
        .expect_err("unknown backend must fail the load");
    assert!(
        err.to_string().contains("unknown backend"),
        "unexpected error: {err}"
    );
}

#[test]
fn cluster_mismatch_is_refused() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, Some(stub_factory()));

    let err = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        "some-other-cluster",
        "stub",
        Credential::JoinToken(token),
    )
    .expect_err("a node in another cluster must not be usable");
    assert!(
        err.to_string().contains("cluster mismatch"),
        "unexpected error: {err}"
    );
}

#[test]
fn a_wrong_token_cannot_join() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, _token) = start_worker(&rt, Some(stub_factory()));

    let err = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "stub",
        Credential::JoinToken("guessed-it".into()),
    )
    .expect_err("an unissued token must not join");
    assert!(
        err.to_string().contains("join token is not valid"),
        "unexpected error: {err}"
    );
}

#[test]
fn a_join_token_is_spent_by_the_first_use() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, Some(stub_factory()));

    let first = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "stub",
        Credential::JoinToken(token.clone()),
    )
    .expect("first join");
    let key = first
        .issued_key()
        .expect("redeeming a token must yield a node key")
        .to_string();

    // Someone who photographed the QR code arrives second and gets nothing.
    let err = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "stub",
        Credential::JoinToken(token),
    )
    .expect_err("a spent token must not join again");
    assert!(
        err.to_string().contains("join token is not valid"),
        "unexpected error: {err}"
    );

    // The paired peer reconnects with its key, and is not issued another.
    let second = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "stub",
        Credential::NodeKey(key),
    )
    .expect("rejoin with the issued key");
    assert_eq!(second.issued_key(), None);
}

#[test]
fn connecting_from_a_runtime_thread_is_an_error_not_a_panic() {
    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, Some(stub_factory()));

    // A caller that tries to drive the synchronous Backend trait from inside the
    // runtime would deadlock or panic deep in tokio; it must fail clearly here.
    let handle = rt.handle().clone();
    let err = rt.block_on(async move {
        tokio::task::spawn(async move {
            RemoteBackend::connect(
                &handle,
                addr,
                fingerprint,
                CLUSTER,
                "stub",
                Credential::JoinToken(token),
            )
            .err()
        })
        .await
        .unwrap()
    });
    assert!(
        matches!(err, Some(NodeError::CalledFromRuntime)),
        "expected CalledFromRuntime, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// The M0 gate: real model, real network, bit-identical tokens.
// ---------------------------------------------------------------------------

fn model_path() -> Option<PathBuf> {
    std::env::var("COBBLE_TEST_GGUF").ok().map(PathBuf::from)
}

fn generate(session: &mut PipelineSession, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(n);
    let mut tok = session.prefill(prompt).unwrap();
    for _ in 0..n {
        tokens.push(tok);
        tok = session.decode_step(tok).unwrap();
    }
    tokens
}

/// A pipeline whose second stage runs in a worker over QUIC must produce
/// exactly the same tokens as one whose second stage is in-process. Any
/// divergence here is a codec or stream-ordering bug, not arithmetic — the same
/// candle kernels run either way.
#[test]
#[ignore]
fn network_split_matches_in_process_split() {
    let path = model_path().expect("set COBBLE_TEST_GGUF");
    let meta = cobble_core::gguf::read_metadata(&path).unwrap();
    let cfg = cobble_core::gguf::extract_config(&meta).unwrap();
    let prompt: Vec<u32> = vec![
        151644, 872, 198, 9906, 1879, 11, 3555, 374, 264, 4128, 1614, 30, 151645, 198, 151644,
        77091,
    ];
    let split = cfg.n_layers / 2;

    let mut in_process = PipelineSession::new(
        vec![
            Box::new(cobble_backend_cpu::CpuBackend::new()) as Box<dyn Backend>,
            Box::new(cobble_backend_cpu::CpuBackend::new()) as Box<dyn Backend>,
        ],
        PipelinePlan::split_two(cfg.n_layers, split).unwrap(),
    )
    .unwrap();
    in_process.load(&path, &cfg).unwrap();
    let expected = generate(&mut in_process, &prompt, 32);
    drop(in_process);

    let rt = Runtime::new().unwrap();
    let (addr, fingerprint, token) = start_worker(&rt, None);
    let remote = RemoteBackend::connect(
        rt.handle(),
        addr,
        fingerprint,
        CLUSTER,
        "cpu",
        Credential::JoinToken(token),
    )
    .expect("connect to worker");

    let mut networked = PipelineSession::new(
        vec![
            Box::new(cobble_backend_cpu::CpuBackend::new()) as Box<dyn Backend>,
            Box::new(remote) as Box<dyn Backend>,
        ],
        PipelinePlan::split_two(cfg.n_layers, split).unwrap(),
    )
    .unwrap();
    networked.load(&path, &cfg).unwrap();
    let got = generate(&mut networked, &prompt, 32);

    assert_eq!(got, expected, "networked stage diverged from in-process");
}
