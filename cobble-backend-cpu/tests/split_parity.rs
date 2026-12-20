//! Split-pipeline parity: two candle stages must produce bit-identical greedy
//! tokens to a single candle stage, proving the Backend trait + scheduler add
//! no numeric noise.
//!
//! Requires a real GGUF model:
//!   COBBLE_TEST_GGUF=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
//!     cargo test -p cobble-backend-cpu --release -- --ignored

use std::path::PathBuf;

use cobble_backend_cpu::CpuBackend;
use cobble_core::{gguf, Backend, PipelinePlan, PipelineSession};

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

#[test]
#[ignore]
fn split_pipeline_matches_single_stage() {
    let path = model_path().expect("set COBBLE_TEST_GGUF");
    let meta = gguf::read_metadata(&path).unwrap();
    let cfg = gguf::extract_config(&meta).unwrap();

    // "Give me a short introduction to large language models." in qwen2 chat
    // template would need the tokenizer; arbitrary in-vocab ids work just as
    // well for parity purposes.
    let prompt: Vec<u32> = vec![
        151644, 872, 198, 9906, 1879, 11, 3555, 374, 264, 4128, 1614, 30, 151645, 198, 151644,
        77091,
    ];

    let mut single = PipelineSession::new(
        vec![Box::new(CpuBackend::new()) as Box<dyn Backend>],
        PipelinePlan::single(cfg.n_layers),
    )
    .unwrap();
    single.load(&path, &cfg).unwrap();
    let expected = generate(&mut single, &prompt, 32);
    drop(single);

    for split in [1, cfg.n_layers / 2, cfg.n_layers - 1] {
        let mut split_session = PipelineSession::new(
            vec![
                Box::new(CpuBackend::new()) as Box<dyn Backend>,
                Box::new(CpuBackend::new()) as Box<dyn Backend>,
            ],
            PipelinePlan::split_two(cfg.n_layers, split).unwrap(),
        )
        .unwrap();
        split_session.load(&path, &cfg).unwrap();
        let got = generate(&mut split_session, &prompt, 32);
        assert_eq!(got, expected, "split at layer {split} diverged");
    }
}

#[test]
#[ignore]
fn reset_allows_reuse() {
    let path = model_path().expect("set COBBLE_TEST_GGUF");
    let meta = gguf::read_metadata(&path).unwrap();
    let cfg = gguf::extract_config(&meta).unwrap();
    let prompt: Vec<u32> = vec![9906, 1879, 11, 3555, 374, 264, 4128, 1614, 30];

    let mut session = PipelineSession::new(
        vec![Box::new(CpuBackend::new()) as Box<dyn Backend>],
        PipelinePlan::single(cfg.n_layers),
    )
    .unwrap();
    session.load(&path, &cfg).unwrap();
    let first = generate(&mut session, &prompt, 16);
    session.reset().unwrap();
    let second = generate(&mut session, &prompt, 16);
    assert_eq!(first, second, "generation after reset diverged");
}
