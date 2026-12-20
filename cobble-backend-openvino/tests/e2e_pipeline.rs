//! End-to-end milestone criterion.
//!
//! The OpenVINO stage runs dequantized-f32 GEMMs while candle's quantized
//! kernels round differently, so token-for-token equality with an ALL-QUANTIZED
//! baseline is not guaranteed by construction (and indeed breaks occasionally
//! mid-sequence). The correctness bar is therefore:
//!
//!   split(candle-quant, OpenVINO)  ==  split(candle-quant, candle-dequant-f32)
//!
//! i.e. swapping the engine of the upper span while keeping its MATH identical
//! must not change a single greedy token. Agreement with the all-quantized
//! baseline is reported for information.
//!
//! Requires OpenVINO on LD_LIBRARY_PATH and a real model:
//!   source env.sh
//!   COBBLE_TEST_GGUF=... cargo test -p cobble-backend-openvino --release -- --ignored

use std::path::PathBuf;

use cobble_backend_cpu::CpuBackend;
use cobble_backend_openvino::OpenVinoBackend;
use cobble_core::{gguf, Backend, PipelinePlan, PipelineSession};

fn model_path() -> PathBuf {
    PathBuf::from(std::env::var("COBBLE_TEST_GGUF").expect("set COBBLE_TEST_GGUF"))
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
fn split_openvino_matches_candle_f32_greedy() {
    let path = model_path();
    let meta = gguf::read_metadata(&path).unwrap();
    let cfg = gguf::extract_config(&meta).unwrap();
    let split = cfg.n_layers / 2;

    // Three fixed prompts (qwen2 chat-template token ids for short questions,
    // plus one raw-text style sequence).
    let prompts: Vec<Vec<u32>> = vec![
        vec![
            151644, 872, 198, 9906, 1879, 11, 3555, 374, 264, 4128, 1614, 30, 151645, 198, 151644,
            77091, 198,
        ],
        vec![
            151644, 872, 198, 7985, 264, 6802, 39342, 911, 35517, 13, 151645, 198, 151644, 77091,
            198,
        ],
        vec![785, 6722, 315, 9625, 374],
    ];

    let mut quantized_baseline = PipelineSession::new(
        vec![Box::new(CpuBackend::new()) as Box<dyn Backend>],
        PipelinePlan::single(cfg.n_layers),
    )
    .unwrap();
    quantized_baseline.load(&path, &cfg).unwrap();

    // Arbitration baseline: same split, upper span in candle dequant-f32 —
    // mathematically identical to what the OpenVINO stage computes.
    let mut f32_baseline = PipelineSession::new(
        vec![
            Box::new(CpuBackend::new()) as Box<dyn Backend>,
            Box::new(CpuBackend::new_dequant_f32()) as Box<dyn Backend>,
        ],
        PipelinePlan::split_two(cfg.n_layers, split).unwrap(),
    )
    .unwrap();
    f32_baseline.load(&path, &cfg).unwrap();

    let mut split_session = PipelineSession::new(
        vec![
            Box::new(CpuBackend::new()) as Box<dyn Backend>,
            Box::new(OpenVinoBackend::new()) as Box<dyn Backend>,
        ],
        PipelinePlan::split_two(cfg.n_layers, split).unwrap(),
    )
    .unwrap();
    split_session.load(&path, &cfg).unwrap();

    for (i, prompt) in prompts.iter().enumerate() {
        quantized_baseline.reset().unwrap();
        f32_baseline.reset().unwrap();
        split_session.reset().unwrap();
        let quant = generate(&mut quantized_baseline, prompt, 32);
        let expected = generate(&mut f32_baseline, prompt, 32);
        let got = generate(&mut split_session, prompt, 32);
        assert_eq!(
            got, expected,
            "prompt {i}: OpenVINO stage diverged from candle dequant-f32 (same math) — real bug"
        );
        let quant_agree = got.iter().zip(&quant).take_while(|(a, b)| a == b).count();
        eprintln!(
            "prompt {i}: 32/32 tokens match the f32 arbitration baseline; \
             {quant_agree}/32 match the all-quantized baseline"
        );
    }
}
