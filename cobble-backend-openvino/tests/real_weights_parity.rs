//! Real-GGUF parity: the OpenVINO backend running the upper layer span must
//! match the candle CPU backend in dequantized-f32 mode (identical math,
//! different engines) through prefill + several decode steps.
//!
//! Requires OpenVINO on LD_LIBRARY_PATH and a real model:
//!   source env.sh
//!   COBBLE_TEST_GGUF=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
//!     cargo test -p cobble-backend-openvino --release -- --ignored

use std::path::PathBuf;

use cobble_backend_cpu::CpuBackend;
use cobble_backend_openvino::OpenVinoBackend;
use cobble_core::{gguf, Backend, LayerSpan, Positions, StageAssignment, TensorData};

fn model_path() -> PathBuf {
    PathBuf::from(std::env::var("COBBLE_TEST_GGUF").expect("set COBBLE_TEST_GGUF"))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn prand(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.2
        })
        .collect()
}

#[test]
#[ignore]
fn upper_span_matches_candle_f32() {
    let path = model_path();
    let meta = gguf::read_metadata(&path).unwrap();
    let cfg = gguf::extract_config(&meta).unwrap();

    let span = LayerSpan {
        start: cfg.n_layers / 2,
        end: cfg.n_layers,
    };
    let assignment = StageAssignment {
        span,
        owns_embedding: false,
        owns_head: false,
    };

    let mut ov = OpenVinoBackend::new();
    ov.load(&path, &cfg, &assignment).unwrap();
    let mut candle = CpuBackend::new_dequant_f32();
    candle.load(&path, &cfg, &assignment).unwrap();

    // Prefill 8 synthetic hidden states, then 4 decode steps. Inputs are
    // random but realistically scaled; both backends see identical bytes.
    let steps: &[(usize, usize)] = &[(0, 8), (8, 1), (9, 1), (10, 1), (11, 1)];
    for &(start, len) in steps {
        let x = prand(42 + start as u64, len * cfg.hidden_size);
        let hidden = TensorData::from_f32(vec![1, len, cfg.hidden_size], &x).unwrap();
        let positions = Positions { start, len };

        let ov_out = ov.forward(hidden.clone(), positions).unwrap();
        let candle_out = candle.forward(hidden, positions).unwrap();

        assert_eq!(ov_out.shape(), candle_out.shape());
        let diff = max_abs_diff(
            &ov_out.to_f32_vec().unwrap(),
            &candle_out.to_f32_vec().unwrap(),
        );
        // Deep stacks accumulate rounding differences between engines;
        // 12 layers of f32 math justifies a slightly looser bar than the
        // single-layer tests.
        assert!(
            diff < 5e-3,
            "OpenVINO vs candle-f32 diverged at position {start} (len {len}): max_abs {diff}"
        );
        eprintln!("pos {start:2} len {len}: max_abs diff {diff:.2e}");
    }
}
