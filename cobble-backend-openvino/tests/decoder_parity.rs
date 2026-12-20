//! Numeric parity of the emitted ONNX decoder graph against an independent
//! candle-ops reference, on random weights. Tolerance: max_abs < 1e-4 (both
//! sides compute in f32; OpenVINO is forced to f32 precision).
//!
//! Requires the OpenVINO runtime on LD_LIBRARY_PATH (source env.sh).

use candle_core::{Device, Tensor};
use cobble_backend_openvino::infer::{get_f32, set_f32};
use cobble_backend_openvino::onnx::builder::encode;
use cobble_backend_openvino::onnx::decoder::{
    build_span_model, causal_mask, rope_tables, test_graphs, DecoderConfig, LayerInit,
};
use cobble_backend_openvino::session::{compile_f32, effective_precision, make_core};

/// Deterministic pseudo-random f32s in [-0.1, 0.1] (no rand dependency).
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn run_model(
    model: candle_onnx::onnx::ModelProto,
    inputs: &[(&str, Vec<i64>, &[f32])],
    outputs: &[&str],
) -> Vec<(Vec<usize>, Vec<f32>)> {
    let bytes = encode(&model);
    let mut core = make_core().expect("OpenVINO runtime not found");
    let model = core
        .read_model_from_buffer(&bytes, None)
        .expect("read model");
    let mut compiled = compile_f32(&mut core, &model).expect("compile");
    assert_eq!(effective_precision(&compiled).unwrap(), "f32");
    let mut request = compiled.create_infer_request().unwrap();
    for (name, shape, data) in inputs {
        set_f32(&mut request, name, shape, data).unwrap();
    }
    request.infer().unwrap();
    outputs
        .iter()
        .map(|n| get_f32(&request, n).unwrap())
        .collect()
}

// Small dims for block tests: keep failures readable.
const H: usize = 16; // hidden
const NH: usize = 4; // query heads
const NKV: usize = 2; // kv heads
const D: usize = 4; // head_dim
const F: usize = 32; // ffn

fn test_cfg() -> DecoderConfig {
    DecoderConfig {
        hidden: H,
        n_heads: NH,
        n_kv_heads: NKV,
        head_dim: D,
        ffn: F,
        rms_eps: 1e-6,
    }
}

fn random_layer(seed: u64, cfg: &DecoderConfig) -> LayerInit {
    let (h, qd, kvd, f) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.ffn);
    LayerInit {
        attn_norm: prand(seed + 1, h).iter().map(|v| v + 1.0).collect(),
        wq: prand(seed + 2, h * qd),
        bq: Some(prand(seed + 3, qd)),
        wk: prand(seed + 4, h * kvd),
        bk: Some(prand(seed + 5, kvd)),
        wv: prand(seed + 6, h * kvd),
        bv: Some(prand(seed + 7, kvd)),
        wo: prand(seed + 8, qd * h),
        ffn_norm: prand(seed + 9, h).iter().map(|v| v + 1.0).collect(),
        w_gate: prand(seed + 10, h * f),
        w_up: prand(seed + 11, h * f),
        w_down: prand(seed + 12, f * h),
    }
}

#[test]
fn rmsnorm_parity() {
    let s = 3;
    let w: Vec<f32> = prand(7, H).iter().map(|v| v + 1.0).collect();
    let x = prand(8, s * H);
    let model = test_graphs::rmsnorm_model(H, 1e-6, &w);
    let got = run_model(model, &[("x", vec![1, s as i64, H as i64], &x)], &["out"]);

    let dev = Device::Cpu;
    let xt = Tensor::from_vec(x, (1, s, H), &dev).unwrap();
    let wt = Tensor::from_vec(w, H, &dev).unwrap();
    let expected = candle_nn::ops::rms_norm(&xt, &wt, 1e-6).unwrap();
    let expected = expected.flatten_all().unwrap().to_vec1::<f32>().unwrap();

    let diff = max_abs_diff(&got[0].1, &expected);
    assert!(diff < 1e-4, "rmsnorm max_abs diff {diff}");
}

#[test]
fn rope_parity() {
    let s = 5;
    let index_pos = 3; // exercise a non-zero position offset
    let x = prand(21, NH * s * D);
    let (cos, sin) = rope_tables(D, 10_000.0, index_pos, s);

    let model = test_graphs::rope_model(NH, D);
    let got = run_model(
        model,
        &[
            ("x", vec![1, NH as i64, s as i64, D as i64], &x),
            ("rope_cos", vec![s as i64, (D / 2) as i64], &cos),
            ("rope_sin", vec![s as i64, (D / 2) as i64], &sin),
        ],
        &["out"],
    );

    let dev = Device::Cpu;
    let xt = Tensor::from_vec(x, (1, NH, s, D), &dev).unwrap();
    let cos_t = Tensor::from_vec(cos, (s, D / 2), &dev).unwrap();
    let sin_t = Tensor::from_vec(sin, (s, D / 2), &dev).unwrap();
    let expected = candle_nn::rotary_emb::rope(&xt, &cos_t, &sin_t).unwrap();
    let expected = expected.flatten_all().unwrap().to_vec1::<f32>().unwrap();

    let diff = max_abs_diff(&got[0].1, &expected);
    assert!(diff < 1e-5, "rope max_abs diff {diff}");
}

/// candle reference for a full decoder layer, mirroring the vendored CPU
/// backend's math. Weights are input-major `[in, out]`, matching `LayerInit`.
struct Reference {
    cfg: DecoderConfig,
    dev: Device,
}

impl Reference {
    fn mat(&self, data: &[f32], rows: usize, cols: usize) -> Tensor {
        Tensor::from_vec(data.to_vec(), (rows, cols), &self.dev).unwrap()
    }

    fn heads(&self, x: &Tensor, s: usize, n: usize) -> Tensor {
        x.reshape((1, s, n, self.cfg.head_dim))
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        w: &LayerInit,
        x: &Tensor, // [1, s, H]
        past_kv: Option<(&Tensor, &Tensor)>,
        index_pos: usize,
    ) -> (Tensor, Tensor, Tensor) {
        let cfg = &self.cfg;
        let (_, s, _) = x.dims3().unwrap();
        let t = index_pos + s;
        let group = cfg.n_heads / cfg.n_kv_heads;

        let (cos, sin) = rope_tables(cfg.head_dim, 10_000.0, index_pos, s);
        let cos = Tensor::from_vec(cos, (s, cfg.head_dim / 2), &self.dev).unwrap();
        let sin = Tensor::from_vec(sin, (s, cfg.head_dim / 2), &self.dev).unwrap();

        let normed = candle_nn::ops::rms_norm(
            x,
            &Tensor::from_vec(w.attn_norm.clone(), cfg.hidden, &self.dev).unwrap(),
            cfg.rms_eps,
        )
        .unwrap();

        let project = |wm: &[f32], b: &Option<Vec<f32>>, out: usize| {
            let y = normed
                .broadcast_matmul(&self.mat(wm, cfg.hidden, out))
                .unwrap();
            match b {
                Some(b) => y
                    .broadcast_add(&Tensor::from_vec(b.clone(), out, &self.dev).unwrap())
                    .unwrap(),
                None => y,
            }
        };
        let q = project(&w.wq, &w.bq, cfg.q_dim());
        let k = project(&w.wk, &w.bk, cfg.kv_dim());
        let v = project(&w.wv, &w.bv, cfg.kv_dim());

        let q = self.heads(&q, s, cfg.n_heads);
        let k = self.heads(&k, s, cfg.n_kv_heads);
        let v = self.heads(&v, s, cfg.n_kv_heads);
        let q = candle_nn::rotary_emb::rope(&q, &cos, &sin).unwrap();
        let k = candle_nn::rotary_emb::rope(&k, &cos, &sin).unwrap();

        let (k, v) = match past_kv {
            None => (k, v),
            Some((pk, pv)) => (
                Tensor::cat(&[pk, &k], 2).unwrap(),
                Tensor::cat(&[pv, &v], 2).unwrap(),
            ),
        };
        let (present_k, present_v) = (k.clone(), v.clone());

        // repeat_kv, candle layout: each kv head repeated `group` times.
        let expand = |x: &Tensor| {
            Tensor::cat(&vec![x; group], 2)
                .unwrap()
                .reshape((1, cfg.n_heads, t, cfg.head_dim))
                .unwrap()
        };
        let k = expand(&k);
        let v = expand(&v);

        let att = (q.matmul(&k.t().unwrap()).unwrap() / (cfg.head_dim as f64).sqrt()).unwrap();
        let mask = Tensor::from_vec(causal_mask(s, index_pos), (1, 1, s, t), &self.dev).unwrap();
        let att = att.broadcast_add(&mask).unwrap();
        let att = candle_nn::ops::softmax_last_dim(&att).unwrap();
        let y = att.matmul(&v.contiguous().unwrap()).unwrap();
        let y = y
            .transpose(1, 2)
            .unwrap()
            .reshape((1, s, cfg.q_dim()))
            .unwrap();
        let attn_out = y
            .broadcast_matmul(&self.mat(&w.wo, cfg.q_dim(), cfg.hidden))
            .unwrap();
        let x = (x + attn_out).unwrap();

        let normed2 = candle_nn::ops::rms_norm(
            &x,
            &Tensor::from_vec(w.ffn_norm.clone(), cfg.hidden, &self.dev).unwrap(),
            cfg.rms_eps,
        )
        .unwrap();
        let gate = normed2
            .broadcast_matmul(&self.mat(&w.w_gate, cfg.hidden, cfg.ffn))
            .unwrap();
        let up = normed2
            .broadcast_matmul(&self.mat(&w.w_up, cfg.hidden, cfg.ffn))
            .unwrap();
        let glu = (candle_nn::ops::silu(&gate).unwrap() * up).unwrap();
        let down = glu
            .broadcast_matmul(&self.mat(&w.w_down, cfg.ffn, cfg.hidden))
            .unwrap();
        let out = (x + down).unwrap();
        (out, present_k, present_v)
    }
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

#[test]
fn single_layer_prefill_parity() {
    let cfg = test_cfg();
    let w = random_layer(100, &cfg);
    let s = 5;
    let x = prand(200, s * cfg.hidden);
    let (cos, sin) = rope_tables(cfg.head_dim, 10_000.0, 0, s);
    let mask = causal_mask(s, 0);

    let model = build_span_model(&cfg, std::slice::from_ref(&w));
    let empty: Vec<f32> = vec![];
    let got = run_model(
        model,
        &[
            ("hidden", vec![1, s as i64, cfg.hidden as i64], &x),
            ("attn_mask", vec![1, 1, s as i64, s as i64], &mask),
            ("rope_cos", vec![s as i64, (cfg.head_dim / 2) as i64], &cos),
            ("rope_sin", vec![s as i64, (cfg.head_dim / 2) as i64], &sin),
            (
                "past_k_0",
                vec![1, cfg.n_kv_heads as i64, 0, cfg.head_dim as i64],
                &empty,
            ),
            (
                "past_v_0",
                vec![1, cfg.n_kv_heads as i64, 0, cfg.head_dim as i64],
                &empty,
            ),
        ],
        &["hidden_out", "present_k_0", "present_v_0"],
    );

    let reference = Reference {
        cfg,
        dev: Device::Cpu,
    };
    let xt = Tensor::from_vec(x, (1, s, cfg.hidden), &Device::Cpu).unwrap();
    let (expected, pk, pv) = reference.layer(&w, &xt, None, 0);

    let d_h = max_abs_diff(&got[0].1, &flat(&expected));
    let d_k = max_abs_diff(&got[1].1, &flat(&pk));
    let d_v = max_abs_diff(&got[2].1, &flat(&pv));
    assert!(d_h < 1e-4, "hidden_out max_abs diff {d_h}");
    assert!(d_k < 1e-4, "present_k max_abs diff {d_k}");
    assert!(d_v < 1e-4, "present_v max_abs diff {d_v}");
}

#[test]
fn two_layer_decode_with_kv_parity() {
    let cfg = test_cfg();
    let layers = vec![random_layer(300, &cfg), random_layer(400, &cfg)];
    let model = build_span_model(&cfg, &layers);
    let bytes = encode(&model);

    let mut core = make_core().expect("OpenVINO runtime not found");
    let model = core.read_model_from_buffer(&bytes, None).unwrap();
    let mut compiled = compile_f32(&mut core, &model).unwrap();
    let mut request = compiled.create_infer_request().unwrap();

    let reference = Reference {
        cfg,
        dev: Device::Cpu,
    };
    let dev = Device::Cpu;

    // Host-side KV state for the OpenVINO run: (shape, data) per layer.
    let mut ov_kv: Vec<(Vec<i64>, Vec<f32>, Vec<i64>, Vec<f32>)> = (0..layers.len())
        .map(|_| {
            let shape = vec![1, cfg.n_kv_heads as i64, 0, cfg.head_dim as i64];
            (shape.clone(), vec![], shape, vec![])
        })
        .collect();
    let mut ref_kv: Vec<Option<(Tensor, Tensor)>> = vec![None; layers.len()];

    // Prefill 4 positions, then 3 single-token decode steps.
    let steps: &[(usize, usize)] = &[(0, 4), (4, 1), (5, 1), (6, 1)];
    for &(index_pos, s) in steps {
        let x = prand(1000 + index_pos as u64, s * cfg.hidden);
        let t = index_pos + s;
        let (cos, sin) = rope_tables(cfg.head_dim, 10_000.0, index_pos, s);
        let mask = causal_mask(s, index_pos);

        set_f32(
            &mut request,
            "hidden",
            &[1, s as i64, cfg.hidden as i64],
            &x,
        )
        .unwrap();
        set_f32(
            &mut request,
            "attn_mask",
            &[1, 1, s as i64, t as i64],
            &mask,
        )
        .unwrap();
        set_f32(
            &mut request,
            "rope_cos",
            &[s as i64, (cfg.head_dim / 2) as i64],
            &cos,
        )
        .unwrap();
        set_f32(
            &mut request,
            "rope_sin",
            &[s as i64, (cfg.head_dim / 2) as i64],
            &sin,
        )
        .unwrap();
        for (j, (ks, kd, vs, vd)) in ov_kv.iter().enumerate() {
            set_f32(&mut request, &format!("past_k_{j}"), ks, kd).unwrap();
            set_f32(&mut request, &format!("past_v_{j}"), vs, vd).unwrap();
        }
        request.infer().unwrap();
        let (_, ov_hidden) = get_f32(&request, "hidden_out").unwrap();
        for (j, kv) in ov_kv.iter_mut().enumerate() {
            let (ks, kd) = get_f32(&request, &format!("present_k_{j}")).unwrap();
            let (vs, vd) = get_f32(&request, &format!("present_v_{j}")).unwrap();
            *kv = (
                ks.iter().map(|&d| d as i64).collect(),
                kd,
                vs.iter().map(|&d| d as i64).collect(),
                vd,
            );
        }

        // Reference chain.
        let mut cur = Tensor::from_vec(x, (1, s, cfg.hidden), &dev).unwrap();
        for (j, w) in layers.iter().enumerate() {
            let past = ref_kv[j].as_ref().map(|(k, v)| (k, v));
            let (out, pk, pv) = reference.layer(w, &cur, past, index_pos);
            ref_kv[j] = Some((pk, pv));
            cur = out;
        }

        let diff = max_abs_diff(&ov_hidden, &flat(&cur));
        assert!(
            diff < 1e-4,
            "hidden_out diverged at index_pos {index_pos} (seq {s}): max_abs {diff}"
        );
    }
}
