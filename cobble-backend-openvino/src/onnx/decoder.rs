//! Emits the ONNX graph for a span of llama-family transformer decoder layers
//! (RMSNorm, neox RoPE, GQA attention with explicit past/present KV, SwiGLU).
//!
//! Design notes:
//! - All weights are embedded as f32 initializers (`raw_data`); the OpenVINO
//!   ONNX frontend cannot take a side weights buffer when reading from memory.
//! - RoPE cos/sin come in as graph INPUTS `[S, head_dim/2]`, computed in Rust
//!   from the absolute positions. This keeps position math out of ONNX and
//!   makes the graph position-agnostic.
//! - KV cache is stateless: `past_k_{i}/past_v_{i}` in, `present_k_{i}/
//!   present_v_{i}` out, `T = P + S`. Prefill passes `P = 0`.
//! - The attention mask is an additive f32 input `[1, 1, S, T]` (0 = attend,
//!   -inf = masked), also built in Rust.
//! - Symbolic dims S/P keep one compiled model valid for both prefill and
//!   decode.
//!
//! Numeric contract (verified by parity tests): matches the vendored candle
//! implementation in dequantized-f32 mode to ~1e-4.

use candle_onnx::onnx::ModelProto;

use super::builder::{attr_i, attr_ints, Dim, GraphBuilder};

/// Hyperparameters the graph emitter needs. Derivable from
/// `cobble_core::ModelConfig` via [`DecoderConfig::from_model`].
#[derive(Clone, Copy, Debug)]
pub struct DecoderConfig {
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rms_eps: f32,
}

impl DecoderConfig {
    pub fn from_model(cfg: &cobble_core::ModelConfig) -> Self {
        Self {
            hidden: cfg.hidden_size,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            ffn: cfg.ffn_hidden,
            rms_eps: cfg.rms_eps as f32,
        }
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// One layer's weights, dequantized to f32 and **already transposed to
/// input-major** (`[in, out]` row-major), ready to be MatMul right-operands.
#[derive(Clone, Debug)]
pub struct LayerInit {
    pub attn_norm: Vec<f32>,  // [hidden]
    pub wq: Vec<f32>,         // [hidden, q_dim]
    pub bq: Option<Vec<f32>>, // [q_dim]
    pub wk: Vec<f32>,         // [hidden, kv_dim]
    pub bk: Option<Vec<f32>>, // [kv_dim]
    pub wv: Vec<f32>,         // [hidden, kv_dim]
    pub bv: Option<Vec<f32>>, // [kv_dim]
    pub wo: Vec<f32>,         // [q_dim, hidden]
    pub ffn_norm: Vec<f32>,   // [hidden]
    pub w_gate: Vec<f32>,     // [hidden, ffn]
    pub w_up: Vec<f32>,       // [hidden, ffn]
    pub w_down: Vec<f32>,     // [ffn, hidden]
}

/// Standard input/output names of the emitted graph.
pub mod io {
    pub const HIDDEN: &str = "hidden";
    pub const ATTN_MASK: &str = "attn_mask";
    pub const ROPE_COS: &str = "rope_cos";
    pub const ROPE_SIN: &str = "rope_sin";
    pub const HIDDEN_OUT: &str = "hidden_out";

    pub fn past_k(i: usize) -> String {
        format!("past_k_{i}")
    }
    pub fn past_v(i: usize) -> String {
        format!("past_v_{i}")
    }
    pub fn present_k(i: usize) -> String {
        format!("present_k_{i}")
    }
    pub fn present_v(i: usize) -> String {
        format!("present_v_{i}")
    }
}

/// Shared (per-graph) constant initializers.
fn shared_inits(g: &mut GraphBuilder, cfg: &DecoderConfig) {
    g.init_f32("c_two", &[], &[2.0]);
    g.init_f32("c_eps", &[], &[cfg.rms_eps]);
    g.init_f32("c_inv_sqrt_d", &[], &[1.0 / (cfg.head_dim as f32).sqrt()]);
    // Reshape targets. -1 infers the (dynamic) sequence dimension.
    g.init_i64(
        "shape_split_q",
        &[4],
        &[1, -1, cfg.n_heads as i64, cfg.head_dim as i64],
    );
    g.init_i64(
        "shape_split_kv",
        &[4],
        &[1, -1, cfg.n_kv_heads as i64, cfg.head_dim as i64],
    );
    g.init_i64("shape_merge_ctx", &[3], &[1, -1, cfg.q_dim() as i64]);
    g.init_i64(
        "shape_kv_expanded",
        &[4],
        &[1, cfg.n_heads as i64, -1, cfg.head_dim as i64],
    );
    // Expand's shape operand broadcasts: 1s keep the input dim.
    let group = (cfg.n_heads / cfg.n_kv_heads) as i64;
    g.init_i64("shape_gqa_expand", &[5], &[1, 1, group, 1, 1]);
    g.init_i64("axes_gqa", &[1], &[2]);

    // cos/sin duplicated across both rotated halves: [S, d/2] -> [S, d].
    g.node(
        "Concat",
        &[io::ROPE_COS, io::ROPE_COS],
        &["cos2"],
        vec![attr_i("axis", -1)],
    );
    g.node(
        "Concat",
        &[io::ROPE_SIN, io::ROPE_SIN],
        &["sin2"],
        vec![attr_i("axis", -1)],
    );
}

/// x -> out: RMSNorm with weight initializer `w`. `p` is a unique name prefix.
fn rmsnorm(g: &mut GraphBuilder, p: &str, x: &str, w: &str, out: &str) {
    g.node("Pow", &[x, "c_two"], &[&format!("{p}_pow")], vec![]);
    g.node(
        "ReduceMean",
        &[&format!("{p}_pow")],
        &[&format!("{p}_mean")],
        vec![attr_ints("axes", &[-1]), attr_i("keepdims", 1)],
    );
    g.node(
        "Add",
        &[&format!("{p}_mean"), "c_eps"],
        &[&format!("{p}_var")],
        vec![],
    );
    g.node(
        "Sqrt",
        &[&format!("{p}_var")],
        &[&format!("{p}_std")],
        vec![],
    );
    g.node(
        "Div",
        &[x, &format!("{p}_std")],
        &[&format!("{p}_normed")],
        vec![],
    );
    g.node("Mul", &[&format!("{p}_normed"), w], &[out], vec![]);
}

/// Neox (rotate-half) RoPE over `x` `[1, heads, S, head_dim]`, matching
/// `candle_nn::rotary_emb::rope`: `out = x*[cos,cos] + [-x2, x1]*[sin,sin]`.
fn rope(g: &mut GraphBuilder, p: &str, x: &str, out: &str) {
    g.node(
        "Split",
        &[x],
        &[&format!("{p}_x1"), &format!("{p}_x2")],
        vec![attr_i("axis", 3)],
    );
    g.node("Neg", &[&format!("{p}_x2")], &[&format!("{p}_nx2")], vec![]);
    g.node(
        "Concat",
        &[&format!("{p}_nx2"), &format!("{p}_x1")],
        &[&format!("{p}_rot")],
        vec![attr_i("axis", 3)],
    );
    g.node("Mul", &[x, "cos2"], &[&format!("{p}_xc")], vec![]);
    g.node(
        "Mul",
        &[&format!("{p}_rot"), "sin2"],
        &[&format!("{p}_rs")],
        vec![],
    );
    g.node(
        "Add",
        &[&format!("{p}_xc"), &format!("{p}_rs")],
        &[out],
        vec![],
    );
}

/// `[1, S, dim]` projection output -> `[1, heads, S, head_dim]`.
fn split_heads(g: &mut GraphBuilder, p: &str, x: &str, shape: &str, out: &str) {
    g.node("Reshape", &[x, shape], &[&format!("{p}_r")], vec![]);
    g.node(
        "Transpose",
        &[&format!("{p}_r")],
        &[out],
        vec![attr_ints("perm", &[0, 2, 1, 3])],
    );
}

/// GQA: `[1, n_kv, T, d]` -> `[1, n_heads, T, d]` by repeating each KV head
/// `n_heads/n_kv` times consecutively (same layout as candle's `repeat_kv`).
fn gqa_expand(g: &mut GraphBuilder, p: &str, x: &str, out: &str) {
    g.node("Unsqueeze", &[x, "axes_gqa"], &[&format!("{p}_u")], vec![]);
    g.node(
        "Expand",
        &[&format!("{p}_u"), "shape_gqa_expand"],
        &[&format!("{p}_e")],
        vec![],
    );
    g.node(
        "Reshape",
        &[&format!("{p}_e"), "shape_kv_expanded"],
        &[out],
        vec![],
    );
}

/// QKV projection with optional bias; returns the projected value's name.
fn proj(
    g: &mut GraphBuilder,
    p: &str,
    x: &str,
    w: &str,
    bias: Option<&str>,
    out_dim_label: &str,
) -> String {
    let mm = format!("{p}_{out_dim_label}_mm");
    g.op("MatMul", &[x, w], &mm);
    match bias {
        Some(b) => {
            let out = format!("{p}_{out_dim_label}");
            g.node("Add", &[&mm, b], &[&out], vec![]);
            out
        }
        None => mm,
    }
}

fn layer_inits(g: &mut GraphBuilder, i: usize, cfg: &DecoderConfig, w: &LayerInit) {
    let h = cfg.hidden as i64;
    let qd = cfg.q_dim() as i64;
    let kvd = cfg.kv_dim() as i64;
    let f = cfg.ffn as i64;
    let p = format!("l{i}");

    g.init_f32(&format!("{p}_attn_norm_w"), &[h], &w.attn_norm);
    g.init_f32(&format!("{p}_wq"), &[h, qd], &w.wq);
    g.init_f32(&format!("{p}_wk"), &[h, kvd], &w.wk);
    g.init_f32(&format!("{p}_wv"), &[h, kvd], &w.wv);
    if let Some(b) = &w.bq {
        g.init_f32(&format!("{p}_bq"), &[qd], b);
    }
    if let Some(b) = &w.bk {
        g.init_f32(&format!("{p}_bk"), &[kvd], b);
    }
    if let Some(b) = &w.bv {
        g.init_f32(&format!("{p}_bv"), &[kvd], b);
    }
    g.init_f32(&format!("{p}_wo"), &[qd, h], &w.wo);
    g.init_f32(&format!("{p}_ffn_norm_w"), &[h], &w.ffn_norm);
    g.init_f32(&format!("{p}_w_gate"), &[h, f], &w.w_gate);
    g.init_f32(&format!("{p}_w_up"), &[h, f], &w.w_up);
    g.init_f32(&format!("{p}_w_down"), &[f, h], &w.w_down);
}

/// Emit one decoder layer, `x_in` -> returned output name.
fn layer(g: &mut GraphBuilder, i: usize, w: &LayerInit, x_in: &str) -> String {
    let p = format!("l{i}");

    // --- attention ---
    rmsnorm(
        g,
        &format!("{p}_an"),
        x_in,
        &format!("{p}_attn_norm_w"),
        &format!("{p}_normed"),
    );
    let q = proj(
        g,
        &p,
        &format!("{p}_normed"),
        &format!("{p}_wq"),
        w.bq.as_ref().map(|_| format!("{p}_bq")).as_deref(),
        "q",
    );
    let k = proj(
        g,
        &p,
        &format!("{p}_normed"),
        &format!("{p}_wk"),
        w.bk.as_ref().map(|_| format!("{p}_bk")).as_deref(),
        "k",
    );
    let v = proj(
        g,
        &p,
        &format!("{p}_normed"),
        &format!("{p}_wv"),
        w.bv.as_ref().map(|_| format!("{p}_bv")).as_deref(),
        "v",
    );

    split_heads(
        g,
        &format!("{p}_qh"),
        &q,
        "shape_split_q",
        &format!("{p}_q_heads"),
    );
    split_heads(
        g,
        &format!("{p}_kh"),
        &k,
        "shape_split_kv",
        &format!("{p}_k_heads"),
    );
    split_heads(
        g,
        &format!("{p}_vh"),
        &v,
        "shape_split_kv",
        &format!("{p}_v_heads"),
    );

    rope(
        g,
        &format!("{p}_qr"),
        &format!("{p}_q_heads"),
        &format!("{p}_q_rope"),
    );
    rope(
        g,
        &format!("{p}_kr"),
        &format!("{p}_k_heads"),
        &format!("{p}_k_rope"),
    );

    // KV append; presents are graph outputs and also feed this layer's attention.
    let present_k = io::present_k(i);
    let present_v = io::present_v(i);
    g.node(
        "Concat",
        &[&io::past_k(i), &format!("{p}_k_rope")],
        &[&present_k],
        vec![attr_i("axis", 2)],
    );
    g.node(
        "Concat",
        &[&io::past_v(i), &format!("{p}_v_heads")],
        &[&present_v],
        vec![attr_i("axis", 2)],
    );

    gqa_expand(g, &format!("{p}_ke"), &present_k, &format!("{p}_k_full"));
    gqa_expand(g, &format!("{p}_ve"), &present_v, &format!("{p}_v_full"));

    g.node(
        "Transpose",
        &[&format!("{p}_k_full")],
        &[&format!("{p}_k_t")],
        vec![attr_ints("perm", &[0, 1, 3, 2])],
    );
    g.op(
        "MatMul",
        &[&format!("{p}_q_rope"), &format!("{p}_k_t")],
        &format!("{p}_scores"),
    );
    g.op(
        "Mul",
        &[&format!("{p}_scores"), "c_inv_sqrt_d"],
        &format!("{p}_scaled"),
    );
    g.op(
        "Add",
        &[&format!("{p}_scaled"), io::ATTN_MASK],
        &format!("{p}_masked"),
    );
    g.node(
        "Softmax",
        &[&format!("{p}_masked")],
        &[&format!("{p}_probs")],
        vec![attr_i("axis", -1)],
    );
    g.op(
        "MatMul",
        &[&format!("{p}_probs"), &format!("{p}_v_full")],
        &format!("{p}_ctx"),
    );
    g.node(
        "Transpose",
        &[&format!("{p}_ctx")],
        &[&format!("{p}_ctx_t")],
        vec![attr_ints("perm", &[0, 2, 1, 3])],
    );
    g.node(
        "Reshape",
        &[&format!("{p}_ctx_t"), "shape_merge_ctx"],
        &[&format!("{p}_ctx_m")],
        vec![],
    );
    g.op(
        "MatMul",
        &[&format!("{p}_ctx_m"), &format!("{p}_wo")],
        &format!("{p}_attn_out"),
    );
    g.op(
        "Add",
        &[x_in, &format!("{p}_attn_out")],
        &format!("{p}_x_attn"),
    );

    // --- MLP (SwiGLU) ---
    rmsnorm(
        g,
        &format!("{p}_fn"),
        &format!("{p}_x_attn"),
        &format!("{p}_ffn_norm_w"),
        &format!("{p}_normed2"),
    );
    g.op(
        "MatMul",
        &[&format!("{p}_normed2"), &format!("{p}_w_gate")],
        &format!("{p}_gate"),
    );
    g.op(
        "MatMul",
        &[&format!("{p}_normed2"), &format!("{p}_w_up")],
        &format!("{p}_up"),
    );
    g.op("Sigmoid", &[&format!("{p}_gate")], &format!("{p}_sig"));
    g.op(
        "Mul",
        &[&format!("{p}_gate"), &format!("{p}_sig")],
        &format!("{p}_silu"),
    );
    g.op(
        "Mul",
        &[&format!("{p}_silu"), &format!("{p}_up")],
        &format!("{p}_glu"),
    );
    g.op(
        "MatMul",
        &[&format!("{p}_glu"), &format!("{p}_w_down")],
        &format!("{p}_down"),
    );

    let out = format!("{p}_out");
    g.op("Add", &[&format!("{p}_x_attn"), &format!("{p}_down")], &out);
    out
}

/// Build the full ONNX model for a span of decoder layers.
///
/// `layers[j]` is layer `j` of the SPAN (KV I/O names use the span-local
/// index). Graph I/O:
///   inputs:  hidden `[1,S,H]`, attn_mask `[1,1,S,T]`, rope_cos/sin `[S,d/2]`,
///            past_k_j/past_v_j `[1,n_kv,P,d]`
///   outputs: hidden_out `[1,S,H]`, present_k_j/present_v_j `[1,n_kv,T,d]`
pub fn build_span_model(cfg: &DecoderConfig, layers: &[LayerInit]) -> ModelProto {
    let mut g = GraphBuilder::new();
    let h = Dim::Fixed(cfg.hidden as i64);
    let d = Dim::Fixed(cfg.head_dim as i64);
    let n_kv = Dim::Fixed(cfg.n_kv_heads as i64);

    g.input_f32(io::HIDDEN, &[Dim::Fixed(1), Dim::Sym("S"), h.clone()]);
    g.input_f32(
        io::ATTN_MASK,
        &[Dim::Fixed(1), Dim::Fixed(1), Dim::Sym("S"), Dim::Sym("T")],
    );
    g.input_f32(
        io::ROPE_COS,
        &[Dim::Sym("S"), Dim::Fixed(cfg.head_dim as i64 / 2)],
    );
    g.input_f32(
        io::ROPE_SIN,
        &[Dim::Sym("S"), Dim::Fixed(cfg.head_dim as i64 / 2)],
    );
    for j in 0..layers.len() {
        g.input_f32(
            &io::past_k(j),
            &[Dim::Fixed(1), n_kv.clone(), Dim::Sym("P"), d.clone()],
        );
        g.input_f32(
            &io::past_v(j),
            &[Dim::Fixed(1), n_kv.clone(), Dim::Sym("P"), d.clone()],
        );
    }
    g.output_f32(io::HIDDEN_OUT, &[Dim::Fixed(1), Dim::Sym("S"), h]);
    for j in 0..layers.len() {
        g.output_f32(
            &io::present_k(j),
            &[Dim::Fixed(1), n_kv.clone(), Dim::Sym("T"), d.clone()],
        );
        g.output_f32(
            &io::present_v(j),
            &[Dim::Fixed(1), n_kv.clone(), Dim::Sym("T"), d.clone()],
        );
    }

    shared_inits(&mut g, cfg);
    let mut x = io::HIDDEN.to_string();
    for (j, w) in layers.iter().enumerate() {
        layer_inits(&mut g, j, cfg, w);
        x = layer(&mut g, j, w, &x);
    }
    g.op("Identity", &[&x], io::HIDDEN_OUT);

    g.build("cobble_decoder_span")
}

/// Single-block models used by parity tests to localize numeric bugs.
pub mod test_graphs {
    use super::*;

    /// RMSNorm only: `x [1,S,H] -> out [1,S,H]` with weight `w`.
    pub fn rmsnorm_model(hidden: usize, eps: f32, w: &[f32]) -> ModelProto {
        let mut g = GraphBuilder::new();
        let h = Dim::Fixed(hidden as i64);
        g.input_f32("x", &[Dim::Fixed(1), Dim::Sym("S"), h.clone()]);
        g.output_f32("out", &[Dim::Fixed(1), Dim::Sym("S"), h]);
        g.init_f32("c_two", &[], &[2.0]);
        g.init_f32("c_eps", &[], &[eps]);
        g.init_f32("w", &[hidden as i64], w);
        rmsnorm(&mut g, "t", "x", "w", "out");
        g.build("rmsnorm_only")
    }

    /// RoPE only: `x [1,heads,S,D]`, cos/sin `[S,D/2]` -> `out`.
    pub fn rope_model(heads: usize, head_dim: usize) -> ModelProto {
        let mut g = GraphBuilder::new();
        g.input_f32(
            "x",
            &[
                Dim::Fixed(1),
                Dim::Fixed(heads as i64),
                Dim::Sym("S"),
                Dim::Fixed(head_dim as i64),
            ],
        );
        g.input_f32(
            io::ROPE_COS,
            &[Dim::Sym("S"), Dim::Fixed(head_dim as i64 / 2)],
        );
        g.input_f32(
            io::ROPE_SIN,
            &[Dim::Sym("S"), Dim::Fixed(head_dim as i64 / 2)],
        );
        g.output_f32(
            "out",
            &[
                Dim::Fixed(1),
                Dim::Fixed(heads as i64),
                Dim::Sym("S"),
                Dim::Fixed(head_dim as i64),
            ],
        );
        g.node(
            "Concat",
            &[io::ROPE_COS, io::ROPE_COS],
            &["cos2"],
            vec![attr_i("axis", -1)],
        );
        g.node(
            "Concat",
            &[io::ROPE_SIN, io::ROPE_SIN],
            &["sin2"],
            vec![attr_i("axis", -1)],
        );
        rope(&mut g, "t", "x", "out");
        g.build("rope_only")
    }
}

/// Additive causal attention mask `[1, 1, S, T]` with `T = index_pos + S`:
/// 0 where key position <= query position, -inf above the diagonal.
pub fn causal_mask(seq_len: usize, index_pos: usize) -> Vec<f32> {
    let t = index_pos + seq_len;
    let mut mask = vec![0f32; seq_len * t];
    for i in 0..seq_len {
        for j in 0..t {
            if j > index_pos + i {
                mask[i * t + j] = f32::NEG_INFINITY;
            }
        }
    }
    mask
}

/// RoPE cos/sin tables `[S, head_dim/2]` for absolute positions
/// `index_pos..index_pos+seq_len` — same math as the candle backend's
/// `precomput_freqs_cis`, evaluated only for the needed rows.
pub fn rope_tables(
    head_dim: usize,
    rope_theta: f32,
    index_pos: usize,
    seq_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = Vec::with_capacity(seq_len * half);
    let mut sin = Vec::with_capacity(seq_len * half);
    for pos in index_pos..index_pos + seq_len {
        for i in 0..half {
            let inv_freq = 1f32 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * inv_freq;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}
