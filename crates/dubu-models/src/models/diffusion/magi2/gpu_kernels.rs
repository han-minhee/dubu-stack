use super::cpu::GroupedLinear;
use super::*;

// ---------------------------------------------------------------------------
// CubeCL GPU kernels & GpuMagi2Model
// ---------------------------------------------------------------------------

pub(super) fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let cubes = (total as u32).div_ceil(wg).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    (cx, cy)
}

pub(super) fn norm_cube_dim(dev: &Device, cols: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (cols as u32).min(256).max(p);
    (desired.div_ceil(p) * p).min(dev.max_units_per_cube).max(p)
}

#[cube(launch_unchecked)]
#[allow(clippy::manual_clamp)]
pub(super) fn magi2_swiglu7_kernel(gate_up: &[f32], out: &mut [f32], total: u32, inner: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = inner as usize;
        let row = idx / d;
        let col = idx % d;
        let base = row * 2usize * d;
        let g = f32::min(gate_up[base + col], 7.0f32);
        let u_raw = gate_up[base + d + col];
        let u = f32::min(f32::max(u_raw, -7.0f32), 7.0f32);
        let sig = 1.0f32 / (1.0f32 + f32::exp(-1.702f32 * g));
        out[idx] = g * sig * (u + 1.0f32);
    }
}

pub fn magi2_swiglu7_gpu(
    dev: &Device,
    gate_up: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    inner: usize,
) {
    let total = rows * inner;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        magi2_swiglu7_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            gate_up.as_arg(),
            out.as_arg(),
            total as u32,
            inner as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn magi2_rms_norm_kernel(
    x: &[f32],
    weight: &[f32],
    row_mod: &[u32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] use_weight: bool,
    #[comptime] per_mod: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;

    let mut local_sq = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        let v = x[row_off + c];
        local_sq += v * v;
        c += cube_dim;
    }
    let plane_s = plane_sum(local_sq);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();
    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sq = 0.0f32;
    for p in 0..n_planes {
        total_sq += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_sq / f32::cast_from(cols) + eps);
    let mut w_off = 0usize;
    if per_mod {
        w_off = (row_mod[row] as usize) * cols_u;
    }
    let mut c2 = tid;
    while c2 < cols_u {
        let mut val = x[row_off + c2] * inv_rms;
        if use_weight {
            val *= weight[w_off + c2];
        }
        out[row_off + c2] = val;
        c2 += cube_dim;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn magi2_mhc_sinkhorn_mix_kernel(
    streams: &[f32],
    h_raw: &[f32],
    bias: &[f32],
    h_post: &mut [f32],
    h_res: &mut [f32],
    mixed: &mut [f32],
    n_stream: u32,
    hidden: u32,
    iters: u32,
) {
    let t = CUBE_POS_X as usize;
    let n = n_stream as usize;
    let c = hidden as usize;
    let h_dim = 2usize * n + n * n;
    let h_off = t * h_dim;

    // Cache pre-mix sigmoid gates in shared memory so the channel loop avoids
    // recomputing n*C exponentials per token.
    let mut pre_s = Shared::<[f32]>::new_slice(8usize);

    if UNIT_POS_X == 0u32 {
        for i in 0..n {
            let pre_l = h_raw[h_off + i] + bias[i];
            pre_s[i] = 1.0f32 / (1.0f32 + f32::exp(-pre_l));
            let post_l = h_raw[h_off + n + i] + bias[n + i];
            h_post[t * n + i] = 2.0f32 / (1.0f32 + f32::exp(-post_l));
        }

        // Fixed max 8x8 Sinkhorn-Knopp workspace in local array
        let mut m = Array::<f32>::new(64usize);
        for r in 0..n {
            let mut mx = f32::new(-1.0e30);
            for col in 0..n {
                let v = h_raw[h_off + 2usize * n + r * n + col] + bias[2usize * n + r * n + col];
                mx = f32::max(mx, v);
            }
            let mut s = f32::new(0.0);
            for col in 0..n {
                let v = h_raw[h_off + 2usize * n + r * n + col] + bias[2usize * n + r * n + col];
                let e = f32::exp(v - mx);
                m[r * n + col] = e;
                s += e;
            }
            let inv = 1.0f32 / f32::max(s, 1.0e-12f32);
            for col in 0..n {
                m[r * n + col] = m[r * n + col] * inv + 1.0e-12f32;
            }
        }
        for _ in 0..(iters as usize) {
            for col in 0..n {
                let mut s = f32::new(0.0);
                for r in 0..n {
                    s += m[r * n + col];
                }
                let inv = 1.0f32 / (s + 1.0e-12f32);
                for r in 0..n {
                    m[r * n + col] *= inv;
                }
            }
            for r in 0..n {
                let mut s = f32::new(0.0);
                for col in 0..n {
                    s += m[r * n + col];
                }
                let inv = 1.0f32 / (s + 1.0e-12f32);
                for col in 0..n {
                    m[r * n + col] *= inv;
                }
            }
        }
        for idx in 0..(n * n) {
            h_res[t * n * n + idx] = m[idx];
        }
    }
    sync_cube();

    let mut j = UNIT_POS_X as usize;
    while j < c {
        let mut acc = f32::new(0.0);
        for i in 0..n {
            acc += pre_s[i] * streams[(t * n + i) * c + j];
        }
        mixed[t * c + j] = acc;
        j += CUBE_DIM_X as usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn magi2_mhc_post_kernel(
    streams: &[f32],
    branch_out: &[f32],
    h_post: &[f32],
    h_res: &[f32],
    next_streams: &mut [f32],
    total: u32,
    n_stream: u32,
    hidden: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let n = n_stream as usize;
        let c = hidden as usize;
        let j = idx % c;
        let ti = idx / c;
        let t = ti / n;
        let i = ti % n;
        let mut acc = h_post[t * n + i] * branch_out[t * c + j];
        for k in 0..n {
            acc += h_res[(t * n + i) * n + k] * streams[(t * n + k) * c + j];
        }
        next_streams[idx] = acc;
    }
}

#[cube(launch_unchecked)]
pub(super) fn magi2_rope_kernel(
    tensor: &mut [f32],
    rope: &[f32],
    total_pairs: u32,
    heads: u32,
    head_dim: u32,
    rope_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_pairs as usize) {
        let rd = rope_dim as usize;
        let half = rd / 2usize;
        let nh = heads as usize;
        let hd = head_dim as usize;
        let p = idx % half;
        let r = idx / half;
        let s = rope[r * rd + p];
        let c = rope[r * rd + half + p];
        let r_base = r * nh * hd;
        for h in 0..nh {
            let base = r_base + h * hd;
            let x1 = tensor[base + p];
            let x2 = tensor[base + half + p];
            tensor[base + p] = x1 * c - x2 * s;
            tensor[base + half + p] = x2 * c + x1 * s;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn magi2_attention_with_sinks_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sinks: &[f32],
    out: &mut [f32],
    seq_len: u32,
    valid: u32,
    num_heads_q: u32,
    num_heads_kv: u32,
    head_dim: u32,
    scale: f32,
) {
    let qi = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let nh = num_heads_q as usize;
    let hd = head_dim as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    if qi < (seq_len as usize) && h < nh {
        let q_base = (qi * nh + h) * hd;
        if qi >= (valid as usize) {
            let mut d = tid;
            while d < hd {
                out[q_base + d] = 0.0f32;
                d += cdim;
            }
        } else {
            let nkv = num_heads_kv as usize;
            let group = nh / nkv;
            let kvh = h / group;

            // Single-pass online softmax with cooperative dot product across CUBE_DIM_X.
            // Keeps exact parity for head_dim <= 128 on both CPU (cdim=1) and GPU (cdim<=128).
            let mut q_s = Shared::<[f32]>::new_slice(128usize);
            let mut acc_s = Shared::<[f32]>::new_slice(128usize);
            let mut partial_s = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
            let mut dot_s = Shared::<[f32]>::new_slice(1usize);

            let mut d_init = tid;
            while d_init < hd {
                q_s[d_init] = q[q_base + d_init];
                acc_s[d_init] = 0.0f32;
                d_init += cdim;
            }
            sync_cube();

            let n_planes = (cdim / (PLANE_DIM as usize)).max(1usize);
            let mut m_max = f32::new(-1.0e30);
            let mut l_sum = f32::new(0.0);

            for ki in 0..(valid as usize) {
                let k_base = (ki * nkv + kvh) * hd;
                let mut local_dot = f32::new(0.0);
                let mut c = tid;
                while c < hd {
                    local_dot += q_s[c] * k[k_base + c];
                    c += cdim;
                }
                let p_dot = plane_sum(local_dot);
                if UNIT_POS_PLANE == 0u32 {
                    partial_s[PLANE_POS as usize] = p_dot;
                }
                sync_cube();
                if tid == 0usize {
                    let mut sum_d = f32::new(0.0);
                    for p_i in 0..n_planes {
                        sum_d += partial_s[p_i];
                    }
                    dot_s[0] = sum_d;
                }
                sync_cube();

                let s = dot_s[0] * scale;
                let m_new = select(ki == 0usize || s > m_max, s, m_max);
                let alpha = select(ki == 0usize, 0.0f32, f32::exp(m_max - m_new));
                let wt = f32::exp(s - m_new);
                l_sum = l_sum * alpha + wt;
                m_max = m_new;

                let mut d = tid;
                while d < hd {
                    acc_s[d] = acc_s[d] * alpha + wt * v[k_base + d];
                    d += cdim;
                }
            }

            let lse = m_max + f32::ln(f32::max(l_sum, 1.0e-30f32));
            let sink_gate = 1.0f32 / (1.0f32 + f32::exp(-(lse - sinks[h])));
            let factor = select(l_sum > 0.0f32, sink_gate / l_sum, 0.0f32);

            let mut d_out = tid;
            while d_out < hd {
                out[q_base + d_out] = acc_s[d_out] * factor;
                d_out += cdim;
            }
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn magi2_gate_and_permute_kernel(
    attn_seq: &[f32],
    g_mod: &[f32],
    perm: &[u32],
    out_mod: &mut [f32],
    total: u32,
    num_heads_q: u32,
    head_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let nh = num_heads_q as usize;
        let hd = head_dim as usize;
        let q_sz = nh * hd;
        let sorted = idx / q_sz;
        let rem = idx % q_sz;
        let h = rem / hd;
        let d = rem % hd;
        let orig = perm[sorted] as usize;
        let gate = 1.0f32 / (1.0f32 + f32::exp(-g_mod[sorted * nh + h]));
        out_mod[idx] = attn_seq[(orig * nh + h) * hd + d] * gate;
    }
}

#[cube(launch_unchecked)]
pub(super) fn magi2_split_qkv_kernel(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    seq_len: u32,
    q_sz: u32,
    kv_sz: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let qs = q_sz as usize;
    let kvs = kv_sz as usize;
    let total = (seq_len as usize) * (qs + 2usize * kvs);
    if idx < total {
        let qkv_sz = qs + 2usize * kvs;
        let r = idx / qkv_sz;
        let col = idx % qkv_sz;
        let val = qkv[idx];
        if col < qs {
            q[r * qs + col] = val;
        } else if col < qs + kvs {
            k[r * kvs + (col - qs)] = val;
        } else {
            v[r * kvs + (col - qs - kvs)] = val;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn magi2_permute_rows_kernel(
    src: &[f32],
    perm: &[u32],
    dst: &mut [f32],
    total: u32,
    row_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let rd = row_dim as usize;
        let out_row = idx / rd;
        let col = idx % rd;
        let in_row = perm[out_row] as usize;
        dst[idx] = src[in_row * rd + col];
    }
}

/// GPU-resident MAGI-2 linear wrapper that handles shared (`num_modality == 1`)
/// and per-modality (`num_modality == 3`) projections via `GpuLinear`.
pub struct GpuGroupedLinear {
    pub mats: Vec<GpuLinear>,
    pub out_features: usize,
    pub in_features: usize,
}

impl GpuGroupedLinear {
    pub fn from_host(dev: &Device, g: &GroupedLinear, fmt: GpuWeightFormat) -> Result<Self> {
        let mut mats = Vec::with_capacity(g.num_modality);
        let chunk = g.out_features * g.in_features;
        for m in 0..g.num_modality {
            mats.push(GpuLinear::from_f32(
                dev,
                g.out_features,
                g.in_features,
                &g.weight[m * chunk..(m + 1) * chunk],
                None,
                fmt,
            )?);
        }
        Ok(Self {
            mats,
            out_features: g.out_features,
            in_features: g.in_features,
        })
    }

    pub fn forward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
    ) {
        self.forward_with_npu(dev, x, out, scratch, rows, sizes, None);
    }

    /// Unified GPU||NPU variant of [`Self::forward`] routing eligible dense projections through
    /// [`crate::models::npu_bridge::try_diffusion_gpu_linear_npu`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_npu(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        rows: usize,
        sizes: &[usize; NUM_MODALITIES],
        npu: Option<&dubu_npu::npu::NpuSession>,
    ) {
        if self.mats.len() == 1 {
            if !crate::models::npu_bridge::try_diffusion_gpu_linear_npu(
                dev,
                npu,
                &self.mats[0],
                x,
                out,
                &scratch.partial,
                rows,
            ) {
                self.mats[0].forward(dev, x, out, scratch, rows);
            }
            return;
        }
        let mut row_off = 0usize;
        for (m, &cnt) in sizes.iter().enumerate() {
            if cnt > 0 {
                let x_off = row_off * self.in_features;
                let x_len = cnt * self.in_features;
                let o_off = row_off * self.out_features;
                let o_len = cnt * self.out_features;
                // Ensure storage-buffer bind offsets satisfy wgpu/Vulkan/DX12/Metal alignment (256 B).
                let x_aligned = (x_off * 4).is_multiple_of(256);
                let o_aligned = (o_off * 4).is_multiple_of(256);
                let x_tmp = if x_aligned {
                    None
                } else {
                    let t = dev.empty_f32(x_len);
                    crate::models::arch::copy_slice(dev, x, &t, x_off, 0, x_len);
                    Some(t)
                };
                let o_tmp = if o_aligned {
                    None
                } else {
                    Some(dev.empty_f32(o_len))
                };
                let x_slice_opt = x_aligned.then(|| x.slice_elems(x_off, x_len));
                let o_slice_opt = o_aligned.then(|| out.slice_elems(o_off, o_len));
                let x_s = x_tmp
                    .as_ref()
                    .or(x_slice_opt.as_ref())
                    .expect("x buffer slice");
                let o_s = o_tmp
                    .as_ref()
                    .or(o_slice_opt.as_ref())
                    .expect("o buffer slice");
                self.mats[m].forward(dev, x_s, o_s, scratch, cnt);
                if let Some(t) = o_tmp {
                    crate::models::arch::copy_slice(dev, &t, out, 0, o_off, o_len);
                }
            }
            row_off += cnt;
        }
    }
}

pub struct GpuMagi2Mhc {
    pub num_stream: usize,
    pub proj: GpuGroupedLinear,
    pub bias: GpuBuffer,
}

pub struct GpuMagi2Attention {
    pub pre_norm: GpuBuffer,
    pub pre_norm_per_mod: bool,
    pub linear_g: GpuGroupedLinear,
    pub linear_qkv: GpuGroupedLinear,
    pub linear_proj: GpuGroupedLinear,
    pub sinks: GpuBuffer,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub qk_norm_per_mod: bool,
}

pub struct GpuMagi2DenseMlp {
    pub pre_norm: GpuBuffer,
    pub pre_norm_per_mod: bool,
    pub gate_up_proj: GpuGroupedLinear,
    pub down_proj: GpuGroupedLinear,
}

pub struct GpuMagi2MoeLayer {
    pub pre_norm: GpuBuffer,
    pub split_linear: GpuGroupedLinear,
    pub merge_linear: GpuGroupedLinear,
    pub router_weight: GpuBuffer,
    pub expert_bias: GpuBuffer,
    pub w_gate_up: GpuBuffer,
    pub w_down: GpuBuffer,
    pub shared_gate_up_proj: GpuGroupedLinear,
    pub shared_down_proj: GpuGroupedLinear,
    pub modality_gate_up_proj: GpuGroupedLinear,
    pub modality_down_proj: GpuGroupedLinear,
}

#[allow(clippy::large_enum_variant)]
pub enum GpuMagi2Mlp {
    Dense(GpuMagi2DenseMlp),
    Moe(GpuMagi2MoeLayer),
}

pub struct GpuMagi2Layer {
    pub attention: GpuMagi2Attention,
    pub mlp: GpuMagi2Mlp,
    pub mhc_attn: GpuMagi2Mhc,
    pub mhc_mlp: GpuMagi2Mhc,
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_clamp)]
pub(super) fn magi2_moe_forward_kernel(
    x: &[f32],
    router_w: &[f32],
    expert_bias: &[f32],
    w_gate_up: &[f32],
    w_down: &[f32],
    out: &mut [f32],
    rows: u32,
    num_heads: u32,
    num_experts: u32,
    top_k: u32,
    d_head: u32,
    d_exp: u32,
    route_scale: f32,
) {
    let r = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    if r >= (rows as usize) || h >= (num_heads as usize) {
        return;
    }
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nh = num_heads as usize;
    let ne = num_experts as usize;
    let tk = top_k as usize;
    let dh = d_head as usize;
    let de = d_exp as usize;
    let mid = nh * dh;
    let x_base = r * mid + h * dh;

    // Cooperative Wave32 routing + parallel expert gate/up/down.
    // Works identically when CUBE_DIM_X == 1 (CubeCL CPU backend) or 32 (HIP Wave32).
    let mut top_ids = Shared::<[u32]>::new_slice(16usize);
    let mut top_scores = Shared::<[f32]>::new_slice(16usize);
    let mut top_biased = Shared::<[f32]>::new_slice(16usize);
    let mut hid = Shared::<[f32]>::new_slice(64usize);
    let mut norm_sh = Shared::<[f32]>::new_slice(1usize);

    if tid == 0usize {
        for k in 0..tk {
            top_ids[k] = 0u32;
            top_scores[k] = 0.0f32;
            top_biased[k] = f32::new(-1.0e30);
        }
    }
    let mut j_z = tid;
    while j_z < dh {
        out[x_base + j_z] = 0.0f32;
        j_z += cdim;
    }
    sync_cube();

    for e in 0..ne {
        let r_off = (h * ne + e) * dh;
        let mut partial = 0.0f32;
        let mut j = tid;
        while j < dh {
            partial += x[x_base + j] * router_w[r_off + j];
            j += cdim;
        }
        let dot = plane_sum(partial);
        if tid == 0usize {
            let s = 1.0f32 / (1.0f32 + f32::exp(-dot));
            let b = s + expert_bias[h * ne + e];
            let mut pos = tk;
            for k in 0..tk {
                if b > top_biased[k] {
                    pos = k;
                    break;
                }
            }
            if pos < tk {
                let mut m = tk - 1usize;
                while m > pos {
                    top_ids[m] = top_ids[m - 1usize];
                    top_scores[m] = top_scores[m - 1usize];
                    top_biased[m] = top_biased[m - 1usize];
                    m -= 1usize;
                }
                top_ids[pos] = e as u32;
                top_scores[pos] = s;
                top_biased[pos] = b;
            }
        }
    }
    sync_cube();
    if tid == 0usize {
        let mut sum_s = 0.0f32;
        for k in 0..tk {
            sum_s += top_scores[k];
        }
        norm_sh[0] = f32::max(sum_s, 1.0e-12f32);
    }
    sync_cube();
    let norm = norm_sh[0];

    for k_sel in 0..tk {
        let e = top_ids[k_sel] as usize;
        let wt = (top_scores[k_sel] / norm) * route_scale;
        let gu_off = (h * ne + e) * 2usize * de * dh;
        let dn_off = (h * ne + e) * dh * de;
        let mut k = tid;
        while k < de {
            let mut dg = 0.0f32;
            let mut du = 0.0f32;
            for j in 0..dh {
                let xv = x[x_base + j];
                dg += xv * w_gate_up[gu_off + k * dh + j];
                du += xv * w_gate_up[gu_off + (de + k) * dh + j];
            }
            let gc = f32::min(dg, 7.0f32);
            let uc = f32::min(f32::max(du, -7.0f32), 7.0f32);
            hid[k] = gc * (1.0f32 / (1.0f32 + f32::exp(-1.702f32 * gc))) * (uc + 1.0f32);
            k += cdim;
        }
        sync_cube();
        let mut j = tid;
        while j < dh {
            let mut acc = 0.0f32;
            for kk in 0..de {
                acc += hid[kk] * w_down[dn_off + j * de + kk];
            }
            out[x_base + j] += wt * acc;
            j += cdim;
        }
        sync_cube();
    }
}
