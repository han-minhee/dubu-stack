use super::*;

// ---------------------------------------------------------------------------
// 3. Block-parallel GDN state rebuild planner & reference executor
// ---------------------------------------------------------------------------

/// Commit strategy for recurrent state after speculative verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnCommitStrategy {
    /// Rebuild only the single accepted boundary state `S_{t0 + a}` from the pre-verify
    /// checkpoint `S_{t0}` and the accepted prefix tokens `0..a`.
    SingleBoundaryRebuild,
}

/// Plan for block-parallel GDN verification and single-boundary state commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdnRebuildPlan {
    pub seq_len_before: usize,
    pub verify_len: usize,
    pub n_heads: usize,
    pub key_dim: usize,
    pub val_dim: usize,
    pub chunk_size: usize,
    /// Bytes for the single pre-verify checkpoint `S_{t0}`.
    pub saved_checkpoint_bytes: usize,
    /// Naive speculative verification would save/write one state per verified token.
    pub naive_state_writes: usize,
    /// Intra-chunk parallel outputs compute directly without mutating persistent state.
    pub planned_verify_state_writes: usize,
    /// Block-parallel chunk ranges partitioning `0..verify_len`.
    pub chunk_ranges: Vec<Range<usize>>,
    pub commit_strategy: GdnCommitStrategy,
}

/// Stateless planner for GDN block-parallel verification (`plan` is an associated function).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GdnStateRebuildPlanner;

impl GdnStateRebuildPlanner {
    pub fn new() -> Self {
        Self
    }

    /// Plan block-parallel verification for `verify_len` draft tokens starting after
    /// `seq_len_before` committed tokens.
    pub fn plan(
        seq_len_before: usize,
        verify_len: usize,
        n_heads: usize,
        key_dim: usize,
        val_dim: usize,
        chunk_size: usize,
    ) -> GdnRebuildPlan {
        let chunk_size = chunk_size.max(1);
        let mut chunk_ranges = Vec::new();
        let mut start = 0usize;
        while start < verify_len {
            let end = start.saturating_add(chunk_size).min(verify_len);
            chunk_ranges.push(start..end);
            start = end;
        }
        let state_elems = n_heads.saturating_mul(key_dim).saturating_mul(val_dim);
        GdnRebuildPlan {
            seq_len_before,
            verify_len,
            n_heads,
            key_dim,
            val_dim,
            chunk_size,
            saved_checkpoint_bytes: state_elems.saturating_mul(std::mem::size_of::<f32>()),
            naive_state_writes: verify_len,
            planned_verify_state_writes: 0,
            chunk_ranges,
            commit_strategy: GdnCommitStrategy::SingleBoundaryRebuild,
        }
    }
}

/// Per-token inputs for a GDN / linear-attention recurrent layer.
///
/// `q` and `k` are flattened `[n_heads, key_dim]`, `v` is `[n_heads, val_dim]`, and `decay`
/// and `beta` each have length `n_heads`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnStepInputs {
    pub n_heads: usize,
    pub key_dim: usize,
    pub val_dim: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub decay: Vec<f32>,
    pub beta: Vec<f32>,
}

impl GdnStepInputs {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_heads: usize,
        key_dim: usize,
        val_dim: usize,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        decay: Vec<f32>,
        beta: Vec<f32>,
    ) -> Self {
        Self {
            n_heads,
            key_dim,
            val_dim,
            q,
            k,
            v,
            decay,
            beta,
        }
    }
}

/// Output of block-parallel verification.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnVerifyResult {
    /// Per-token layer outputs `y_t` (flattened `[n_heads, val_dim]`).
    pub outputs: Vec<Vec<f32>>,
    /// Persistent state writes performed during verification (always `0`).
    pub state_writes: usize,
}

/// Pure-Rust reference GDN recurrent state for `[n_heads, key_dim, val_dim]`.
///
/// State is stored head-major as `S[h][key_dim][val_dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnState {
    n_heads: usize,
    key_dim: usize,
    val_dim: usize,
    data: Vec<f32>,
    state_writes: usize,
}

impl GdnState {
    pub fn new(n_heads: usize, key_dim: usize, val_dim: usize) -> Self {
        let len = n_heads * key_dim * val_dim;
        Self {
            n_heads,
            key_dim,
            val_dim,
            data: vec![0.0; len],
            state_writes: 0,
        }
    }

    pub fn from_data(n_heads: usize, key_dim: usize, val_dim: usize, data: Vec<f32>) -> Self {
        let expected = n_heads * key_dim * val_dim;
        assert_eq!(
            data.len(),
            expected,
            "GdnState data length mismatch: expected {expected}, got {}",
            data.len()
        );
        Self {
            n_heads,
            key_dim,
            val_dim,
            data,
            state_writes: 0,
        }
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        (self.n_heads, self.key_dim, self.val_dim)
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Number of persistent state writes performed by this state instance.
    pub fn state_writes(&self) -> usize {
        self.state_writes
    }

    /// Reset the state-write counter to zero.
    pub fn reset_state_writes(&mut self) {
        self.state_writes = 0;
    }

    #[inline]
    fn head_offset(&self, head: usize) -> usize {
        head * self.key_dim * self.val_dim
    }

    fn check_inputs(&self, inp: &GdnStepInputs) {
        assert_eq!(
            (inp.n_heads, inp.key_dim, inp.val_dim),
            (self.n_heads, self.key_dim, self.val_dim),
            "GdnStepInputs shape does not match GdnState shape"
        );
        assert_eq!(inp.q.len(), self.n_heads * self.key_dim);
        assert_eq!(inp.k.len(), self.n_heads * self.key_dim);
        assert_eq!(inp.v.len(), self.n_heads * self.val_dim);
        assert_eq!(inp.decay.len(), self.n_heads);
        assert_eq!(inp.beta.len(), self.n_heads);
    }

    /// Naive token-by-token reference step: mutates persistent state and returns `y_t`.
    pub fn step_autoregressive(&mut self, inp: &GdnStepInputs) -> Vec<f32> {
        self.check_inputs(inp);
        let mut out = vec![0.0f32; self.n_heads * self.val_dim];
        let kd = self.key_dim;
        let vd = self.val_dim;
        for h in 0..self.n_heads {
            let gamma = inp.decay[h];
            let beta = inp.beta[h];
            let off = self.head_offset(h);
            let k_slice = &inp.k[h * kd..(h + 1) * kd];
            let q_slice = &inp.q[h * kd..(h + 1) * kd];
            let v_slice = &inp.v[h * vd..(h + 1) * vd];
            let out_slice = &mut out[h * vd..(h + 1) * vd];

            // pred = S^T * k  (val_dim)
            let mut pred = vec![0.0f32; vd];
            for (i, &ki) in k_slice.iter().enumerate() {
                if ki == 0.0 {
                    continue;
                }
                let row = off + i * vd;
                for j in 0..vd {
                    pred[j] += self.data[row + j] * ki;
                }
            }
            // err = v - gamma * pred
            let mut err = vec![0.0f32; vd];
            for j in 0..vd {
                err[j] = v_slice[j] - gamma * pred[j];
            }
            // S_new = gamma * S + beta * k * err^T
            for (i, &ki) in k_slice.iter().enumerate() {
                let row = off + i * vd;
                let bk = beta * ki;
                for j in 0..vd {
                    let prev = self.data[row + j];
                    self.data[row + j] = gamma * prev + bk * err[j];
                }
            }
            // y = S_new^T * q
            for (i, &qi) in q_slice.iter().enumerate() {
                if qi == 0.0 {
                    continue;
                }
                let row = off + i * vd;
                for j in 0..vd {
                    out_slice[j] += self.data[row + j] * qi;
                }
            }
        }
        self.state_writes = self.state_writes.saturating_add(1);
        out
    }

    /// Compute all outputs for `inputs` in block-parallel chunks using chunk-wise affine state
    /// maps (`S_end = A_chunk * S_start + B_chunk`) while reading `&self` read-only.
    ///
    /// Performs zero persistent state writes.
    pub fn verify_block_parallel(
        &self,
        inputs: &[GdnStepInputs],
        chunk_size: usize,
    ) -> GdnVerifyResult {
        let m = inputs.len();
        if m == 0 {
            return GdnVerifyResult {
                outputs: Vec::new(),
                state_writes: 0,
            };
        }
        for inp in inputs {
            self.check_inputs(inp);
        }
        let chunk_size = chunk_size.max(1);
        let h_count = self.n_heads;
        let kd = self.key_dim;
        let vd = self.val_dim;
        let head_elems = kd * vd;
        let mut outputs = Vec::with_capacity(m);
        outputs.resize_with(m, || vec![0.0f32; h_count * vd]);

        // Local working copy of the chunk-start state; `self.data` is never mutated.
        let mut state_start = self.data.clone();

        let mut chunk_begin = 0usize;
        while chunk_begin < m {
            let chunk_end = (chunk_begin + chunk_size).min(m);
            let token_count = chunk_end - chunk_begin;
            let mut state_next = state_start.clone();

            for h in 0..h_count {
                // Per-head chunk affine map: S_j = P_j * S_start + R_j.
                let mut p = vec![0.0f32; kd * kd];
                for i in 0..kd {
                    p[i * kd + i] = 1.0;
                }
                let mut r = vec![0.0f32; head_elems];
                let head_off = h * head_elems;

                // Temporary scratch reused across tokens in this chunk.
                let mut kt_p = vec![0.0f32; kd];
                let mut kt_r = vec![0.0f32; vd];
                let mut p_new = vec![0.0f32; kd * kd];
                let mut r_new = vec![0.0f32; head_elems];
                let mut p_t_q = vec![0.0f32; kd];

                for local in 0..token_count {
                    let t = chunk_begin + local;
                    let inp = &inputs[t];
                    let gamma = inp.decay[h];
                    let beta = inp.beta[h];
                    let k_slice = &inp.k[h * kd..(h + 1) * kd];
                    let q_slice = &inp.q[h * kd..(h + 1) * kd];
                    let v_slice = &inp.v[h * vd..(h + 1) * vd];

                    // P_new = A_t * P = gamma * P - gamma * beta * k * (k^T * P)
                    kt_p.fill(0.0);
                    for (i, &ki) in k_slice.iter().enumerate() {
                        if ki == 0.0 {
                            continue;
                        }
                        let prow = i * kd;
                        for col in 0..kd {
                            kt_p[col] += ki * p[prow + col];
                        }
                    }
                    let gamma_beta = gamma * beta;
                    for (i, &ki) in k_slice.iter().enumerate() {
                        let prow = i * kd;
                        let scale = gamma_beta * ki;
                        for col in 0..kd {
                            p_new[prow + col] = gamma * p[prow + col] - scale * kt_p[col];
                        }
                    }

                    // R_new = A_t * R + B_t = gamma * R + beta * k * (v - gamma * k^T R)
                    kt_r.fill(0.0);
                    for (i, &ki) in k_slice.iter().enumerate() {
                        if ki == 0.0 {
                            continue;
                        }
                        let rrow = i * vd;
                        for j in 0..vd {
                            kt_r[j] += ki * r[rrow + j];
                        }
                    }
                    for (i, &ki) in k_slice.iter().enumerate() {
                        let rrow = i * vd;
                        let bk = beta * ki;
                        for j in 0..vd {
                            r_new[rrow + j] =
                                gamma * r[rrow + j] + bk * (v_slice[j] - gamma * kt_r[j]);
                        }
                    }

                    p.copy_from_slice(&p_new);
                    r.copy_from_slice(&r_new);

                    // y_t = S_start^T * (P^T * q_t) + R^T * q_t
                    // u = P^T * q
                    p_t_q.fill(0.0);
                    for (row, &q_r) in q_slice.iter().enumerate() {
                        if q_r == 0.0 {
                            continue;
                        }
                        let prow = row * kd;
                        for col in 0..kd {
                            p_t_q[col] += p[prow + col] * q_r;
                        }
                    }
                    let out_slice = &mut outputs[t][h * vd..(h + 1) * vd];
                    for i in 0..kd {
                        let qi = q_slice[i];
                        let srow = head_off + i * vd;
                        let rrow = i * vd;
                        let ptq_i = p_t_q[i];
                        for j in 0..vd {
                            out_slice[j] += state_start[srow + j] * ptq_i + r[rrow + j] * qi;
                        }
                    }
                }

                // Chain chunk end state: S_end = P * S_start + R.
                for i in 0..kd {
                    let prow = i * kd;
                    let s_out_row = head_off + i * vd;
                    for j in 0..vd {
                        let mut acc = r[i * vd + j];
                        for col in 0..kd {
                            acc += p[prow + col] * state_start[head_off + col * vd + j];
                        }
                        state_next[s_out_row + j] = acc;
                    }
                }
            }
            state_start = state_next;
            chunk_begin = chunk_end;
        }

        GdnVerifyResult {
            outputs,
            state_writes: 0,
        }
    }

    /// Commit the accepted prefix by rebuilding exactly one boundary state `S_{t0+a}` from the
    /// current checkpoint and accepted prefix tokens `0..a`.
    ///
    /// Returns the number of persistent state writes: `1` when `accepted_count > 0`, `0` when
    /// `accepted_count == 0` (no state mutation).
    pub fn commit_accepted_prefix(
        &mut self,
        inputs: &[GdnStepInputs],
        accepted_count: usize,
    ) -> usize {
        let accepted = accepted_count.min(inputs.len());
        if accepted == 0 {
            return 0;
        }
        for inp in &inputs[..accepted] {
            self.check_inputs(inp);
        }
        let h_count = self.n_heads;
        let kd = self.key_dim;
        let vd = self.val_dim;
        let head_elems = kd * vd;
        let mut next = self.data.clone();

        for h in 0..h_count {
            let head_off = h * head_elems;
            let mut p = vec![0.0f32; kd * kd];
            for i in 0..kd {
                p[i * kd + i] = 1.0;
            }
            let mut r = vec![0.0f32; head_elems];
            let mut kt_p = vec![0.0f32; kd];
            let mut kt_r = vec![0.0f32; vd];
            let mut p_new = vec![0.0f32; kd * kd];
            let mut r_new = vec![0.0f32; head_elems];

            for inp in &inputs[..accepted] {
                let gamma = inp.decay[h];
                let beta = inp.beta[h];
                let k_slice = &inp.k[h * kd..(h + 1) * kd];
                let v_slice = &inp.v[h * vd..(h + 1) * vd];

                kt_p.fill(0.0);
                for (i, &ki) in k_slice.iter().enumerate() {
                    if ki == 0.0 {
                        continue;
                    }
                    let prow = i * kd;
                    for col in 0..kd {
                        kt_p[col] += ki * p[prow + col];
                    }
                }
                let gamma_beta = gamma * beta;
                for (i, &ki) in k_slice.iter().enumerate() {
                    let prow = i * kd;
                    let scale = gamma_beta * ki;
                    for col in 0..kd {
                        p_new[prow + col] = gamma * p[prow + col] - scale * kt_p[col];
                    }
                }

                kt_r.fill(0.0);
                for (i, &ki) in k_slice.iter().enumerate() {
                    if ki == 0.0 {
                        continue;
                    }
                    let rrow = i * vd;
                    for j in 0..vd {
                        kt_r[j] += ki * r[rrow + j];
                    }
                }
                for (i, &ki) in k_slice.iter().enumerate() {
                    let rrow = i * vd;
                    let bk = beta * ki;
                    for j in 0..vd {
                        r_new[rrow + j] = gamma * r[rrow + j] + bk * (v_slice[j] - gamma * kt_r[j]);
                    }
                }
                p.copy_from_slice(&p_new);
                r.copy_from_slice(&r_new);
            }

            for i in 0..kd {
                let prow = i * kd;
                let s_out_row = head_off + i * vd;
                for j in 0..vd {
                    let mut acc = r[i * vd + j];
                    for col in 0..kd {
                        acc += p[prow + col] * self.data[head_off + col * vd + j];
                    }
                    next[s_out_row + j] = acc;
                }
            }
        }

        self.data = next;
        self.state_writes = self.state_writes.saturating_add(1);
        1
    }
}
