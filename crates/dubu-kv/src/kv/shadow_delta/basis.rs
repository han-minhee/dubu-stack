use super::*;

/// Deterministic SplitMix64 step used for seed vectors (no external RNG dependency).
pub(super) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn seed_vector(dim: usize, component: usize, salt: u64) -> Vec<f32> {
    let mut state = salt
        ^ (component as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        state = splitmix64(state);
        let unit = (state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        v.push(unit * 2.0 - 1.0);
    }
    v
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub(super) fn orthonormalize_against(v: &mut [f32], columns: &[Vec<f32>]) {
    // Two modified Gram-Schmidt passes give robust re-orthogonalization.
    for _ in 0..2 {
        for col in columns {
            let proj = dot(v, col);
            for (vi, &ci) in v.iter_mut().zip(col.iter()) {
                *vi -= proj * ci;
            }
        }
    }
}

pub(super) fn normalize(v: &mut [f32]) -> f32 {
    let norm = dot(v, v).sqrt();
    if norm > 1.0e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
        norm
    } else {
        0.0
    }
}

/// Canonical unit vector orthogonal to `columns`, used when power iteration has zero residual
/// (zero or rank-deficient covariance matrices).
pub(super) fn canonical_complement(dim: usize, columns: &[Vec<f32>]) -> Vec<f32> {
    for axis in 0..dim {
        let mut candidate = vec![0.0f32; dim];
        candidate[axis] = 1.0;
        orthonormalize_against(&mut candidate, columns);
        if normalize(&mut candidate) > 0.5 {
            return candidate;
        }
    }
    // Only reachable when rank > dim, which config validation rejects.
    vec![0.0f32; dim]
}

pub(super) fn matvec(cov: &[f32], dim: usize, v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; dim];
    for i in 0..dim {
        let row = &cov[i * dim..(i + 1) * dim];
        out[i] = dot(row, v);
    }
    out
}

/// Thin orthonormal basis `U_r in R^{dim x rank}` stored compactly in `f16`.
///
/// Columns are stored column-major: column `j` occupies `data_f16[j * dim .. (j + 1) * dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowKvBasis {
    dim: usize,
    rank: usize,
    data_f16: Vec<f16>,
}

impl ShadowKvBasis {
    /// Stored basis dimension `d`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Stored basis rank `r`.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Exact stored bytes (`d * r * 2` for `f16` basis columns).
    pub fn byte_size(&self) -> usize {
        self.data_f16.len() * 2
    }

    /// Raw `f16` column storage (column-major).
    pub fn data_f16(&self) -> &[f16] {
        &self.data_f16
    }

    /// Extract column `j` as `f32`.
    pub fn column_f32(&self, j: usize) -> Vec<f32> {
        let start = j * self.dim;
        self.data_f16[start..start + self.dim]
            .iter()
            .map(|v| v.to_f32())
            .collect()
    }

    /// Fit a deterministic rank-`rank` basis from the covariance matrix `K^T K`.
    pub(super) fn fit_from_covariance(cov: &[f32], dim: usize, rank: usize) -> Self {
        let mut columns: Vec<Vec<f32>> = Vec::with_capacity(rank);
        let salt = 0x243F_6A88_85A3_08D3u64;
        for j in 0..rank {
            let mut v = seed_vector(dim, j, salt);
            orthonormalize_against(&mut v, &columns);
            if normalize(&mut v) == 0.0 {
                v = canonical_complement(dim, &columns);
            }
            let mut converged = false;
            for _ in 0..64 {
                let mut w = matvec(cov, dim, &v);
                orthonormalize_against(&mut w, &columns);
                if normalize(&mut w) == 0.0 {
                    converged = false;
                    break;
                }
                let align = dot(&v, &w).abs();
                v = w;
                if align > 1.0 - 1.0e-6 {
                    converged = true;
                    break;
                }
            }
            if !converged {
                let mut retry = matvec(cov, dim, &v);
                orthonormalize_against(&mut retry, &columns);
                if normalize(&mut retry) == 0.0 {
                    retry = canonical_complement(dim, &columns);
                }
                v = retry;
            }
            orthonormalize_against(&mut v, &columns);
            if normalize(&mut v) == 0.0 {
                v = canonical_complement(dim, &columns);
            }
            columns.push(v);
        }
        let mut data_f16 = Vec::with_capacity(dim * rank);
        for col in &columns {
            for &x in col {
                data_f16.push(f16::from_f32(x));
            }
        }
        Self {
            dim,
            rank,
            data_f16,
        }
    }

    /// Fit a thin basis directly from `seq_len` keys laid out contiguous row-major `[seq, dim]`.
    pub fn fit_from_keys(
        keys: &[f32],
        seq_len: usize,
        dim: usize,
        rank: usize,
    ) -> Result<Self, ShadowKvError> {
        if dim == 0 || rank == 0 || rank > dim {
            return Err(ShadowKvError::InvalidConfig(format!(
                "dim={dim}, rank={rank} invalid"
            )));
        }
        let expected = seq_len
            .checked_mul(dim)
            .ok_or_else(|| ShadowKvError::InvalidInput("sequence length overflow".to_owned()))?;
        if keys.len() != expected {
            return Err(ShadowKvError::InvalidInput(format!(
                "keys len {} != seq_len*dim ({expected})",
                keys.len()
            )));
        }
        let mut cov = vec![0.0f32; dim * dim];
        for t in 0..seq_len {
            let k = &keys[t * dim..(t + 1) * dim];
            for i in 0..dim {
                let ki = k[i];
                if ki == 0.0 {
                    continue;
                }
                for j in i..dim {
                    cov[i * dim + j] += ki * k[j];
                }
            }
        }
        for i in 0..dim {
            for j in i + 1..dim {
                cov[j * dim + i] = cov[i * dim + j];
            }
        }
        Ok(Self::fit_from_covariance(&cov, dim, rank))
    }

    /// Project a key vector into low-rank coordinates `c = U_r^T k`.
    pub fn project(&self, key: &[f32]) -> Vec<f32> {
        let mut coords = Vec::with_capacity(self.rank);
        for j in 0..self.rank {
            let start = j * self.dim;
            let col = &self.data_f16[start..start + self.dim];
            let mut sum = 0.0f32;
            for (ck, &k) in col.iter().zip(key.iter()) {
                sum += ck.to_f32() * k;
            }
            coords.push(sum);
        }
        coords
    }

    /// Reconstruct `k_hat = U_r c` from low-rank coordinates.
    pub fn reconstruct(&self, coords: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        for (j, &cj) in coords.iter().enumerate().take(self.rank) {
            if cj == 0.0 {
                continue;
            }
            let start = j * self.dim;
            let col = &self.data_f16[start..start + self.dim];
            for (o, &ck) in out.iter_mut().zip(col.iter()) {
                *o += cj * ck.to_f32();
            }
        }
        out
    }

    /// Maximum orthonormality deviation `max |<u_i, u_j> - delta_ij|`.
    pub fn orthonormality_error(&self) -> f32 {
        let mut max_err = 0.0f32;
        let columns: Vec<Vec<f32>> = (0..self.rank).map(|j| self.column_f32(j)).collect();
        for i in 0..self.rank {
            for j in 0..self.rank {
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (dot(&columns[i], &columns[j]) - expected).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        max_err
    }
}
