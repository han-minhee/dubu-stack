use super::*;

pub(in super::super) fn expand_hc_norm(
    dev: &Device,
    mut v: Vec<f32>,
    h: usize,
    hc: usize,
    bytes: &mut u64,
) -> GpuBuffer {
    if v.len() == h && hc > 1 {
        let mut rep = Vec::with_capacity(hc * h);
        for _ in 0..hc {
            rep.extend_from_slice(&v);
        }
        v = rep;
    }
    *bytes += (v.len() * 4) as u64;
    dev.create_f32(&v)
}

pub(in super::super) fn try_concat_q8_0_soa_rows(
    dev: &Device,
    a: &WeightMatrix,
    b: &WeightMatrix,
) -> Option<WeightMatrix> {
    match (a, b) {
        (
            WeightMatrix::Q8_0SoA {
                qs: a_qs,
                scales: a_sc,
                rows: a_rows,
                cols: a_cols,
                qs_row_stride_u32: a_qstride,
                scales_per_row_u32: a_sstride,
            },
            WeightMatrix::Q8_0SoA {
                qs: b_qs,
                scales: b_sc,
                rows: b_rows,
                cols: b_cols,
                qs_row_stride_u32: b_qstride,
                scales_per_row_u32: b_sstride,
            },
        ) if a_cols == b_cols && a_qstride == b_qstride && a_sstride == b_sstride => {
            let a_q_len = a_rows.checked_mul(*a_qstride)?;
            let a_sc_len = a_rows.checked_mul(*a_sstride)?;
            let b_q_len = b_rows.checked_mul(*b_qstride)?;
            let b_sc_len = b_rows.checked_mul(*b_sstride)?;
            let rows = a_rows.checked_add(*b_rows)?;
            let mut qs_all = dev.read_u32(a_qs).ok()?;
            if qs_all.len() < a_q_len {
                return None;
            }
            qs_all.truncate(a_q_len);
            let b_qs_v = dev.read_u32(b_qs).ok()?;
            qs_all.extend_from_slice(b_qs_v.get(..b_q_len)?);
            let mut sc_all = dev.read_u32(a_sc).ok()?;
            if sc_all.len() < a_sc_len {
                return None;
            }
            sc_all.truncate(a_sc_len);
            let b_sc_v = dev.read_u32(b_sc).ok()?;
            sc_all.extend_from_slice(b_sc_v.get(..b_sc_len)?);
            Some(WeightMatrix::Q8_0SoA {
                qs: dev.create_u32(&qs_all),
                scales: dev.create_u32(&sc_all),
                rows,
                cols: *a_cols,
                qs_row_stride_u32: *a_qstride,
                scales_per_row_u32: *a_sstride,
            })
        }
        _ => None,
    }
}

pub(in super::super) fn try_concat_f32_rows(
    dev: &Device,
    a: &WeightMatrix,
    b: &WeightMatrix,
) -> Option<WeightMatrix> {
    match (a, b) {
        (
            WeightMatrix::F32 {
                buf: a_buf,
                rows: a_rows,
                cols: a_cols,
            },
            WeightMatrix::F32 {
                buf: b_buf,
                rows: b_rows,
                cols: b_cols,
            },
        ) if a_cols == b_cols && *b_rows == 1 => {
            let a_len = a_rows.checked_mul(*a_cols)?;
            let b_len = b_rows.checked_mul(*b_cols)?;
            let rows = a_rows.checked_add(*b_rows)?;
            let mut all = dev.read_f32(a_buf).ok()?;
            if all.len() < a_len {
                return None;
            }
            all.truncate(a_len);
            let b_f = dev.read_f32(b_buf).ok()?;
            all.extend_from_slice(b_f.get(..b_len)?);
            Some(WeightMatrix::F32 {
                buf: dev.create_f32(&all),
                rows,
                cols: *a_cols,
            })
        }
        _ => None,
    }
}

struct GgufSource<'a> {
    gguf: &'a GgufFile,
    opts: &'a LoadOptions,
}

impl Qwen4TensorSource for GgufSource<'_> {
    fn has_tensor(&self, name: &str) -> bool {
        self.gguf.tensors.contains_key(name)
    }

    fn tensor_is_1d(&self, name: &str) -> Result<bool> {
        Ok(self.gguf.tensor_info(name)?.dims.len() == 1)
    }

    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        crate::models::weights::read_f32_vector(self.gguf, name)
    }

    fn load_matrix(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<WeightMatrix> {
        crate::models::arch::load_matrix(dev, self.gguf, name, self.opts, bytes)
    }

    fn load_opt_matrix(
        &self,
        dev: &Device,
        name: &str,
        bytes: &mut u64,
    ) -> Result<Option<WeightMatrix>> {
        crate::models::arch::load_opt_matrix(dev, self.gguf, name, self.opts, bytes)
    }

    fn load_vec(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<GpuBuffer> {
        crate::models::arch::load_vec(dev, self.gguf, name, bytes)
    }

    fn load_opt_vec(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<Option<GpuBuffer>> {
        crate::models::arch::load_opt_vec(dev, self.gguf, name, bytes)
    }

    fn load_matrix_any(
        &self,
        dev: &Device,
        names: &[&str],
        bytes: &mut u64,
    ) -> Result<WeightMatrix> {
        crate::models::arch::load_matrix_any(dev, self.gguf, names, self.opts, bytes)
    }

    fn load_opt_matrix_any(
        &self,
        dev: &Device,
        names: &[&str],
        bytes: &mut u64,
    ) -> Result<Option<WeightMatrix>> {
        crate::models::arch::load_opt_matrix_any(dev, self.gguf, names, self.opts, bytes)
    }

    fn load_vec_any(&self, dev: &Device, names: &[&str], bytes: &mut u64) -> Result<GpuBuffer> {
        crate::models::arch::load_vec_any(dev, self.gguf, names, bytes)
    }

    fn load_opt_vec_any(
        &self,
        dev: &Device,
        names: &[&str],
        bytes: &mut u64,
    ) -> Result<Option<GpuBuffer>> {
        crate::models::arch::load_opt_vec_any(dev, self.gguf, names, bytes)
    }

    fn load_packed_moe(
        &self,
        dev: &Device,
        weight_name: &str,
        prefix: &str,
        n_exp: usize,
        bytes: &mut u64,
    ) -> Result<PackedMoeProj> {
        crate::models::arch::load_packed_moe_proj(dev, self.gguf, weight_name, prefix, n_exp, bytes)
    }

    fn load_ple_table(
        &self,
        bytes: &mut u64,
        allocatable_uma: u64,
        topo: &dubu_core::core::MemoryTopology,
        names: &[&str],
    ) -> Result<Option<HostEmbeddingTable>> {
        HostEmbeddingTable::load_opt_any_with_policy(
            self.gguf,
            names,
            &self.opts.ssd_offload,
            self.opts.memory_policy,
            *bytes,
            allocatable_uma,
            Some(topo),
        )
    }

    fn missing_required(&self, kind: &str, names: &[&str]) -> ModelError {
        match kind {
            "HC norm" => ModelError::Unsupported(format!(
                "missing required HC norm tensor: {}",
                names.join(" | ")
            )),
            _ => ModelError::Unsupported(format!(
                "missing {kind} tensor (tried: {})",
                names.join(", ")
            )),
        }
    }
}

pub fn load_qwen4_weights(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    load_qwen4_weights_dist(dev, gguf, cfg, opts, None, bytes)
}

pub fn load_qwen4_weights_dist(
    dev: &Device,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    let source = GgufSource { gguf, opts };
    load_qwen4_weights_from(dev, &source, cfg, opts, dist, bytes)
}
