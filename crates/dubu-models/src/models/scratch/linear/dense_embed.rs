use super::super::*;

use cubecl::prelude::*;
use dubu_kernels::kernels::{Device, GpuBuffer, embedding, gemm, gemv, quant};

#[cube(launch_unchecked)]
fn gemm_f32_cpu_simple_kernel(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let idx = CUBE_POS_X as usize;
    let r_u = rows as usize;
    let c_u = cols as usize;
    let total = (batch as usize) * r_u;
    if idx < total {
        let b = idx / r_u;
        let r = idx % r_u;
        let x_off = b * c_u;
        let w_off = r * c_u;
        let mut acc = 0.0f32;
        for c in 0..c_u {
            acc += x[x_off + c] * w[w_off + c];
        }
        out[idx] = acc;
    }
}

fn gemm_f32_cpu_simple(
    dev: &Device,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    let total = batch * rows;
    if total == 0 {
        return;
    }
    unsafe {
        gemm_f32_cpu_simple_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total as u32, 1, 1),
            CubeDim::new_1d(1),
            w.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

impl WeightMatrix {
    /// Dispatch linear projection `out = x * W^T` selecting GEMV (`<= dense_gemv_max_batch`)
    /// or tiled shared-memory GEMM (`> dense_gemv_max_batch`).
    pub fn linear(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        if self.expects_fwht_input() {
            let needed = batch * self.cols();
            if partial_scratch.len >= needed {
                quant::fwht_rows_block32(dev, x, partial_scratch, needed);
                self.linear_pre_fwht(dev, partial_scratch, out, partial_scratch, batch);
            } else {
                let tmp_rot = dev.empty_f32(needed);
                quant::fwht_rows_block32(dev, x, &tmp_rot, needed);
                self.linear_pre_fwht(dev, &tmp_rot, out, partial_scratch, batch);
            }
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear(dev, x, &tmp, partial_scratch, batch);
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch <= gemv_max {
            match self {
                Self::F32 { buf, rows, cols } => {
                    if dev.profile.backend_name == "cpu" {
                        gemm_f32_cpu_simple(dev, buf, x, out, batch, *rows, *cols);
                    } else {
                        gemv::gemv_f32(dev, buf, x, out, *rows, *cols, batch);
                    }
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemv::gemv_f16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    gemv::gemv_bf16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } => {
                    gemv::gemv_q4_0_soa(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        *rows,
                        *cols,
                        *scales_per_row_u32,
                        batch,
                    );
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                } => {
                    gemv::gemv_q8_0_soa_strided(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                        batch,
                    );
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    // Use K-splitting only for decode/tiny-batch wide matrices exceeding LLC.
                    let use_ksplit = if *cols >= 2048
                        && (*rows * *cols) > (dev.profile.last_level_cache_bytes / 2)
                    {
                        dev.profile.q4k_ksplit
                    } else {
                        1
                    };
                    gemv::gemv_q4k_soa(
                        dev,
                        qs,
                        scales_mins,
                        x,
                        out,
                        Some(partial_scratch),
                        *rows,
                        *cols,
                        batch,
                        use_ksplit,
                    );
                }
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q4k_direct(dev, raw_u32, x, out, *rows, *cols, batch);
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q5k_soa(dev, qs, qh, scales_mins, x, out, *rows, *cols, batch);
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q6k_soa(dev, ql, qh, scales, x, out, *rows, *cols, batch);
                }
                Self::UProg24 { .. }
                | Self::U2I8 { .. }
                | Self::U2I8_64 { .. }
                | Self::U3Sliced { .. }
                | Self::USpq3Ldlq { .. }
                | Self::URes24 { .. }
                | Self::UProg45 { .. }
                | Self::UProg46 { .. }
                | Self::U8H { .. }
                | Self::RowChunked { .. }
                | Self::HostSpilled(_) => unreachable!(),
            }
        } else {
            match self {
                Self::F32 { buf, rows, cols } => {
                    if dev.profile.backend_name == "cpu" {
                        gemm_f32_cpu_simple(dev, buf, x, out, batch, *rows, *cols);
                    } else {
                        gemm::gemm_f32(dev, buf, x, out, batch, *rows, *cols);
                    }
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemm::gemm_f16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    gemm::gemm_bf16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } => {
                    gemm::gemm_q4_0_soa(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *scales_per_row_u32,
                    );
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                } => {
                    gemm::gemm_q8_0_soa_strided(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q4k_soa(dev, qs, scales_mins, x, out, batch, *rows, *cols);
                }
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q4k_direct(dev, raw_u32, x, out, batch, *rows, *cols);
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q5k_soa(dev, qs, qh, scales_mins, x, out, batch, *rows, *cols);
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, *rows, *cols);
                }
                Self::UProg24 { .. }
                | Self::U2I8 { .. }
                | Self::U2I8_64 { .. }
                | Self::U3Sliced { .. }
                | Self::USpq3Ldlq { .. }
                | Self::URes24 { .. }
                | Self::UProg45 { .. }
                | Self::UProg46 { .. }
                | Self::U8H { .. }
                | Self::RowChunked { .. }
                | Self::HostSpilled(_) => unreachable!(),
            }
        }
    }

    /// Gather token embeddings for `token_ids` into `out` (`[batch, cols]`), supporting vocab sharding.
    pub fn embed_gather_sharded(
        &self,
        dev: &Device,
        token_ids: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        vocab_offset: usize,
        local_vocab: usize,
    ) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.embed_gather_sharded(dev, token_ids, out, batch, vocab_offset, local_vocab);
            }
            Self::RowChunked { chunks, cols, .. } => {
                let len = batch * *cols;
                let mut wrote = false;
                let mut chunk_off = 0usize;
                let tmp = dev.empty_f32(len);
                for chunk in chunks {
                    let c_rows = chunk.rows();
                    let lo = chunk_off.max(vocab_offset);
                    let hi = (chunk_off + c_rows).min(vocab_offset + local_vocab);
                    if lo < hi {
                        let dst = if !wrote { out } else { &tmp };
                        chunk.embed_gather_sharded(dev, token_ids, dst, batch, lo, hi - lo);
                        if wrote {
                            crate::models::arch::add_inplace(dev, out, &tmp, len);
                        } else {
                            wrote = true;
                        }
                    }
                    chunk_off += c_rows;
                }
            }
            Self::Bf16Packed { buf, cols, .. } => {
                embedding::embedding_bf16_sharded(
                    dev,
                    buf,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    vocab_offset,
                    local_vocab,
                );
            }
            Self::Q8_0SoA {
                qs,
                scales,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                embedding::embedding_q8_0_soa_sharded(
                    dev,
                    qs,
                    scales,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    vocab_offset,
                    local_vocab,
                );
            }
            _ => {
                assert_eq!(
                    vocab_offset,
                    0,
                    "vocab-sharded embedding requires BF16Packed or Q8_0SoA (got {:?})",
                    self.dtype()
                );
                let _ = local_vocab;
                self.embed_gather(dev, token_ids, out, batch);
            }
        }
    }

    /// Gather token embeddings for `tokens` into `out` (`[tokens.len(), cols]`).
    /// Uses scalar kernel-arg dispatch for `tokens.len() == 1` to avoid per-step GPU buffer allocation.
    pub fn embed_gather_tokens(&self, dev: &Device, tokens: &[u32], out: &GpuBuffer) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.embed_gather_tokens(dev, tokens, out);
            return;
        }
        if tokens.len() == 1 {
            let tok = tokens[0];
            match self {
                Self::F32 { buf, cols, .. } => {
                    embedding::embedding_f32_single(dev, buf, tok, out, *cols);
                    return;
                }
                Self::F16Packed { buf, cols, .. } => {
                    embedding::embedding_f16_packed_single(dev, buf, tok, out, *cols);
                    return;
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    embedding::embedding_bf16_sharded_single(dev, buf, tok, out, *cols, 0, *rows);
                    return;
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    ..
                } => {
                    embedding::embedding_q8_0_soa_strided_single(
                        dev,
                        qs,
                        scales,
                        tok,
                        out,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                    return;
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    let compact = dubu_kernels::kernels::q4k_scales::q4k_soa_is_compact(
                        scales_mins.len,
                        *rows,
                        *cols,
                    );
                    embedding::embedding_q4k_soa_single(
                        dev,
                        qs,
                        scales_mins,
                        tok,
                        out,
                        *cols,
                        compact,
                    );
                    return;
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    cols,
                    ..
                } => {
                    embedding::embedding_q5k_soa_single(dev, qs, qh, scales_mins, tok, out, *cols);
                    return;
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    cols,
                    ..
                } => {
                    embedding::embedding_q6k_soa_single(dev, ql, qh, scales, tok, out, *cols);
                    return;
                }
                Self::RowChunked { chunks, rows, .. } => {
                    let tok_u = tok as usize;
                    assert!(
                        tok_u < *rows,
                        "RowChunked embed_gather_tokens out of range: tok={tok_u} rows={rows}"
                    );
                    let mut row_off = 0usize;
                    for chunk in chunks {
                        let c_rows = chunk.rows();
                        if tok_u < row_off + c_rows {
                            chunk.embed_gather_tokens(dev, &[(tok_u - row_off) as u32], out);
                            return;
                        }
                        row_off += c_rows;
                    }
                    unreachable!();
                }
                _ => {}
            }
        }
        let g_tok = dev.create_u32(tokens);
        self.embed_gather(dev, &g_tok, out, tokens.len());
    }

    /// Gather token embeddings for `token_ids` into `out` (`[batch, cols]`).
    pub fn embed_gather(&self, dev: &Device, token_ids: &GpuBuffer, out: &GpuBuffer, batch: usize) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.embed_gather(dev, token_ids, out, batch);
            }
            Self::F32 { buf, cols, .. } => {
                embedding::embedding_f32(dev, buf, token_ids, out, batch, *cols);
            }
            Self::F16Packed { buf, cols, .. } => {
                embedding::embedding_f16_packed(dev, buf, token_ids, out, batch, *cols);
            }
            Self::Bf16Packed { buf, rows, cols } => {
                embedding::embedding_bf16_sharded(dev, buf, token_ids, out, batch, *cols, 0, *rows);
            }
            Self::Q8_0SoA {
                qs,
                scales,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                embedding::embedding_q8_0_soa_strided(
                    dev,
                    qs,
                    scales,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            }
            Self::Q4KSoA {
                qs,
                scales_mins,
                rows,
                cols,
            } => {
                let compact = dubu_kernels::kernels::q4k_scales::q4k_soa_is_compact(
                    scales_mins.len,
                    *rows,
                    *cols,
                );
                embedding::embedding_q4k_soa(
                    dev,
                    qs,
                    scales_mins,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    compact,
                );
            }
            Self::Q5KSoA {
                qs,
                qh,
                scales_mins,
                cols,
                ..
            } => {
                embedding::embedding_q5k_soa(
                    dev,
                    qs,
                    qh,
                    scales_mins,
                    token_ids,
                    out,
                    batch,
                    *cols,
                );
            }
            Self::Q6KSoA {
                ql,
                qh,
                scales,
                cols,
                ..
            } => {
                embedding::embedding_q6k_soa(dev, ql, qh, scales, token_ids, out, batch, *cols);
            }
            Self::RowChunked { chunks, cols, .. } => {
                let len = batch * *cols;
                let mut row_off = 0usize;
                let tmp = dev.empty_f32(len);
                for (ci, chunk) in chunks.iter().enumerate() {
                    let c_rows = chunk.rows();
                    let dst = if ci == 0 { out } else { &tmp };
                    chunk.embed_gather_sharded(dev, token_ids, dst, batch, row_off, c_rows);
                    if ci > 0 {
                        crate::models::arch::add_inplace(dev, out, &tmp, len);
                    }
                    row_off += c_rows;
                }
            }
            Self::Q4_0SoA { .. }
            | Self::Q4KDirect { .. }
            | Self::UProg24 { .. }
            | Self::U2I8 { .. }
            | Self::U2I8_64 { .. }
            | Self::U3Sliced { .. }
            | Self::USpq3Ldlq { .. }
            | Self::URes24 { .. }
            | Self::UProg45 { .. }
            | Self::UProg46 { .. }
            | Self::U8H { .. } => {
                panic!("unsupported embedding dtype {:?}", self.dtype());
            }
        }
    }
}
