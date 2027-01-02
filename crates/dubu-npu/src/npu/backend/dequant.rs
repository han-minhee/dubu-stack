/// Cache-tiled (32x32) Rayon-parallel Q4-packed (`[rows, n_blocks * block_bytes]`) -> FP16 `[cols, rows]`
/// dequantization + transpose. Reads contiguous weight blocks, decodes each scale once per block,
/// transposes in an L1 stack tile, and writes contiguous output rows.
#[allow(dead_code)]
pub fn dequant_q4_packed_to_f16_kn_tiled(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Vec<u16> {
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};
    use rayon::prelude::*;

    const TILE: usize = 32;
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let mut w_kn = vec![0u16; cols * rows];
    let n_rt = rows.div_ceil(TILE);
    let n_ct = cols.div_ceil(TILE);
    let w_kn_addr = w_kn.as_mut_ptr() as usize;

    (0..n_rt).into_par_iter().for_each(|rt| {
        let r0 = rt * TILE;
        let r_len = (rows - r0).min(TILE);
        let mut tile = [0u16; TILE * TILE];
        for ct in 0..n_ct {
            let c0 = ct * TILE;
            let c_len = (cols - c0).min(TILE);
            for rr in 0..r_len {
                let r = r0 + rr;
                let s_row = r * n_blocks;
                let mut prev_blk = usize::MAX;
                let mut d = 0.0f32;
                let mut blk_off = 0usize;
                for cc in 0..c_len {
                    let c = c0 + cc;
                    let blk = c / bs;
                    if blk != prev_blk {
                        prev_blk = blk;
                        d = f16_bits_to_f32(w_scales_f16[s_row + blk]);
                        blk_off = (s_row + blk) * block_bytes;
                    }
                    let within = c - blk * bs;
                    let byte = w_q4_packed[blk_off + within / 2];
                    let nib = if (within & 1) == 1 {
                        byte >> 4
                    } else {
                        byte & 0x0F
                    };
                    tile[cc * TILE + rr] = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                }
            }
            // SAFETY: distinct `rt` own disjoint column ranges `[r0..r0+r_len]` inside every row `c`.
            let base = w_kn_addr as *mut u16;
            for cc in 0..c_len {
                let dst_off = (c0 + cc) * rows + r0;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile[cc * TILE..].as_ptr(),
                        base.add(dst_off),
                        r_len,
                    );
                }
            }
        }
    });
    w_kn
}

/// Cache-tiled (32x32) Rayon-parallel Q8 (`[rows, cols]`) -> FP16 `[cols, rows]`
/// dequantization + transpose.
#[allow(dead_code)]
pub fn dequant_q8_to_f16_kn_tiled(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Vec<u16> {
    use dubu_core::core::{f16_bits_to_f32, f32_to_f16_bits};
    use rayon::prelude::*;

    const TILE: usize = 32;
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let mut w_kn = vec![0u16; cols * rows];
    let n_rt = rows.div_ceil(TILE);
    let n_ct = cols.div_ceil(TILE);
    let w_kn_addr = w_kn.as_mut_ptr() as usize;

    (0..n_rt).into_par_iter().for_each(|rt| {
        let r0 = rt * TILE;
        let r_len = (rows - r0).min(TILE);
        let mut tile = [0u16; TILE * TILE];
        for ct in 0..n_ct {
            let c0 = ct * TILE;
            let c_len = (cols - c0).min(TILE);
            for rr in 0..r_len {
                let r = r0 + rr;
                let s_row = r * n_blocks;
                let w_row = r * cols;
                let mut prev_blk = usize::MAX;
                let mut d = 0.0f32;
                for cc in 0..c_len {
                    let c = c0 + cc;
                    let blk = c / bs;
                    if blk != prev_blk {
                        prev_blk = blk;
                        d = f16_bits_to_f32(w_scales_f16[s_row + blk]);
                    }
                    tile[cc * TILE + rr] = f32_to_f16_bits(d * (w_q8[w_row + c] as f32));
                }
            }
            // SAFETY: distinct `rt` own disjoint column ranges `[r0..r0+r_len]` inside every row `c`.
            let base = w_kn_addr as *mut u16;
            for cc in 0..c_len {
                let dst_off = (c0 + cc) * rows + r0;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tile[cc * TILE..].as_ptr(),
                        base.add(dst_off),
                        r_len,
                    );
                }
            }
        }
    });
    w_kn
}
