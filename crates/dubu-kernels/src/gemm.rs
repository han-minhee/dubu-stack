use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use cubecl::prelude::*;
use half::{bf16, f16};

use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use dubu_core::TargetFamily;

const TILE_M: usize = 16;
const TILE_N: usize = 16;
const TILE_K: usize = 16;

const BLK64_M: usize = 64;
const BLK64_N: usize = 64;
const BLK64_K: usize = 32;

/// Branchless IEEE-754 magic-constant signed `Q4_0` nibble conversion (`(nib & 0xF) - 8.0`).
#[cube]
fn u4_to_f32_signed_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388616.0f32
}

#[cube]
fn pack_f32_vec4(a: f32, b: f32, c: f32, d: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

#[cube]
fn u6_to_f32_signed_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (q & 0x3Fu32)) - 8388640.0f32
}

#[cube]
fn u4_to_f32_unsigned_magic(nib: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (nib & 0x0Fu32)) - 8388608.0f32
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_x_tile_64x32_f32_vec4_128t(
    x: &[Vector<f32, Const<4>>],
    buf_x: &mut Shared<[Vector<f32, Const<4>>]>,
    blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    lt: usize,
) {
    let bg = lt / 8usize;
    let kq = lt % 8usize;
    let gb0 = b_base + bg * 4usize;
    let gb1 = gb0 + 1usize;
    let gb2 = gb0 + 2usize;
    let gb3 = gb0 + 3usize;
    let kv = blk * 8usize + kq;
    let sh_k_base = kq * 4usize;

    let x0 = if gb0 < batch_u {
        x[gb0 * vec4_cols + kv]
    } else {
        Vector::new(0.0f32)
    };
    let x1 = if gb1 < batch_u {
        x[gb1 * vec4_cols + kv]
    } else {
        Vector::new(0.0f32)
    };
    let x2 = if gb2 < batch_u {
        x[gb2 * vec4_cols + kv]
    } else {
        Vector::new(0.0f32)
    };
    let x3 = if gb3 < batch_u {
        x[gb3 * vec4_cols + kv]
    } else {
        Vector::new(0.0f32)
    };

    #[unroll]
    for j in 0..4usize {
        buf_x[(sh_k_base + j) * 16usize + bg] =
            pack_f32_vec4(x0.extract(j), x1.extract(j), x2.extract(j), x3.extract(j));
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_x_tile_64x32_f32_vec4(
    x: &[Vector<f32, Const<4>>],
    buf_x: &mut Shared<[Vector<f32, Const<4>>]>,
    blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    lt: usize,
) {
    let bg = lt / 4usize;
    let kc = lt % 4usize;
    let gb0 = b_base + bg * 4usize;
    let gb1 = gb0 + 1usize;
    let gb2 = gb0 + 2usize;
    let gb3 = gb0 + 3usize;
    let kv_base = blk * 8usize + kc * 2usize;
    let sh_k_base = kc * 8usize;

    #[unroll]
    for sub in 0..2usize {
        let kv = kv_base + sub;
        let x0 = if gb0 < batch_u {
            x[gb0 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };
        let x1 = if gb1 < batch_u {
            x[gb1 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };
        let x2 = if gb2 < batch_u {
            x[gb2 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };
        let x3 = if gb3 < batch_u {
            x[gb3 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };

        #[unroll]
        for j in 0..4usize {
            let kk = sh_k_base + sub * 4usize + j;
            buf_x[kk * 16usize + bg] =
                pack_f32_vec4(x0.extract(j), x1.extract(j), x2.extract(j), x3.extract(j));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_w_tile_vec4_f32(
    w_or_qs: &[u32],
    scales: &[u32],
    buf_w: &mut Shared<[Vector<f32, Const<4>>]>,
    blk: usize,
    m_base: usize,
    rows_u: usize,
    words_per_row: usize,
    blocks_per_row: usize,
    spr_u: usize,
    stride_mg: usize,
    lt: usize,
    #[comptime] weight_kind: u32,
) {
    let mg = lt / 4usize;
    let kc = lt % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;

    if weight_kind == 0u32 || weight_kind == 3u32 {
        let k_base = kc * 8usize;
        #[unroll]
        for j in 0..4usize {
            let w_col = blk * 16usize + kc * 4usize + j;
            let w0 = if gm0 < rows_u {
                w_or_qs[gm0 * words_per_row + w_col]
            } else {
                0u32
            };
            let w1 = if gm1 < rows_u {
                w_or_qs[gm1 * words_per_row + w_col]
            } else {
                0u32
            };
            let w2 = if gm2 < rows_u {
                w_or_qs[gm2 * words_per_row + w_col]
            } else {
                0u32
            };
            let w3 = if gm3 < rows_u {
                w_or_qs[gm3 * words_per_row + w_col]
            } else {
                0u32
            };
            let kk = k_base + j * 2usize;
            if weight_kind == 0u32 {
                buf_w[kk * stride_mg + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        unpack_f16_lo(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        unpack_f16_lo(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        unpack_f16_lo(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        unpack_f16_lo(w3)
                    } else {
                        0.0f32
                    },
                );
                buf_w[(kk + 1usize) * stride_mg + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        unpack_f16_hi(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        unpack_f16_hi(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        unpack_f16_hi(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        unpack_f16_hi(w3)
                    } else {
                        0.0f32
                    },
                );
            } else {
                buf_w[kk * stride_mg + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w3)
                    } else {
                        0.0f32
                    },
                );
                buf_w[(kk + 1usize) * stride_mg + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w3)
                    } else {
                        0.0f32
                    },
                );
            }
        }
    } else {
        let s_col = blk / 2usize;
        let hi_scale = (blk % 2usize) != 0usize;
        let d0 = if gm0 < rows_u {
            let sw = scales[gm0 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d1 = if gm1 < rows_u {
            let sw = scales[gm1 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d2 = if gm2 < rows_u {
            let sw = scales[gm2 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d3 = if gm3 < rows_u {
            let sw = scales[gm3 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d_vec = pack_f32_vec4(d0, d1, d2, d3);

        if weight_kind == 1u32 {
            let k_base = kc * 8usize;
            #[unroll]
            for sub in 0..2usize {
                let q_off = blk * 8usize + kc * 2usize + sub;
                let q0 = if gm0 < rows_u {
                    w_or_qs[gm0 * words_per_row + q_off]
                } else {
                    0u32
                };
                let q1 = if gm1 < rows_u {
                    w_or_qs[gm1 * words_per_row + q_off]
                } else {
                    0u32
                };
                let q2 = if gm2 < rows_u {
                    w_or_qs[gm2 * words_per_row + q_off]
                } else {
                    0u32
                };
                let q3 = if gm3 < rows_u {
                    w_or_qs[gm3 * words_per_row + q_off]
                } else {
                    0u32
                };
                #[unroll]
                for byte_i in 0..4usize {
                    let sh = (byte_i * 8usize) as u32;
                    let vq = pack_f32_vec4(
                        sign_extend_i8(q0 >> sh),
                        sign_extend_i8(q1 >> sh),
                        sign_extend_i8(q2 >> sh),
                        sign_extend_i8(q3 >> sh),
                    );
                    buf_w[(k_base + sub * 4usize + byte_i) * stride_mg + mg] = vq * d_vec;
                }
            }
        } else {
            let q_off = blk * 4usize + kc;
            let q0 = if gm0 < rows_u {
                w_or_qs[gm0 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                w_or_qs[gm1 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                w_or_qs[gm2 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                w_or_qs[gm3 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let k_lo_base = kc * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let b0 = (q0 >> sh) & 0xFFu32;
                let b1 = (q1 >> sh) & 0xFFu32;
                let b2 = (q2 >> sh) & 0xFFu32;
                let b3 = (q3 >> sh) & 0xFFu32;
                let v_lo = pack_f32_vec4(
                    u4_to_f32_signed_magic(b0 & 0x0Fu32),
                    u4_to_f32_signed_magic(b1 & 0x0Fu32),
                    u4_to_f32_signed_magic(b2 & 0x0Fu32),
                    u4_to_f32_signed_magic(b3 & 0x0Fu32),
                );
                let v_hi = pack_f32_vec4(
                    u4_to_f32_signed_magic(b0 >> 4u32),
                    u4_to_f32_signed_magic(b1 >> 4u32),
                    u4_to_f32_signed_magic(b2 >> 4u32),
                    u4_to_f32_signed_magic(b3 >> 4u32),
                );
                let k_lo = k_lo_base + byte_i;
                buf_w[k_lo * stride_mg + mg] = v_lo * d_vec;
                buf_w[(k_lo + 16usize) * stride_mg + mg] = v_hi * d_vec;
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_w_tile_vec4_f32_128t(
    w_or_qs: &[u32],
    scales: &[u32],
    buf_w: &mut Shared<[Vector<f32, Const<4>>]>,
    blk: usize,
    m_base: usize,
    rows_u: usize,
    words_per_row: usize,
    blocks_per_row: usize,
    spr_u: usize,
    lt: usize,
    #[comptime] weight_kind: u32,
) {
    let mg = lt / 8usize;
    let kq = lt % 8usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let k_base = kq * 4usize;

    if weight_kind == 0u32 || weight_kind == 3u32 {
        #[unroll]
        for p in 0..2usize {
            let w_col = blk * 16usize + kq * 2usize + p;
            let w0 = if gm0 < rows_u {
                w_or_qs[gm0 * words_per_row + w_col]
            } else {
                0u32
            };
            let w1 = if gm1 < rows_u {
                w_or_qs[gm1 * words_per_row + w_col]
            } else {
                0u32
            };
            let w2 = if gm2 < rows_u {
                w_or_qs[gm2 * words_per_row + w_col]
            } else {
                0u32
            };
            let w3 = if gm3 < rows_u {
                w_or_qs[gm3 * words_per_row + w_col]
            } else {
                0u32
            };
            let kk = k_base + p * 2usize;
            if weight_kind == 0u32 {
                buf_w[kk * 16usize + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        unpack_f16_lo(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        unpack_f16_lo(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        unpack_f16_lo(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        unpack_f16_lo(w3)
                    } else {
                        0.0f32
                    },
                );
                buf_w[(kk + 1usize) * 16usize + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        unpack_f16_hi(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        unpack_f16_hi(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        unpack_f16_hi(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        unpack_f16_hi(w3)
                    } else {
                        0.0f32
                    },
                );
            } else {
                buf_w[kk * 16usize + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        crate::fp16_util::unpack_bf16_lo(w3)
                    } else {
                        0.0f32
                    },
                );
                buf_w[(kk + 1usize) * 16usize + mg] = pack_f32_vec4(
                    if gm0 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w0)
                    } else {
                        0.0f32
                    },
                    if gm1 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w1)
                    } else {
                        0.0f32
                    },
                    if gm2 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w2)
                    } else {
                        0.0f32
                    },
                    if gm3 < rows_u {
                        crate::fp16_util::unpack_bf16_hi(w3)
                    } else {
                        0.0f32
                    },
                );
            }
        }
    } else {
        let s_col = blk / 2usize;
        let hi_scale = (blk % 2usize) != 0usize;
        let d0 = if gm0 < rows_u {
            let sw = scales[gm0 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d1 = if gm1 < rows_u {
            let sw = scales[gm1 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d2 = if gm2 < rows_u {
            let sw = scales[gm2 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d3 = if gm3 < rows_u {
            let sw = scales[gm3 * spr_u + s_col];
            select(hi_scale, unpack_f16_hi(sw), unpack_f16_lo(sw))
        } else {
            0.0f32
        };
        let d_vec = pack_f32_vec4(d0, d1, d2, d3);

        if weight_kind == 1u32 {
            let q_off = blk * 8usize + kq;
            let q0 = if gm0 < rows_u {
                w_or_qs[gm0 * words_per_row + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                w_or_qs[gm1 * words_per_row + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                w_or_qs[gm2 * words_per_row + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                w_or_qs[gm3 * words_per_row + q_off]
            } else {
                0u32
            };
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let vq = pack_f32_vec4(
                    sign_extend_i8(q0 >> sh),
                    sign_extend_i8(q1 >> sh),
                    sign_extend_i8(q2 >> sh),
                    sign_extend_i8(q3 >> sh),
                );
                buf_w[(k_base + byte_i) * 16usize + mg] = vq * d_vec;
            }
        } else {
            let q_off = blk * 4usize + (kq % 4usize);
            let nib_shift = if kq >= 4usize { 4u32 } else { 0u32 };
            let q0 = if gm0 < rows_u {
                w_or_qs[gm0 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                w_or_qs[gm1 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                w_or_qs[gm2 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                w_or_qs[gm3 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32 + nib_shift;
                let v = pack_f32_vec4(
                    u4_to_f32_signed_magic((q0 >> sh) & 0x0Fu32),
                    u4_to_f32_signed_magic((q1 >> sh) & 0x0Fu32),
                    u4_to_f32_signed_magic((q2 >> sh) & 0x0Fu32),
                    u4_to_f32_signed_magic((q3 >> sh) & 0x0Fu32),
                );
                buf_w[(k_base + byte_i) * 16usize + mg] = v * d_vec;
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_col4(
    out: &mut [f32],
    gb: usize,
    gm_base: usize,
    batch_u: usize,
    rows_u: usize,
    c: Vector<f32, Const<4>>,
) {
    if gb < batch_u {
        let row_off = gb * rows_u + gm_base;
        #[unroll]
        for cr in 0..4usize {
            if gm_base + cr < rows_u {
                out[row_off + cr] = c.extract(cr);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_tile_64x64(
    out: &mut [f32],
    gb_base: usize,
    gm_base: usize,
    batch_u: usize,
    rows_u: usize,
    c0: Vector<f32, Const<4>>,
    c1: Vector<f32, Const<4>>,
    c2: Vector<f32, Const<4>>,
    c3: Vector<f32, Const<4>>,
    c4: Vector<f32, Const<4>>,
    c5: Vector<f32, Const<4>>,
    c6: Vector<f32, Const<4>>,
    c7: Vector<f32, Const<4>>,
) {
    store_col4(out, gb_base, gm_base, batch_u, rows_u, c0);
    store_col4(out, gb_base + 1usize, gm_base, batch_u, rows_u, c1);
    store_col4(out, gb_base + 2usize, gm_base, batch_u, rows_u, c2);
    store_col4(out, gb_base + 3usize, gm_base, batch_u, rows_u, c3);
    store_col4(out, gb_base + 4usize, gm_base, batch_u, rows_u, c4);
    store_col4(out, gb_base + 5usize, gm_base, batch_u, rows_u, c5);
    store_col4(out, gb_base + 6usize, gm_base, batch_u, rows_u, c6);
    store_col4(out, gb_base + 7usize, gm_base, batch_u, rows_u, c7);
}

#[cube]
fn pack_f16_vec4(a: f16, b: f16, c: f16, d: f16) -> Vector<f16, Const<4>> {
    let mut v = Vector::<f16, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_col4_f32(
    out: &mut [f32],
    gb: usize,
    gm_base: usize,
    batch_u: usize,
    rows_u: usize,
    c: Vector<f32, Const<4>>,
) {
    if gb < batch_u {
        let row_off = gb * rows_u + gm_base;
        #[unroll]
        for cr in 0..4usize {
            if gm_base + cr < rows_u {
                out[row_off + cr] = c.extract(cr);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_tile_64x64_f32(
    out: &mut [f32],
    gb_base: usize,
    gm_base: usize,
    batch_u: usize,
    rows_u: usize,
    c0: Vector<f32, Const<4>>,
    c1: Vector<f32, Const<4>>,
    c2: Vector<f32, Const<4>>,
    c3: Vector<f32, Const<4>>,
    c4: Vector<f32, Const<4>>,
    c5: Vector<f32, Const<4>>,
    c6: Vector<f32, Const<4>>,
    c7: Vector<f32, Const<4>>,
) {
    store_col4_f32(out, gb_base, gm_base, batch_u, rows_u, c0);
    store_col4_f32(out, gb_base + 1usize, gm_base, batch_u, rows_u, c1);
    store_col4_f32(out, gb_base + 2usize, gm_base, batch_u, rows_u, c2);
    store_col4_f32(out, gb_base + 3usize, gm_base, batch_u, rows_u, c3);
    store_col4_f32(out, gb_base + 4usize, gm_base, batch_u, rows_u, c4);
    store_col4_f32(out, gb_base + 5usize, gm_base, batch_u, rows_u, c5);
    store_col4_f32(out, gb_base + 6usize, gm_base, batch_u, rows_u, c6);
    store_col4_f32(out, gb_base + 7usize, gm_base, batch_u, rows_u, c7);
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_x_tile_64x32_f16(
    x: &[Vector<f32, Const<4>>],
    buf_x: &mut Shared<[Vector<f16, Const<4>>]>,
    blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    tid: usize,
) {
    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gb0 = b_base + mg * 4usize;
    let gb1 = gb0 + 1usize;
    let gb2 = gb0 + 2usize;
    let gb3 = gb0 + 3usize;
    let kv_base = blk * 8usize + kc * 2usize;
    let sh_k_base = kc * 8usize;

    #[unroll]
    for sub in 0..2usize {
        let kv = kv_base + sub;
        let x0 = if gb0 < batch_u {
            x[gb0 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };
        let x1 = if gb1 < batch_u {
            x[gb1 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };
        let x2 = if gb2 < batch_u {
            x[gb2 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };
        let x3 = if gb3 < batch_u {
            x[gb3 * vec4_cols + kv]
        } else {
            Vector::new(0.0f32)
        };

        #[unroll]
        for j in 0..4usize {
            let kk = sh_k_base + sub * 4usize + j;
            buf_x[kk * 16usize + mg] = pack_f16_vec4(
                f16::cast_from(x0.extract(j)),
                f16::cast_from(x1.extract(j)),
                f16::cast_from(x2.extract(j)),
                f16::cast_from(x3.extract(j)),
            );
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_col4_f16(
    out: &mut [f32],
    gb: usize,
    gm_base: usize,
    batch_u: usize,
    rows_u: usize,
    c: Vector<f16, Const<4>>,
) {
    if gb < batch_u {
        let row_off = gb * rows_u + gm_base;
        #[unroll]
        for cr in 0..4usize {
            if gm_base + cr < rows_u {
                out[row_off + cr] = f32::cast_from(c.extract(cr));
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_tile_64x64_f16(
    out: &mut [f32],
    gb_base: usize,
    gm_base: usize,
    batch_u: usize,
    rows_u: usize,
    c0: Vector<f16, Const<4>>,
    c1: Vector<f16, Const<4>>,
    c2: Vector<f16, Const<4>>,
    c3: Vector<f16, Const<4>>,
    c4: Vector<f16, Const<4>>,
    c5: Vector<f16, Const<4>>,
    c6: Vector<f16, Const<4>>,
    c7: Vector<f16, Const<4>>,
) {
    store_col4_f16(out, gb_base, gm_base, batch_u, rows_u, c0);
    store_col4_f16(out, gb_base + 1usize, gm_base, batch_u, rows_u, c1);
    store_col4_f16(out, gb_base + 2usize, gm_base, batch_u, rows_u, c2);
    store_col4_f16(out, gb_base + 3usize, gm_base, batch_u, rows_u, c3);
    store_col4_f16(out, gb_base + 4usize, gm_base, batch_u, rows_u, c4);
    store_col4_f16(out, gb_base + 5usize, gm_base, batch_u, rows_u, c5);
    store_col4_f16(out, gb_base + 6usize, gm_base, batch_u, rows_u, c6);
    store_col4_f16(out, gb_base + 7usize, gm_base, batch_u, rows_u, c7);
}

/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `Q4_0 SoA` (`is_q4=true`) and `Q8_0 SoA` (`is_q4=false`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_64x64_q_f16_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] is_q4: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;
    let eight_v = Vector::<f16, Const<4>>::new(f16::new(8.0f32));
    let zero_h = f16::new(0.0f32);
    let h256 = f16::new(256.0f32);

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);

        let d0 = if gm0 < rows_u {
            scales[gm0 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d1 = if gm1 < rows_u {
            scales[gm1 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d2 = if gm2 < rows_u {
            scales[gm2 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d3 = if gm3 < rows_u {
            scales[gm3 * spr_f16 + blk]
        } else {
            zero_h
        };
        let d_vec = pack_f16_vec4(d0, d1, d2, d3);

        if is_q4 {
            let q_off = blk * 4usize + kc;
            let q0 = if gm0 < rows_u {
                qs[gm0 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                qs[gm1 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                qs[gm2 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                qs[gm3 * blocks_per_row * 4usize + q_off]
            } else {
                0u32
            };
            let k_lo_base = kc * 4usize;

            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let b0 = (q0 >> sh) & 0xFFu32;
                let b1 = (q1 >> sh) & 0xFFu32;
                let b2 = (q2 >> sh) & 0xFFu32;
                let b3 = (q3 >> sh) & 0xFFu32;
                let v_lo = pack_f16_vec4(
                    f16::cast_from(b0 & 0x0Fu32),
                    f16::cast_from(b1 & 0x0Fu32),
                    f16::cast_from(b2 & 0x0Fu32),
                    f16::cast_from(b3 & 0x0Fu32),
                );
                let v_hi = pack_f16_vec4(
                    f16::cast_from(b0 >> 4u32),
                    f16::cast_from(b1 >> 4u32),
                    f16::cast_from(b2 >> 4u32),
                    f16::cast_from(b3 >> 4u32),
                );
                let k_lo = k_lo_base + byte_i;
                buf_w[k_lo * 16usize + mg] = (v_lo - eight_v) * d_vec;
                buf_w[(k_lo + 16usize) * 16usize + mg] = (v_hi - eight_v) * d_vec;
            }
        } else {
            let k_base = kc * 8usize;
            #[unroll]
            for sub in 0..2usize {
                let q_off = blk * 8usize + kc * 2usize + sub;
                let q0 = if gm0 < rows_u {
                    qs[gm0 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q1 = if gm1 < rows_u {
                    qs[gm1 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q2 = if gm2 < rows_u {
                    qs[gm2 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q3 = if gm3 < rows_u {
                    qs[gm3 * qs_stride + q_off]
                } else {
                    0u32
                };
                #[unroll]
                for byte_i in 0..4usize {
                    let sh = (byte_i * 8usize) as u32;
                    let b0 = (q0 >> sh) & 0xFFu32;
                    let b1 = (q1 >> sh) & 0xFFu32;
                    let b2 = (q2 >> sh) & 0xFFu32;
                    let b3 = (q3 >> sh) & 0xFFu32;
                    let vq = pack_f16_vec4(
                        select(b0 >= 128u32, f16::cast_from(b0) - h256, f16::cast_from(b0)),
                        select(b1 >= 128u32, f16::cast_from(b1) - h256, f16::cast_from(b1)),
                        select(b2 >= 128u32, f16::cast_from(b2) - h256, f16::cast_from(b2)),
                        select(b3 >= 128u32, f16::cast_from(b3) - h256, f16::cast_from(b3)),
                    );
                    buf_w[(k_base + sub * 4usize + byte_i) * 16usize + mg] = vq * d_vec;
                }
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let w0 = unpack_f16_vec4(buf_w[kk * 16usize + mg0]);
                let w1 = unpack_f16_vec4(buf_w[kk * 16usize + mg1]);
                let x0 = unpack_f16_vec4(buf_x[kk * 16usize + bg0]);
                let x1 = unpack_f16_vec4(buf_x[kk * 16usize + bg1]);

                let xv0 = Vector::new(x0.extract(0usize));
                let xv1 = Vector::new(x0.extract(1usize));
                let xv2 = Vector::new(x0.extract(2usize));
                let xv3 = Vector::new(x0.extract(3usize));
                let xv4 = Vector::new(x1.extract(0usize));
                let xv5 = Vector::new(x1.extract(1usize));
                let xv6 = Vector::new(x1.extract(2usize));
                let xv7 = Vector::new(x1.extract(3usize));

                c00 = fma(w0, xv0, c00);
                c01 = fma(w0, xv1, c01);
                c02 = fma(w0, xv2, c02);
                c03 = fma(w0, xv3, c03);
                c04 = fma(w0, xv4, c04);
                c05 = fma(w0, xv5, c05);
                c06 = fma(w0, xv6, c06);
                c07 = fma(w0, xv7, c07);

                c10 = fma(w1, xv0, c10);
                c11 = fma(w1, xv1, c11);
                c12 = fma(w1, xv2, c12);
                c13 = fma(w1, xv3, c13);
                c14 = fma(w1, xv4, c14);
                c15 = fma(w1, xv5, c15);
                c16 = fma(w1, xv6, c16);
                c17 = fma(w1, xv7, c17);
            }
            k += 4usize;
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    let b_out1 = b_base + bg1 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
    let _ = b_out1;
}

#[cube]
fn unpack_f16_vec4(v: Vector<f16, Const<4>>) -> Vector<f32, Const<4>> {
    let mut out = Vector::<f32, Const<4>>::empty();
    out.insert(0usize, f32::cast_from(v.extract(0usize)));
    out.insert(1usize, f32::cast_from(v.extract(1usize)));
    out.insert(2usize, f32::cast_from(v.extract(2usize)));
    out.insert(3usize, f32::cast_from(v.extract(3usize)));
    out
}

/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `Q4_K SoA` with FP32 accumulators.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_64x64_q4k_f16_kernel(
    qs: &[u32],
    scales_mins: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let sb_per_row = cols_u / 256usize;
    let blocks_per_row = cols_u / 32usize;
    let qs_stride = sb_per_row * 32usize;
    let spr_f16 = sb_per_row * 16usize;
    let vec4_cols = cols_u / 4usize;

    let mut buf_w = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;
    let zero_h = f16::new(0.0f32);
    let k_base = kc * 8usize;

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);

        let sb = blk / 8usize;
        let kt = blk % 8usize;
        let chunk = kt / 2usize;
        let use_hi = (kt % 2usize) != 0usize;
        let sm_off = blk * 2usize;

        let d0 = if gm0 < rows_u {
            scales_mins[gm0 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m0 = if gm0 < rows_u {
            scales_mins[gm0 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d1 = if gm1 < rows_u {
            scales_mins[gm1 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m1 = if gm1 < rows_u {
            scales_mins[gm1 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d2 = if gm2 < rows_u {
            scales_mins[gm2 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m2 = if gm2 < rows_u {
            scales_mins[gm2 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d3 = if gm3 < rows_u {
            scales_mins[gm3 * spr_f16 + sm_off]
        } else {
            zero_h
        };
        let m3 = if gm3 < rows_u {
            scales_mins[gm3 * spr_f16 + sm_off + 1usize]
        } else {
            zero_h
        };
        let d_vec = pack_f16_vec4(d0, d1, d2, d3);
        let m_vec = pack_f16_vec4(m0, m1, m2, m3);

        #[unroll]
        for sub in 0..2usize {
            let q_off = sb * 32usize + chunk * 8usize + kc * 2usize + sub;
            let q0 = if gm0 < rows_u {
                qs[gm0 * qs_stride + q_off]
            } else {
                0u32
            };
            let q1 = if gm1 < rows_u {
                qs[gm1 * qs_stride + q_off]
            } else {
                0u32
            };
            let q2 = if gm2 < rows_u {
                qs[gm2 * qs_stride + q_off]
            } else {
                0u32
            };
            let q3 = if gm3 < rows_u {
                qs[gm3 * qs_stride + q_off]
            } else {
                0u32
            };
            #[unroll]
            for byte_i in 0..4usize {
                let sh = (byte_i * 8usize) as u32;
                let b0 = (q0 >> sh) & 0xFFu32;
                let b1 = (q1 >> sh) & 0xFFu32;
                let b2 = (q2 >> sh) & 0xFFu32;
                let b3 = (q3 >> sh) & 0xFFu32;
                let n0 = select(use_hi, b0 >> 4u32, b0 & 0x0Fu32);
                let n1 = select(use_hi, b1 >> 4u32, b1 & 0x0Fu32);
                let n2 = select(use_hi, b2 >> 4u32, b2 & 0x0Fu32);
                let n3 = select(use_hi, b3 >> 4u32, b3 & 0x0Fu32);
                let vq = pack_f16_vec4(
                    f16::cast_from(n0),
                    f16::cast_from(n1),
                    f16::cast_from(n2),
                    f16::cast_from(n3),
                );
                buf_w[(k_base + sub * 4usize + byte_i) * 16usize + mg] = vq * d_vec - m_vec;
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let w0 = unpack_f16_vec4(buf_w[kk * 16usize + mg0]);
                let w1 = unpack_f16_vec4(buf_w[kk * 16usize + mg1]);
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];

                let xv0 = Vector::new(f32::cast_from(x0.extract(0usize)));
                let xv1 = Vector::new(f32::cast_from(x0.extract(1usize)));
                let xv2 = Vector::new(f32::cast_from(x0.extract(2usize)));
                let xv3 = Vector::new(f32::cast_from(x0.extract(3usize)));
                let xv4 = Vector::new(f32::cast_from(x1.extract(0usize)));
                let xv5 = Vector::new(f32::cast_from(x1.extract(1usize)));
                let xv6 = Vector::new(f32::cast_from(x1.extract(2usize)));
                let xv7 = Vector::new(f32::cast_from(x1.extract(3usize)));

                c00 = fma(w0, xv0, c00);
                c01 = fma(w0, xv1, c01);
                c02 = fma(w0, xv2, c02);
                c03 = fma(w0, xv3, c03);
                c04 = fma(w0, xv4, c04);
                c05 = fma(w0, xv5, c05);
                c06 = fma(w0, xv6, c06);
                c07 = fma(w0, xv7, c07);

                c10 = fma(w1, xv0, c10);
                c11 = fma(w1, xv1, c11);
                c12 = fma(w1, xv2, c12);
                c13 = fma(w1, xv3, c13);
                c14 = fma(w1, xv4, c14);
                c15 = fma(w1, xv5, c15);
                c16 = fma(w1, xv6, c16);
                c17 = fma(w1, xv7, c17);
            }
            k += 4usize;
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    let b_out1 = b_base + bg1 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
    let _ = b_out1;
}

/// Single-wave (`CubeDim = 64`) native `f16` `64x64x32` (`TM=8, TN=8`) GEMM for `F16Packed`.
#[cube(launch_unchecked)]
fn gemm_64x64_f16_packed_kernel(
    w: &[Vector<f16, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f16, Const<4>>]>::new_slice(512usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let sh_k_base = kc * 8usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let zero_wv = Vector::<f16, Const<4>>::new(f16::new(0.0f32));

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f16(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);
        let kv_base = blk * 8usize + kc * 2usize;
        #[unroll]
        for sub in 0..2usize {
            let kv = kv_base + sub;
            let w0 = if gm0 < rows_u {
                w[gm0 * vec4_cols + kv]
            } else {
                zero_wv
            };
            let w1 = if gm1 < rows_u {
                w[gm1 * vec4_cols + kv]
            } else {
                zero_wv
            };
            let w2 = if gm2 < rows_u {
                w[gm2 * vec4_cols + kv]
            } else {
                zero_wv
            };
            let w3 = if gm3 < rows_u {
                w[gm3 * vec4_cols + kv]
            } else {
                zero_wv
            };
            #[unroll]
            for j in 0..4usize {
                let kk = sh_k_base + sub * 4usize + j;
                buf_w[kk * 16usize + mg] =
                    pack_f16_vec4(w0.extract(j), w1.extract(j), w2.extract(j), w3.extract(j));
            }
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let w0 = unpack_f16_vec4(buf_w[kk * 16usize + mg0]);
                let w1 = unpack_f16_vec4(buf_w[kk * 16usize + mg1]);
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg0 + 1usize];

                let xv0 = Vector::new(f32::cast_from(x0.extract(0usize)));
                let xv1 = Vector::new(f32::cast_from(x0.extract(1usize)));
                let xv2 = Vector::new(f32::cast_from(x0.extract(2usize)));
                let xv3 = Vector::new(f32::cast_from(x0.extract(3usize)));
                let xv4 = Vector::new(f32::cast_from(x1.extract(0usize)));
                let xv5 = Vector::new(f32::cast_from(x1.extract(1usize)));
                let xv6 = Vector::new(f32::cast_from(x1.extract(2usize)));
                let xv7 = Vector::new(f32::cast_from(x1.extract(3usize)));

                c00 = fma(w0, xv0, c00);
                c01 = fma(w0, xv1, c01);
                c02 = fma(w0, xv2, c02);
                c03 = fma(w0, xv3, c03);
                c04 = fma(w0, xv4, c04);
                c05 = fma(w0, xv5, c05);
                c06 = fma(w0, xv6, c06);
                c07 = fma(w0, xv7, c07);

                c10 = fma(w1, xv0, c10);
                c11 = fma(w1, xv1, c11);
                c12 = fma(w1, xv2, c12);
                c13 = fma(w1, xv3, c13);
                c14 = fma(w1, xv4, c14);
                c15 = fma(w1, xv5, c15);
                c16 = fma(w1, xv6, c16);
                c17 = fma(w1, xv7, c17);
            }
            k += 4usize;
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
}

const BLK_M: usize = 32;
const BLK_N: usize = 32;
const BLK_K: usize = 32;
const BLK_STRIDE: usize = 33;

/// Shared-memory tiled F32 prefill GEMM: `out[b, m] = sum_k x[b, k] * w[m, k]`.
#[cube(launch_unchecked)]
fn gemm_f32_kernel(w: &[f32], x: &[f32], out: &mut [f32], batch: u32, rows: u32, cols: u32) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let b = (CUBE_POS_Y as usize) * TILE_M + ly;
    let m = (CUBE_POS_X as usize) * TILE_N + lx;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut tile_x = Shared::<[f32]>::new_slice(TILE_M * TILE_K);
    let mut tile_w = Shared::<[f32]>::new_slice(TILE_N * TILE_K);

    let mut acc = 0.0f32;
    let n_tiles = cols_u.div_ceil(TILE_K);
    for t in 0..n_tiles {
        let k_x = t * TILE_K + lx;
        let k_w = t * TILE_K + ly;
        tile_x[ly * TILE_K + lx] = if b < batch_u && k_x < cols_u {
            x[b * cols_u + k_x]
        } else {
            0.0f32
        };
        tile_w[lx * TILE_K + ly] = if m < rows_u && k_w < cols_u {
            w[m * cols_u + k_w]
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for k in 0..TILE_K {
            acc += tile_x[ly * TILE_K + k] * tile_w[lx * TILE_K + k];
        }
        sync_cube();
    }

    if b < batch_u && m < rows_u {
        out[b * rows_u + m] = acc;
    }
}

/// Single-wave (`CubeDim = 64`) vectorized FP32 `64x64x16` (`TM=8, TN=8`) prefill GEMM.
/// Requires `cols % 16 == 0` and 16-byte aligned `w`/`x` buffers.
#[cube(launch_unchecked)]
fn gemm_64x64_f32_vec4_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let n_k_blks = cols_u / 16usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(256usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(256usize);

    let mut c00 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c01 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c02 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c03 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c04 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c05 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c06 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c07 = Vector::<f32, Const<4>>::new(0.0f32);

    let mut c10 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c11 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c12 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c13 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c14 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c15 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c16 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c17 = Vector::<f32, Const<4>>::new(0.0f32);

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let gb0 = b_base + mg * 4usize;
    let gb1 = gb0 + 1usize;
    let gb2 = gb0 + 2usize;
    let gb3 = gb0 + 3usize;
    let sh_k_base = kc * 4usize;

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let mg0 = th_r * 2usize;
    let mg1 = mg0 + 1usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;
    let zero_v = Vector::<f32, Const<4>>::new(0.0f32);

    for blk in 0..n_k_blks {
        let kv = blk * 4usize + kc;
        let x0 = if gb0 < batch_u {
            x[gb0 * vec4_cols + kv]
        } else {
            zero_v
        };
        let x1 = if gb1 < batch_u {
            x[gb1 * vec4_cols + kv]
        } else {
            zero_v
        };
        let x2 = if gb2 < batch_u {
            x[gb2 * vec4_cols + kv]
        } else {
            zero_v
        };
        let x3 = if gb3 < batch_u {
            x[gb3 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w0 = if gm0 < rows_u {
            w[gm0 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w1 = if gm1 < rows_u {
            w[gm1 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w2 = if gm2 < rows_u {
            w[gm2 * vec4_cols + kv]
        } else {
            zero_v
        };
        let w3 = if gm3 < rows_u {
            w[gm3 * vec4_cols + kv]
        } else {
            zero_v
        };
        #[unroll]
        for j in 0..4usize {
            let kk = sh_k_base + j;
            buf_x[kk * 16usize + mg] =
                pack_f32_vec4(x0.extract(j), x1.extract(j), x2.extract(j), x3.extract(j));
            buf_w[kk * 16usize + mg] =
                pack_f32_vec4(w0.extract(j), w1.extract(j), w2.extract(j), w3.extract(j));
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let tw0 = buf_w[kk * 16usize + mg0];
            let tw1 = buf_w[kk * 16usize + mg1];
            let tx0 = buf_x[kk * 16usize + bg0];
            let tx1 = buf_x[kk * 16usize + bg1];

            let xv0 = Vector::new(tx0.extract(0usize));
            let xv1 = Vector::new(tx0.extract(1usize));
            let xv2 = Vector::new(tx0.extract(2usize));
            let xv3 = Vector::new(tx0.extract(3usize));
            let xv4 = Vector::new(tx1.extract(0usize));
            let xv5 = Vector::new(tx1.extract(1usize));
            let xv6 = Vector::new(tx1.extract(2usize));
            let xv7 = Vector::new(tx1.extract(3usize));

            c00 = fma(tw0, xv0, c00);
            c01 = fma(tw0, xv1, c01);
            c02 = fma(tw0, xv2, c02);
            c03 = fma(tw0, xv3, c03);
            c04 = fma(tw0, xv4, c04);
            c05 = fma(tw0, xv5, c05);
            c06 = fma(tw0, xv6, c06);
            c07 = fma(tw0, xv7, c07);

            c10 = fma(tw1, xv0, c10);
            c11 = fma(tw1, xv1, c11);
            c12 = fma(tw1, xv2, c12);
            c13 = fma(tw1, xv3, c13);
            c14 = fma(tw1, xv4, c14);
            c15 = fma(tw1, xv5, c15);
            c16 = fma(tw1, xv6, c16);
            c17 = fma(tw1, xv7, c17);
        }
        sync_cube();
    }

    let m_out0 = m_base + mg0 * 4usize;
    let m_out1 = m_base + mg1 * 4usize;
    let b_out0 = b_base + bg0 * 4usize;
    store_tile_64x64_f32(
        out, b_out0, m_out0, batch_u, rows_u, c00, c01, c02, c03, c04, c05, c06, c07,
    );
    store_tile_64x64_f32(
        out, b_out0, m_out1, batch_u, rows_u, c10, c11, c12, c13, c14, c15, c16, c17,
    );
}

/// Single-wave (`CubeDim = 64`) vectorized FP32 `32x32x16` (`TM=4, TN=4`, 4 KiB LDS) prefill GEMM
/// for high CU occupancy on medium-N projections (e.g. MoE router `[256, 2048]`).
#[cube(launch_unchecked)]
fn gemm_32x32_f32_vec4_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 32usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let n_k_blks = cols_u / 16usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(128usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(128usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);

    let is_x = tid >= 32usize;
    let tg = (tid % 32usize) / 4usize;
    let kc = tid % 4usize;
    let sh_k_base = kc * 4usize;
    let row_base = select(is_x, b_base, m_base) + tg * 4usize;
    let row_limit = select(is_x, batch_u, rows_u);

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let zero_v = Vector::<f32, Const<4>>::new(0.0f32);

    for blk in 0..n_k_blks {
        let kv = blk * 4usize + kc;
        let r0 = row_base;
        let r1 = r0 + 1usize;
        let r2 = r0 + 2usize;
        let r3 = r0 + 3usize;
        let v0 = if r0 < row_limit {
            if is_x {
                x[r0 * vec4_cols + kv]
            } else {
                w[r0 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        let v1 = if r1 < row_limit {
            if is_x {
                x[r1 * vec4_cols + kv]
            } else {
                w[r1 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        let v2 = if r2 < row_limit {
            if is_x {
                x[r2 * vec4_cols + kv]
            } else {
                w[r2 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        let v3 = if r3 < row_limit {
            if is_x {
                x[r3 * vec4_cols + kv]
            } else {
                w[r3 * vec4_cols + kv]
            }
        } else {
            zero_v
        };
        #[unroll]
        for j in 0..4usize {
            let kk = sh_k_base + j;
            let packed = pack_f32_vec4(v0.extract(j), v1.extract(j), v2.extract(j), v3.extract(j));
            if is_x {
                buf_x[kk * 8usize + tg] = packed;
            } else {
                buf_w[kk * 8usize + tg] = packed;
            }
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let tw = buf_w[kk * 8usize + th_r];
            let tx = buf_x[kk * 8usize + th_c];
            c0 = fma(tw, Vector::new(tx.extract(0usize)), c0);
            c1 = fma(tw, Vector::new(tx.extract(1usize)), c1);
            c2 = fma(tw, Vector::new(tx.extract(2usize)), c2);
            c3 = fma(tw, Vector::new(tx.extract(3usize)), c3);
        }
        sync_cube();
    }

    let gm = m_base + th_r * 4usize;
    let gb = b_base + th_c * 4usize;
    store_col4_f32(out, gb, gm, batch_u, rows_u, c0);
    store_col4_f32(out, gb + 1usize, gm, batch_u, rows_u, c1);
    store_col4_f32(out, gb + 2usize, gm, batch_u, rows_u, c2);
    store_col4_f32(out, gb + 3usize, gm, batch_u, rows_u, c3);
}

/// Shared-memory tiled F16 prefill GEMM (`w_packed` packs 2 f16 weights per `u32`).
#[cube(launch_unchecked)]
fn gemm_f16_packed_kernel(
    w_packed: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let b = (CUBE_POS_Y as usize) * TILE_M + ly;
    let m = (CUBE_POS_X as usize) * TILE_N + lx;
    let cols_u = cols as usize;
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut tile_x = Shared::<[f32]>::new_slice(TILE_M * TILE_K);
    let mut tile_w = Shared::<[f32]>::new_slice(TILE_N * TILE_K);

    let mut acc = 0.0f32;
    let n_tiles = cols_u.div_ceil(TILE_K);
    for t in 0..n_tiles {
        let k_x = t * TILE_K + lx;
        let k_w = t * TILE_K + ly;
        tile_x[ly * TILE_K + lx] = if b < batch_u && k_x < cols_u {
            x[b * cols_u + k_x]
        } else {
            0.0f32
        };
        tile_w[lx * TILE_K + ly] = if m < rows_u && k_w < cols_u {
            let word = w_packed[m * words_per_row + k_w / 2usize];
            select(
                (k_w % 2usize) == 0usize,
                unpack_f16_lo(word),
                unpack_f16_hi(word),
            )
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for k in 0..TILE_K {
            acc += tile_x[ly * TILE_K + k] * tile_w[lx * TILE_K + k];
        }
        sync_cube();
    }

    if b < batch_u && m < rows_u {
        out[b * rows_u + m] = acc;
    }
}

/// Shared-memory tiled BF16 prefill GEMM fallback when `cols` is not a multiple of 32.
#[cube(launch_unchecked)]
fn gemm_bf16_packed_kernel(
    w_packed: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let b = (CUBE_POS_Y as usize) * TILE_M + ly;
    let m = (CUBE_POS_X as usize) * TILE_N + lx;
    let cols_u = cols as usize;
    let words_per_row = cols_u / 2usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;

    let mut tile_x = Shared::<[f32]>::new_slice(TILE_M * TILE_K);
    let mut tile_w = Shared::<[f32]>::new_slice(TILE_N * TILE_K);

    let mut acc = 0.0f32;
    let n_tiles = cols_u.div_ceil(TILE_K);
    for t in 0..n_tiles {
        let k_x = t * TILE_K + lx;
        let k_w = t * TILE_K + ly;
        tile_x[ly * TILE_K + lx] = if b < batch_u && k_x < cols_u {
            x[b * cols_u + k_x]
        } else {
            0.0f32
        };
        tile_w[lx * TILE_K + ly] = if m < rows_u && k_w < cols_u {
            let word = w_packed[m * words_per_row + k_w / 2usize];
            select(
                (k_w % 2usize) == 0usize,
                crate::fp16_util::unpack_bf16_lo(word),
                crate::fp16_util::unpack_bf16_hi(word),
            )
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for k in 0..TILE_K {
            acc += tile_x[ly * TILE_K + k] * tile_w[lx * TILE_K + k];
        }
        sync_cube();
    }

    if b < batch_u && m < rows_u {
        out[b * rows_u + m] = acc;
    }
}

/// Cooperative 128-thread `64x64x32` (`TM=4, TN=8`, `16 KiB` SMEM, explicit `fma()`)
/// prefill GEMM compiled at comptime for `weight_kind`: `0 = F16Packed`, `1 = Q8_0 SoA`, `2 = Q4_0 SoA`, `3 = BF16Packed`.
/// All 128 threads cooperate on both `W` and `X` tile loads with zero wave divergence.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_64x64_kernel(
    w_or_qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] weight_kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let spr_u = scales_per_row_u32 as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = select(
        weight_kind == 1u32,
        qs_row_stride_u32 as usize,
        cols_u / 2usize,
    );
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    for blk in 0..blocks_per_row {
        if tid < 64usize {
            load_w_tile_vec4_f32(
                w_or_qs,
                scales,
                &mut buf_w,
                blk,
                m_base,
                rows_u,
                words_per_row,
                blocks_per_row,
                spr_u,
                16usize,
                tid,
                weight_kind,
            );
        } else {
            load_x_tile_64x32_f32_vec4(
                x,
                &mut buf_x,
                blk,
                b_base,
                batch_u,
                vec4_cols,
                tid - 64usize,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        m_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}

/// Single-wave (`CubeDim = 64`) `32x64x32` (`TM=4, TN=8`) prefill GEMM with zero cross-wave sync stalls
/// and `12 KiB` LDS (2 waves/SP) for narrow output matrices (`rows <= 1536`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_32x64_kernel(
    w_or_qs: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] weight_kind: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let spr_u = scales_per_row_u32 as usize;
    let vec4_cols = cols_u / 4usize;
    let words_per_row = select(
        weight_kind == 1u32,
        qs_row_stride_u32 as usize,
        cols_u / 2usize,
    );
    let blocks_per_row = cols_u / 32usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(256usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 8usize;
    let th_c = tid / 8usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    for blk in 0..blocks_per_row {
        load_x_tile_64x32_f32_vec4(x, &mut buf_x, blk, b_base, batch_u, vec4_cols, tid);
        if tid < 32usize {
            load_w_tile_vec4_f32(
                w_or_qs,
                scales,
                &mut buf_w,
                blk,
                m_base,
                rows_u,
                words_per_row,
                blocks_per_row,
                spr_u,
                8usize,
                tid,
                weight_kind,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 8usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        m_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}

/// Block-coalesced 32x32x32 register-tiled (`2x2` per thread) UMA-SoA `Q8_0` prefill GEMM.
/// Loads contiguous `x` along K (`32` consecutive `f32`s) and contiguous `qs` words (`8` words/row),
/// decoding `scales` once per 32-element block and reusing each dequantized weight across `32` tokens.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let tid = ly * 16usize + lx;
    let m_base = (CUBE_POS_X as usize) * BLK_N;
    let b_base = (CUBE_POS_Y as usize) * BLK_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut tile_x = Shared::<[f32]>::new_slice(BLK_M * BLK_STRIDE);
    let mut tile_w = Shared::<[f32]>::new_slice(BLK_N * BLK_STRIDE);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;

    let x_row0 = tid / 32usize;
    let x_col = tid % 32usize;
    let w_row = tid / 8usize;
    let w_word = tid % 8usize;
    let gm = m_base + w_row;
    let gm_valid = gm < rows_u;
    let sh_w_base = w_row * BLK_STRIDE + w_word * 4usize;

    for blk in 0..blocks_per_row {
        let k_x = blk * 32usize + x_col;
        #[unroll]
        for r in 0..4usize {
            let xr = x_row0 + r * 8usize;
            let gb = b_base + xr;
            tile_x[xr * BLK_STRIDE + x_col] = if gb < batch_u {
                x[gb * cols_u + k_x]
            } else {
                0.0f32
            };
        }

        if gm_valid {
            let s_word = scales[gm * spr_u + blk / 2usize];
            let d = select(
                (blk % 2usize) == 0usize,
                unpack_f16_lo(s_word),
                unpack_f16_hi(s_word),
            );
            let q_word = qs[gm * qs_stride + blk * 8usize + w_word];
            tile_w[sh_w_base] = d * sign_extend_i8(q_word);
            tile_w[sh_w_base + 1usize] = d * sign_extend_i8(q_word >> 8u32);
            tile_w[sh_w_base + 2usize] = d * sign_extend_i8(q_word >> 16u32);
            tile_w[sh_w_base + 3usize] = d * sign_extend_i8(q_word >> 24u32);
        } else {
            tile_w[sh_w_base] = 0.0f32;
            tile_w[sh_w_base + 1usize] = 0.0f32;
            tile_w[sh_w_base + 2usize] = 0.0f32;
            tile_w[sh_w_base + 3usize] = 0.0f32;
        }
        sync_cube();

        let bx0 = ly * BLK_STRIDE;
        let bx1 = (ly + 16usize) * BLK_STRIDE;
        let bm0 = lx * BLK_STRIDE;
        let bm1 = (lx + 16usize) * BLK_STRIDE;
        let mut k = 0usize;
        while k < BLK_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let xv0 = tile_x[bx0 + kk];
                let xv1 = tile_x[bx1 + kk];
                let wv0 = tile_w[bm0 + kk];
                let wv1 = tile_w[bm1 + kk];
                acc00 += xv0 * wv0;
                acc01 += xv0 * wv1;
                acc10 += xv1 * wv0;
                acc11 += xv1 * wv1;
            }
            k += 4usize;
        }
        sync_cube();
    }

    let b0 = b_base + ly;
    let b1 = b0 + 16usize;
    let m0 = m_base + lx;
    let m1 = m0 + 16usize;
    if b0 < batch_u {
        if m0 < rows_u {
            out[b0 * rows_u + m0] = acc00;
        }
        if m1 < rows_u {
            out[b0 * rows_u + m1] = acc01;
        }
    }
    if b1 < batch_u {
        if m0 < rows_u {
            out[b1 * rows_u + m0] = acc10;
        }
        if m1 < rows_u {
            out[b1 * rows_u + m1] = acc11;
        }
    }
}

/// Block-coalesced 32x32x32 register-tiled (`2x2` per thread) UMA-SoA `Q4_0` prefill GEMM.
/// Loads contiguous `x` along K (`32` consecutive `f32`s) and contiguous `qs` words (`4` words/row),
/// decoding `scales` once per 32-element block and reusing each dequantized weight across `32` tokens.
#[cube(launch_unchecked)]
fn gemm_q4_0_soa_kernel(
    qs: &[u32],
    scales: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let tid = ly * 16usize + lx;
    let m_base = (CUBE_POS_X as usize) * BLK_N;
    let b_base = (CUBE_POS_Y as usize) * BLK_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let spr_u = scales_per_row_u32 as usize;
    let blocks_per_row = cols_u / 32usize;

    let mut tile_x = Shared::<[f32]>::new_slice(BLK_M * BLK_STRIDE);
    let mut tile_w = Shared::<[f32]>::new_slice(BLK_N * BLK_STRIDE);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;

    let x_row0 = tid / 32usize;
    let x_col = tid % 32usize;
    let w_row = tid / 4usize;
    let w_word = tid % 4usize;
    let gm = m_base + w_row;
    let sh_w_base = w_row * BLK_STRIDE + w_word * 4usize;

    for blk in 0..blocks_per_row {
        let k_x = blk * 32usize + x_col;
        #[unroll]
        for r in 0..4usize {
            let xr = x_row0 + r * 8usize;
            let gb = b_base + xr;
            tile_x[xr * BLK_STRIDE + x_col] = if gb < batch_u {
                x[gb * cols_u + k_x]
            } else {
                0.0f32
            };
        }

        if tid < 128usize {
            if gm < rows_u {
                let s_word = scales[gm * spr_u + blk / 2usize];
                let d = select(
                    (blk % 2usize) == 0usize,
                    unpack_f16_lo(s_word),
                    unpack_f16_hi(s_word),
                );
                let q_word = qs[gm * blocks_per_row * 4usize + blk * 4usize + w_word];
                #[unroll]
                for byte_i in 0..4usize {
                    let byte = (q_word >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                    tile_w[sh_w_base + byte_i] = d * (f32::cast_from(byte & 0x0Fu32) - 8.0f32);
                    tile_w[sh_w_base + 16usize + byte_i] =
                        d * (f32::cast_from(byte >> 4u32) - 8.0f32);
                }
            } else {
                #[unroll]
                for byte_i in 0..4usize {
                    tile_w[sh_w_base + byte_i] = 0.0f32;
                    tile_w[sh_w_base + 16usize + byte_i] = 0.0f32;
                }
            }
        }
        sync_cube();

        let bx0 = ly * BLK_STRIDE;
        let bx1 = (ly + 16usize) * BLK_STRIDE;
        let bm0 = lx * BLK_STRIDE;
        let bm1 = (lx + 16usize) * BLK_STRIDE;
        let mut k = 0usize;
        while k < BLK_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let xv0 = tile_x[bx0 + kk];
                let xv1 = tile_x[bx1 + kk];
                let wv0 = tile_w[bm0 + kk];
                let wv1 = tile_w[bm1 + kk];
                acc00 += xv0 * wv0;
                acc01 += xv0 * wv1;
                acc10 += xv1 * wv0;
                acc11 += xv1 * wv1;
            }
            k += 4usize;
        }
        sync_cube();
    }

    let b0 = b_base + ly;
    let b1 = b0 + 16usize;
    let m0 = m_base + lx;
    let m1 = m0 + 16usize;
    if b0 < batch_u {
        if m0 < rows_u {
            out[b0 * rows_u + m0] = acc00;
        }
        if m1 < rows_u {
            out[b0 * rows_u + m1] = acc01;
        }
    }
    if b1 < batch_u {
        if m0 < rows_u {
            out[b1 * rows_u + m0] = acc10;
        }
        if m1 < rows_u {
            out[b1 * rows_u + m1] = acc11;
        }
    }
}

/// Shared-memory tiled UMA-SoA `Q4_K` prefill GEMM: dequantizes each weight tile once
/// and reuses it across `TILE_M=16` prompt tokens in shared memory.
#[cube(launch_unchecked)]
fn gemm_q4k_soa_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let lx = UNIT_POS_X as usize;
    let ly = UNIT_POS_Y as usize;
    let b = (CUBE_POS_Y as usize) * TILE_M + ly;
    let m = (CUBE_POS_X as usize) * TILE_N + lx;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let blocks_per_row = cols_u / 256usize;

    let mut tile_x = Shared::<[f32]>::new_slice(TILE_M * TILE_K);
    let mut tile_w = Shared::<[f32]>::new_slice(TILE_N * TILE_K);

    let mut acc = 0.0f32;
    let n_tiles = cols_u.div_ceil(TILE_K);
    for t in 0..n_tiles {
        let k_x = t * TILE_K + lx;
        let k_w = t * TILE_K + ly;
        tile_x[ly * TILE_K + lx] = if b < batch_u && k_x < cols_u {
            x[b * cols_u + k_x]
        } else {
            0.0f32
        };
        tile_w[lx * TILE_K + ly] = if m < rows_u && k_w < cols_u {
            let blk = k_w / 256usize;
            let in_blk = k_w % 256usize;
            let sub_blk = in_blk / 32usize; // 0..8
            let chunk = sub_blk / 2usize; // 0..4
            let is_hi = sub_blk % 2usize; // 0 => low nibble, 1 => high nibble
            let l = in_blk % 32usize;

            let sm = scales_mins[m * blocks_per_row * 8usize + blk * 8usize + sub_blk];
            let d = unpack_f16_lo(sm);
            let min = unpack_f16_hi(sm);

            let q_byte_idx = chunk * 32usize + l;
            let q_word = qs[m * blocks_per_row * 32usize + blk * 32usize + q_byte_idx / 4usize];
            let byte = (q_word >> (((q_byte_idx % 4usize) * 8usize) as u32)) & 0xFFu32;
            let nib = select(is_hi == 0usize, byte & 0x0Fu32, byte >> 4u32);
            d * f32::cast_from(nib) - min
        } else {
            0.0f32
        };
        sync_cube();

        #[unroll]
        for k in 0..TILE_K {
            acc += tile_x[ly * TILE_K + k] * tile_w[lx * TILE_K + k];
        }
        sync_cube();
    }

    if b < batch_u && m < rows_u {
        out[b * rows_u + m] = acc;
    }
}

fn gemm_grid(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(TILE_N as u32);
    let cy = (batch as u32).div_ceil(TILE_M as u32);
    (
        CubeCount::Static(cx, cy, 1),
        CubeDim::new_2d(TILE_N as u32, TILE_M as u32),
    )
}

fn gemm_grid_32x32(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(BLK_N as u32);
    let cy = (batch as u32).div_ceil(BLK_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_2d(16, 16))
}

fn gemm_grid_64x64(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(BLK64_N as u32);
    let cy = (batch as u32).div_ceil(BLK64_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(128))
}

fn gemm_grid_32x64_wave(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(32u32);
    let cy = (batch as u32).div_ceil(BLK64_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(64))
}

fn gemm_grid_64x64_wave(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(BLK64_N as u32);
    let cy = (batch as u32).div_ceil(BLK64_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(64))
}

fn gemm_grid_32x32_wave(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(32u32);
    let cy = (batch as u32).div_ceil(32u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(64))
}

#[allow(clippy::too_many_arguments)]
fn launch_gemm_f32_tiled(
    dev: &UmaDevice,
    w_or_qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    weight_kind: u32,
) {
    if rows <= 512 {
        let (count, dim) = gemm_grid_32x64_wave(batch, rows);
        unsafe {
            gemm_32x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                w_or_qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                weight_kind,
            );
        }
    } else {
        let count = CubeCount::Static(
            (rows as u32).div_ceil(BLK64_N as u32),
            (batch as u32).div_ceil(BLK64_M as u32),
            1,
        );
        unsafe {
            gemm_64x64_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(128),
                w_or_qs.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                weight_kind,
            );
        }
    }
    dev.record_launch();
}

/// Spill-free single-token **F32** GEMV (`batch == 1`) processing 4 rows/wave with `128-bit` vec4 loads.
#[cube(launch_unchecked)]
fn gemv_f32_row4_vec4_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
) {
    let plane_id = ((CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize))
        / (PLANE_DIM as usize);
    let row0 = plane_id * 4usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let rows_u = rows as usize;
    let vec4_cols = (cols as usize) / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row0 < rows_u {
        let r1 = if row0 + 1usize < rows_u {
            row0 + 1usize
        } else {
            row0
        };
        let r2 = if row0 + 2usize < rows_u {
            row0 + 2usize
        } else {
            row0
        };
        let r3 = if row0 + 3usize < rows_u {
            row0 + 3usize
        } else {
            row0
        };
        let o0 = row0 * vec4_cols;
        let o1 = r1 * vec4_cols;
        let o2 = r2 * vec4_cols;
        let o3 = r3 * vec4_cols;

        let mut v = lane;
        while v < vec4_cols {
            let xv = x[v];
            let xf0 = xv.extract(0usize);
            let xf1 = xv.extract(1usize);
            let xf2 = xv.extract(2usize);
            let xf3 = xv.extract(3usize);

            let wv0 = w[o0 + v];
            acc0 += wv0.extract(0usize) * xf0
                + wv0.extract(1usize) * xf1
                + wv0.extract(2usize) * xf2
                + wv0.extract(3usize) * xf3;

            let wv1 = w[o1 + v];
            acc1 += wv1.extract(0usize) * xf0
                + wv1.extract(1usize) * xf1
                + wv1.extract(2usize) * xf2
                + wv1.extract(3usize) * xf3;

            let wv2 = w[o2 + v];
            acc2 += wv2.extract(0usize) * xf0
                + wv2.extract(1usize) * xf1
                + wv2.extract(2usize) * xf2
                + wv2.extract(3usize) * xf3;

            let wv3 = w[o3 + v];
            acc3 += wv3.extract(0usize) * xf0
                + wv3.extract(1usize) * xf1
                + wv3.extract(2usize) * xf2
                + wv3.extract(3usize) * xf3;

            v += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row0 < rows_u {
        out[row0] = s0;
        if row0 + 1usize < rows_u {
            out[row0 + 1usize] = s1;
        }
        if row0 + 2usize < rows_u {
            out[row0 + 2usize] = s2;
        }
        if row0 + 3usize < rows_u {
            out[row0 + 3usize] = s3;
        }
    }
}

/// High-occupancy `16x16x128` Split-K4 WMMA (`12,544 B` LDS -> 5 WGs/CU) for small-N wide-K `F32` GEMMs
/// (e.g. MoE router `[128, 6144]`).
#[cube(launch_unchecked)]
fn gemm_f32_wmma_tile16_k128_kernel(
    w: &[Vector<f32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let r_base = (CUBE_POS_X as usize) * 16usize;
    let t_base = (CUBE_POS_Y as usize) * 16usize;

    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_k128 = cols_u / 128usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_w = Shared::<[f16]>::new_slice(16usize * 132usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let row_in_pass = tid / 32usize;
    let k_v = tid % 32usize;

    for k128 in 0..n_k128 {
        let k_vec_base = k128 * 32usize + k_v;
        #[unroll]
        for pass in 0..4usize {
            let loc_r = pass * 4usize + row_in_pass;
            let sh_off = loc_r * 132usize + k_v * 4usize;
            let gt = t_base + loc_r;
            if gt < batch_u {
                let xv = x[gt * vec4_cols + k_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_off + c] = f16::cast_from(xv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_x[sh_off + c] = z;
                }
            }
            let gr = r_base + loc_r;
            if gr < rows_u {
                let wv = w[gr * vec4_cols + k_vec_base];
                #[unroll]
                for c in 0..4usize {
                    sh_w[sh_off + c] = f16::cast_from(wv.extract(c));
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..4usize {
                    sh_w[sh_off + c] = z;
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = p * 32usize + k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 132usize), 132u32);
            cmma::load(&mut b_mat, sh_w.slice(k_off, 16usize * 132usize), 132u32);
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if p == 0usize {
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ot = t_base + (idx / 16usize);
            let orow = r_base + (idx % 16usize);
            if ot < batch_u && orow < rows_u {
                out[ot * rows_u + orow] = sh_out[idx]
                    + sh_out[256usize + idx]
                    + sh_out[512usize + idx]
                    + sh_out[768usize + idx];
            }
        }
    }
}

pub fn gemm_f32(
    dev: &UmaDevice,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if batch == 1 && cols.is_multiple_of(4) && w.len.is_multiple_of(4) && x.len.is_multiple_of(4) {
        let pdim = dev.profile.plane_dim.max(32);
        let cube_dim = (pdim * 8) as u32;
        let row_quads = rows.div_ceil(4);
        let wgs = row_quads.div_ceil(8).max(1) as u32;
        unsafe {
            gemv_f32_row4_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(wgs, 1, 1),
                CubeDim::new_1d(cube_dim),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 16
        && rows <= 256
        && cols >= 4096
        && cols.is_multiple_of(128)
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
    {
        let grid_x = rows.div_ceil(16) as u32;
        let grid_y = batch.div_ceil(16) as u32;
        unsafe {
            gemm_f32_wmma_tile16_k128_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_1d(128),
                w.as_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(16)
        && w.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && batch >= 16
        && rows >= 16
    {
        let wgs_64 = batch.div_ceil(64) * rows.div_ceil(64);
        if wgs_64 < 64 {
            let (count, dim) = gemm_grid_32x32_wave(batch, rows);
            unsafe {
                gemm_32x32_f32_vec4_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        } else {
            let (count, dim) = gemm_grid_64x64_wave(batch, rows);
            unsafe {
                gemm_64x64_f32_vec4_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    dim,
                    w.as_vec4_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_f32_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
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

/// Load `64 x 32` `X` tile (`f32 vec4 -> f16`) into `sh_x` (`stride = 40`) using 256 threads.
#[cube]
pub(crate) fn cmma8_load_x_64x32(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[f16]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = f16::cast_from(xv.extract(c) * x_scale);
        }
    }
}

/// Execute `BK=32` (`4 x 8`) step for an `8x8x8` CMMA warp owning a `32 x 16` output subtile (`4 x 2` tiles).
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cmma8_64x64_step_bk32(
    sh_x: &Shared<[f16]>,
    sh_w: &Shared<[f16]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a2 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 8usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 32usize + 8usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a2,
            sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a3,
            sh_x.slice((wm * 32usize + 24usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b0,
            sh_w.slice((wn * 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b1,
            sh_w.slice((wn * 16usize + 8usize) * 40usize + k_off, 2560usize),
            40u32,
        );

        cmma::execute(&a0, &b0, c00, c00);
        cmma::execute(&a1, &b0, c10, c10);
        cmma::execute(&a2, &b0, c20, c20);
        cmma::execute(&a3, &b0, c30, c30);

        cmma::execute(&a0, &b1, c01, c01);
        cmma::execute(&a1, &b1, c11, c11);
        cmma::execute(&a2, &b1, c21, c21);
        cmma::execute(&a3, &b1, c31, c31);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_cmma8_tile_8x8(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let sh_base = p * 64usize;
    cmma::store(
        sh_out.slice_mut(sh_base, sh_base + 64usize),
        c_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let mut idx = lane;
    while idx < 64usize {
        let gm = b_tile + (idx / 8usize);
        let gn = r_tile + (idx % 8usize);
        if gm < batch_u && gn < rows_u {
            out[gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
        }
        idx += 32usize;
    }
    sync_plane();
}

/// Store all 8 `8x8` tiles owned by one warp in a `64x64` (`2x4` warp) CMMA8 workgroup.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_cmma8_64x64_tiles(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    c20: &cmma::Matrix<f32>,
    c21: &cmma::Matrix<f32>,
    c30: &cmma::Matrix<f32>,
    c31: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_warp: usize,
    r_warp: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c01,
        p,
        lane,
        b_warp,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c10,
        p,
        lane,
        b_warp + 8usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c11,
        p,
        lane,
        b_warp + 8usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c20,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c21,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c30,
        p,
        lane,
        b_warp + 24usize,
        r_warp,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_cmma8_tile_8x8(
        sh_out,
        out,
        c31,
        p,
        lane,
        b_warp + 24usize,
        r_warp + 8usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `F16Packed` weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_f16_packed_cmma8_64x64_metal_kernel(
    w: &[Vector<f16, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        #[unroll]
        for sub in 0..2usize {
            let kv = blk * 8usize + w_kc * 2usize + sub;
            let wv = if row_valid {
                w[gr * vec4_cols + kv]
            } else {
                Vector::new(f16::new(0.0f32))
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_w[dst + c] = wv.extract(c);
            }
        }
        sync_cube();
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q8_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_cmma8_64x64_metal_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        #[unroll]
        for sub in 0..2usize {
            let qw = if row_valid {
                qs[gr * qs_stride + blk * 8usize + w_kc * 2usize + sub]
            } else {
                0u32
            };
            let dst = sh_w_off + sub * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let q = sign_extend_i8((qw >> ((byte_i * 8usize) as u32)) & 0xFFu32);
                sh_w[dst + byte_i] = f16::cast_from(q * d);
            }
        }
        sync_cube();
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q4_0` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4_0_cmma8_64x64_metal_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = k_tiles * 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_row = w_r * 40usize + w_kc * 4usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let d = if row_valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        let qw = if row_valid {
            qs[gr * qs_stride + blk * 4usize + w_kc]
        } else {
            0u32
        };
        #[unroll]
        for byte_i in 0..4usize {
            let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
            sh_w[sh_row + byte_i] = f16::cast_from((f32::cast_from(b & 0x0Fu32) - 8.0f32) * d);
            sh_w[sh_row + 16usize + byte_i] =
                f16::cast_from((f32::cast_from(b >> 4u32) - 8.0f32) * d);
        }
        sync_cube();
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q4_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_cmma8_64x64_metal_kernel(
    qs: &[u32],
    scales_mins: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;
    let k_pairs = k_tiles / 2usize;

    for blk_pair in 0..k_pairs {
        let blk_lo = blk_pair * 2usize;
        let blk_hi = blk_lo + 1usize;
        let sb = blk_pair / 4usize;
        let chunk = blk_pair % 4usize;
        let q_base = sb * 32usize + chunk * 8usize + w_kc * 2usize;
        let qw0 = if row_valid {
            qs[gr * qs_stride + q_base]
        } else {
            0u32
        };
        let qw1 = if row_valid {
            qs[gr * qs_stride + q_base + 1usize]
        } else {
            0u32
        };

        let sm_off_lo = blk_lo * 2usize;
        let d_lo = if row_valid {
            f32::cast_from(scales_mins[gr * spr_f16 + sm_off_lo])
        } else {
            0.0f32
        };
        let m_lo = if row_valid {
            f32::cast_from(scales_mins[gr * spr_f16 + sm_off_lo + 1usize])
        } else {
            0.0f32
        };
        let sm_off_hi = blk_hi * 2usize;
        let d_hi = if row_valid {
            f32::cast_from(scales_mins[gr * spr_f16 + sm_off_hi])
        } else {
            0.0f32
        };
        let m_hi = if row_valid {
            f32::cast_from(scales_mins[gr * spr_f16 + sm_off_hi + 1usize])
        } else {
            0.0f32
        };

        // Phase A: low nibbles (`blk_lo`)
        cmma8_load_x_64x32(
            x, &mut sh_x, tid, blk_lo, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize) as u32;
            let nib0 = (qw0 >> sh) & 0x0Fu32;
            let nib1 = (qw1 >> sh) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib0) * d_lo - m_lo);
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(u4_to_f32_unsigned_magic(nib1) * d_lo - m_lo);
        }
        sync_cube();
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();

        // Phase B: high nibbles (`blk_hi`) from already-loaded registers
        cmma8_load_x_64x32(
            x, &mut sh_x, tid, blk_hi, b_base, batch_u, vec4_cols, 1.0f32,
        );
        #[unroll]
        for byte_i in 0..4usize {
            let sh = (byte_i * 8usize + 4usize) as u32;
            let nib0 = (qw0 >> sh) & 0x0Fu32;
            let nib1 = (qw1 >> sh) & 0x0Fu32;
            sh_w[sh_w_off + byte_i] = f16::cast_from(u4_to_f32_unsigned_magic(nib0) * d_hi - m_hi);
            sh_w[sh_w_off + 4usize + byte_i] =
                f16::cast_from(u4_to_f32_unsigned_magic(nib1) * d_hi - m_hi);
        }
        sync_cube();
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

/// Wave32 `64x64x32` Apple CMMA `8x8x8` kernel for `Q6_K` SoA weights.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q6k_cmma8_64x64_metal_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = n_sub / 2usize;
    let ql_stride = n_sub * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_out = Shared::<[f32]>::new_slice(512usize);

    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_r = tid / 4usize;
    let w_kc = tid % 4usize;
    let sub_off = w_kc / 2usize;
    let wi = w_kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
    let gr = r_base + w_r;
    let row_valid = gr < rows_u;
    let sh_w_off = w_r * 40usize + w_kc * 8usize;

    for blk in 0..k_tiles {
        cmma8_load_x_64x32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let sc_w = if row_valid {
            scales[gr * k_tiles + blk]
        } else {
            0u32
        };
        let d = if sub_off == 0usize {
            unpack_f16_lo(sc_w)
        } else {
            unpack_f16_hi(sc_w)
        };
        let s_idx = blk * 2usize + sub_off;
        let qh_w = if row_valid {
            qh[gr * n_sub + s_idx]
        } else {
            0u32
        };
        let ql_w = if row_valid {
            ql[gr * ql_stride + s_idx * 2usize + wi]
        } else {
            0u32
        };
        #[unroll]
        for w_i in 0..8usize {
            let l_sh = (w_i * 4usize) as u32;
            let h_sh = qh_shift_base + (w_i * 2usize) as u32;
            let q = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
            sh_w[sh_w_off + w_i] = f16::cast_from((f32::cast_from(q) - 32.0f32) * d);
        }
        sync_cube();
        cmma8_64x64_step_bk32(
            &sh_x,
            &sh_w,
            &c00,
            &c01,
            &c10,
            &c11,
            &c20,
            &c21,
            &c30,
            &c31,
            p / 4usize,
            p % 4usize,
        );
        sync_cube();
    }
    store_cmma8_64x64_tiles(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        &c20,
        &c21,
        &c30,
        &c31,
        p,
        lane,
        b_base + (p / 4usize) * 32usize,
        r_base + (p % 4usize) * 16usize,
        batch_u,
        rows_u,
        1.0f32,
    );
}

pub fn gemm_f16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 32 * 1024
        && batch >= 16
        && cols.is_multiple_of(64)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f16_packed_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_f16_packed_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && w_packed.len.is_multiple_of(2)
    {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_f16_packed_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                w_packed.as_f16_vec4_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            w_packed,
            w_packed,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 2,
            0,
            0,
        );
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_f16_packed_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

/// Prefill GEMM for `Bf16Packed` weights (`2 bf16` weights packed per `u32`).
pub fn gemm_bf16_packed(
    dev: &UmaDevice,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            w_packed,
            w_packed,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 2,
            0,
            3,
        );
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_bf16_packed_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            w_packed.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[cfg(test)]
pub(crate) fn swizzle_tile_index(bx: usize, by: usize, n_tiles: usize, m_tiles: usize) -> usize {
    if n_tiles >= 8 && m_tiles >= 2 {
        let linear = by * n_tiles + bx;
        let group_tiles = m_tiles * 8;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8;
        let width = (n_tiles - n_start).min(8);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else if n_tiles >= 4 && m_tiles >= 2 {
        let linear = by * n_tiles + bx;
        let group_tiles = m_tiles * 4;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 4;
        let width = (n_tiles - n_start).min(4);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        by * n_tiles + bx
    }
}

#[cube]
pub(crate) fn swizzle_tile_packed() -> usize {
    let n_tiles = CUBE_COUNT_X as usize;
    let m_tiles = CUBE_COUNT_Y as usize;
    if n_tiles >= 8usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 8usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 8usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 8usize, rem_n, 8usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else if n_tiles >= 4usize && m_tiles >= 2usize {
        let linear = (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize);
        let group_tiles = m_tiles * 4usize;
        let group_idx = linear / group_tiles;
        let in_group = linear % group_tiles;
        let n_start = group_idx * 4usize;
        let rem_n = n_tiles - n_start;
        let width = select(rem_n < 4usize, rem_n, 4usize);
        let tm = in_group / width;
        let tn = n_start + (in_group % width);
        tm * n_tiles + tn
    } else {
        (CUBE_POS_Y as usize) * n_tiles + (CUBE_POS_X as usize)
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_wmma_tile_f32(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    out_base: usize,
    inv_x_scale: f32,
) {
    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_plane();
    let sh_base = p * 256usize;
    let plane_dim = PLANE_DIM as usize;
    let mut idx = lane;
    while idx < 256usize {
        let lm = idx / 16usize;
        let ln = idx % 16usize;
        let gm = b_tile + lm;
        let gn = r_tile + ln;
        if gm < batch_u && gn < rows_u {
            out[out_base + gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
        }
        idx += plane_dim;
    }
    sync_plane();
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_wmma_tile_f32_half(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c_mat: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    out_base: usize,
    inv_x_scale: f32,
) {
    // 8 planes share 4 x 256-f32 slots (1024 f32 total) in two 4-plane waves
    // so 64x128 BK=64 stays <= 32 KiB LDS for 2 WGs/CU occupancy.
    #[unroll]
    for phase in 0..2usize {
        let active = (p / 4usize) == phase;
        let sp = p % 4usize;
        if active {
            cmma::store(
                sh_out.slice_mut(sp * 256usize, (sp + 1usize) * 256usize),
                c_mat,
                16u32,
                MatrixLayout::RowMajor,
            );
        }
        sync_cube();
        if active {
            let sh_base = sp * 256usize;
            #[unroll]
            for e in 0..8usize {
                let idx = lane + e * 32usize;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_tile + lm;
                let gn = r_tile + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = sh_out[sh_base + idx] * inv_x_scale;
                }
            }
        }
        sync_cube();
    }
}

#[cube(launch_unchecked)]
fn reduce_gemm_ksplit_kernel(
    partial: &[f32],
    out: &mut [f32],
    total: u32,
    #[comptime] ksplit: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let tot = total as usize;
    if idx < tot {
        let mut sum = 0.0f32;
        #[unroll]
        for k in 0..(ksplit as usize) {
            sum += partial[k * tot + idx];
        }
        out[idx] = sum;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_wmma_bk32_tile<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    tid: usize,
    blk: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let scale_vec = Vector::new(x_scale);
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 8usize + x_kv] * scale_vec
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }

    let w_kv = tid % 2usize;
    let w_r0 = tid / 2usize;
    let gr = r_base + w_r0;
    let d = if gr < rows_u {
        f32::cast_from(scales[gr * spr_f16 + blk])
    } else {
        0.0f32
    };
    let qv = if gr < rows_u {
        qs[gr * vec4_w_stride + blk * 2usize + w_kv]
    } else {
        Vector::new(0u32)
    };
    let sh_off = w_r0 * 40usize + w_kv * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        #[unroll]
        for c in 0..4usize {
            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
            sh_w[sh_off + wi * 4usize + c] = F::cast_from(q_f * d);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_wmma_64x128_bk64_tile<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    tid: usize,
    blk: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    x_scale: f32,
) {
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    let scale_vec = Vector::new(x_scale);
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 16usize + x_kv] * scale_vec
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 72usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }

    let w_kv = tid % 4usize;
    let w_r0 = tid / 4usize;
    let blk2 = blk * 2usize + (w_kv / 2usize);
    #[unroll]
    for pass in 0..2usize {
        let lr = pass * 64usize + w_r0;
        let gr = r_base + lr;
        let d = if gr < rows_u {
            f32::cast_from(scales[gr * spr_f16 + blk2])
        } else {
            0.0f32
        };
        let qv = if gr < rows_u {
            qs[gr * vec4_w_stride + blk * 4usize + w_kv]
        } else {
            Vector::new(0u32)
        };
        let sh_off = lr * 72usize + w_kv * 16usize;
        #[unroll]
        for wi in 0..4usize {
            let qw = qv.extract(wi);
            #[unroll]
            for c in 0..4usize {
                let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                sh_w[sh_off + wi * 4usize + c] = F::cast_from(q_f * d);
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_wmma_128x128_bk32_tile<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    tid: usize,
    blk: usize,
    b_base: usize,
    r_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    x_scale: f32,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    let scale_vec = Vector::new(x_scale);
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + blk * 8usize + x_kv] * scale_vec
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }

    let w_kv = tid % 2usize;
    let w_r0 = tid / 2usize;
    let gr = r_base + w_r0;
    let d = if gr < rows_u {
        f32::cast_from(scales[gr * spr_f16 + blk])
    } else {
        0.0f32
    };
    let qv = if gr < rows_u {
        qs[gr * vec4_w_stride + blk * 2usize + w_kv]
    } else {
        Vector::new(0u32)
    };
    let sh_off = w_r0 * 40usize + w_kv * 16usize;
    #[unroll]
    for wi in 0..4usize {
        let qw = qv.extract(wi);
        #[unroll]
        for c in 0..4usize {
            let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
            sh_w[sh_off + wi * 4usize + c] = F::cast_from(q_f * d);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_run_wave32<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    tid: usize,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    out_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    t_start: usize,
    t_end: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    for blk in t_start..t_end {
        load_wmma_bk32_tile(
            qs,
            scales,
            x,
            sh_x,
            sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32(
        sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_run_wave64<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    sh_w: &mut Shared<[F]>,
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    tid: usize,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    out_base: usize,
    batch_u: usize,
    rows_u: usize,
    vec4_cols: usize,
    vec4_w_stride: usize,
    spr_f16: usize,
    t_start: usize,
    t_end: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    for blk in t_start..t_end {
        load_wmma_bk32_tile(
            qs,
            scales,
            x,
            sh_x,
            sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
    store_wmma_tile_f32(
        sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

/// Coalesced Split-K 64x128x32 Wave32/Wave64 WMMA/CMMA `Q8_0` SoA GEMM (`bf16`/`f16` inputs, `f32` accumulators).
/// Uses 23 KiB LDS (`STRIDE_K = 40`) for 2 WGs/CU occupancy, coprime WG K-stagger, and 16B coalesced global loads.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_64x128_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    if PLANE_DIM == 32u32 {
        wmma_run_wave32(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            &mut sh_out,
            out,
            tid,
            p,
            lane,
            b_base,
            r_base,
            out_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            t_start,
            t_end,
            x_scale,
            inv_x_scale,
        );
    } else {
        wmma_run_wave64(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            &mut sh_out,
            out,
            tid,
            p,
            lane,
            b_base,
            r_base,
            out_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            t_start,
            t_end,
            x_scale,
            inv_x_scale,
        );
    }
}

/// Dedicated Wave32 64x128x32 WMMA/CMMA `Q8_0` SoA GEMM (zero Wave64 branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_64x128_w32_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    wmma_run_wave32(
        qs,
        scales,
        x,
        &mut sh_x,
        &mut sh_w,
        &mut sh_out,
        out,
        tid,
        p,
        lane,
        b_base,
        r_base,
        out_base,
        batch_u,
        rows_u,
        vec4_cols,
        vec4_w_stride,
        spr_f16,
        t_start,
        t_end,
        x_scale,
        inv_x_scale,
    );
}

/// Dedicated Wave32 64x128x64 WMMA/CMMA `Q8_0` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU, halved `sync_cube()` and scale loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_64x128_bk64_w32_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 64usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(4608usize);
    let mut sh_w = Shared::<[F]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    for blk in t_start..t_end {
        load_wmma_64x128_bk64_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 72usize + k_off, 4608usize),
                72u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize) * 72usize + k_off, 9216usize),
                72u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 32usize + 16usize) * 72usize + k_off, 9216usize),
                72u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32_half(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

/// Dedicated Wave32 128x128x32 WMMA/CMMA `Q8_0` SoA GEMM (`28.0 KiB` LDS -> 2 WGs/CU, halves weight reads at `batch >= 65`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_128x128_w32_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(5120usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    for blk in t_start..t_end {
        load_wmma_128x128_bk32_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 64usize;
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

/// Dedicated Wave64 64x128x32 WMMA/CMMA `Q8_0` SoA GEMM (zero Wave32 branch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_64x128_w64_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(2560usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    wmma_run_wave64(
        qs,
        scales,
        x,
        &mut sh_x,
        &mut sh_w,
        &mut sh_out,
        out,
        tid,
        p,
        lane,
        b_base,
        r_base,
        out_base,
        batch_u,
        rows_u,
        vec4_cols,
        vec4_w_stride,
        spr_f16,
        t_start,
        t_end,
        x_scale,
        inv_x_scale,
    );
}

/// Dedicated Wave64 128x128x32 WMMA/CMMA `Q8_0` SoA GEMM (`28.0 KiB` LDS -> 2 WGs/CU, halves weight reads at `batch >= 65`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_128x128_w64_kernel<F: Float>(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;
    let chunk = k_tiles.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles, t_end_raw, k_tiles);
    let out_base = split_id * batch_u * rows_u;

    let mut sh_x = Shared::<[F]>::new_slice(5120usize);
    let mut sh_w = Shared::<[F]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c02 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c03 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c12 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c13 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c20 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c21 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c22 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c23 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c30 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c31 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c32 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c33 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a2 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a3 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    for blk in t_start..t_end {
        load_wmma_128x128_bk32_tile(
            qs,
            scales,
            x,
            &mut sh_x,
            &mut sh_w,
            tid,
            blk,
            b_base,
            r_base,
            batch_u,
            rows_u,
            vec4_cols,
            vec4_w_stride,
            spr_f16,
            x_scale,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a0,
                sh_x.slice((wm * 64usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::load(
                &mut a1,
                sh_x.slice((wm * 64usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::load(
                &mut a2,
                sh_x.slice((wm * 64usize + 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::load(
                &mut a3,
                sh_x.slice((wm * 64usize + 48usize) * 40usize + k_off, 5120usize),
                40u32,
            );

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c00, &c00);
            cmma::execute(&a1, &b_mat, &c10, &c10);
            cmma::execute(&a2, &b_mat, &c20, &c20);
            cmma::execute(&a3, &b_mat, &c30, &c30);

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 16usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c01, &c01);
            cmma::execute(&a1, &b_mat, &c11, &c11);
            cmma::execute(&a2, &b_mat, &c21, &c21);
            cmma::execute(&a3, &b_mat, &c31, &c31);

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 32usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c02, &c02);
            cmma::execute(&a1, &b_mat, &c12, &c12);
            cmma::execute(&a2, &b_mat, &c22, &c22);
            cmma::execute(&a3, &b_mat, &c32, &c32);

            cmma::load(
                &mut b_mat,
                sh_w.slice((wn * 64usize + 48usize) * 40usize + k_off, 5120usize),
                40u32,
            );
            cmma::execute(&a0, &b_mat, &c03, &c03);
            cmma::execute(&a1, &b_mat, &c13, &c13);
            cmma::execute(&a2, &b_mat, &c23, &c23);
            cmma::execute(&a3, &b_mat, &c33, &c33);
        }
        sync_cube();
    }

    let b_warp = b_base + wm * 64usize;
    let r_warp = r_base + wn * 64usize;
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c02,
        p,
        lane,
        b_warp,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c03,
        p,
        lane,
        b_warp,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c12,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c13,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c20,
        p,
        lane,
        b_warp + 32usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c21,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c22,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c23,
        p,
        lane,
        b_warp + 32usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c30,
        p,
        lane,
        b_warp + 48usize,
        r_warp,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c31,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c32,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 32usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c33,
        p,
        lane,
        b_warp + 48usize,
        r_warp + 48usize,
        batch_u,
        rows_u,
        out_base,
        inv_x_scale,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn cmma_i8_body(
    qs: &[u32],
    scales: &[f16],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    sh_xq: &mut Shared<[u32]>,
    sh_wq: &mut Shared<[u32]>,
    sh_xd: &mut Shared<[f32]>,
    sh_wd: &mut Shared<[f32]>,
    sh_c: &mut Shared<[i32]>,
    tid: usize,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    split_id: usize,
    batch_u: usize,
    rows_u: usize,
    cols_u: usize,
    qs_stride: usize,
    spr_f16: usize,
    t_start: usize,
    t_end: usize,
    #[comptime] wn_tiles: usize,
    #[comptime] elems_per_tile: usize,
    #[comptime] p_dim: usize,
) {
    let wn_groups = 8usize / wn_tiles;
    let wm = p / wn_groups;
    let wn = p % wn_groups;
    let b_off = wm * 32usize;
    let r_off = wn * (wn_tiles * 16usize);
    let sh_base = p * 256usize;
    let blocks_per_row = cols_u / 32usize;
    let x_words_per_row = blocks_per_row * 8usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let mut a0_0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1_0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a0_1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1_1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_i32 = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 8usize;
    let w_load = tid % 8usize;

    for blk in t_start..t_end {
        let blk_w = blk * 8usize + w_load;

        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 32usize + r_load;
            let gb = b_base + lr;
            sh_xq[lr * 12usize + w_load] = if gb < batch_u {
                x_qs[gb * x_words_per_row + blk_w]
            } else {
                0u32
            };
        }
        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + r_load;
            let gr = r_base + lr;
            sh_wq[lr * 12usize + w_load] = if gr < rows_u {
                qs[gr * qs_stride + blk_w]
            } else {
                0u32
            };
        }
        if tid < 64usize {
            let gb = b_base + tid;
            sh_xd[tid] = if gb < batch_u {
                x_scales[gb * blocks_per_row + blk]
            } else {
                0.0f32
            };
        }
        if tid < 128usize {
            let gr = r_base + tid;
            sh_wd[tid] = if gr < rows_u {
                f32::cast_from(scales[gr * spr_f16 + blk])
            } else {
                0.0f32
            };
        }
        sync_cube();

        let m0_off = b_off * 12usize;
        let m1_off = (b_off + 16usize) * 12usize;
        cmma::load(&mut a0_0, sh_xq.slice(m0_off, 768usize), 12u32);
        cmma::load(&mut a1_0, sh_xq.slice(m0_off + 4usize, 768usize), 12u32);
        cmma::load(&mut a0_1, sh_xq.slice(m1_off, 768usize), 12u32);
        cmma::load(&mut a1_1, sh_xq.slice(m1_off + 4usize, 768usize), 12u32);

        #[unroll]
        for n_tile in 0..wn_tiles {
            let n_row0 = r_off + n_tile * 16usize;
            let n_off = n_row0 * 12usize;
            cmma::load(&mut b0, sh_wq.slice(n_off, 1536usize), 12u32);
            cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 1536usize), 12u32);

            // M-tile 0
            cmma::fill(&mut c_i32, 0i32);
            cmma::execute(&a0_0, &b0, &c_i32, &c_i32);
            cmma::execute(&a1_0, &b1, &c_i32, &c_i32);
            cmma::store(
                sh_c.slice_mut(sh_base, sh_base + 256usize),
                &c_i32,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..elems_per_tile {
                let idx = lane + e * p_dim;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let d_pair = sh_xd[b_off + lm] * sh_wd[n_row0 + ln];
                let acc_idx = n_tile * elems_per_tile + e;
                acc[acc_idx] = fma(f32::cast_from(sh_c[sh_base + idx]), d_pair, acc[acc_idx]);
            }

            // M-tile 1
            cmma::fill(&mut c_i32, 0i32);
            cmma::execute(&a0_1, &b0, &c_i32, &c_i32);
            cmma::execute(&a1_1, &b1, &c_i32, &c_i32);
            cmma::store(
                sh_c.slice_mut(sh_base, sh_base + 256usize),
                &c_i32,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..elems_per_tile {
                let idx = lane + e * p_dim;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let d_pair = sh_xd[b_off + 16usize + lm] * sh_wd[n_row0 + ln];
                let acc_idx = (wn_tiles + n_tile) * elems_per_tile + e;
                acc[acc_idx] = fma(f32::cast_from(sh_c[sh_base + idx]), d_pair, acc[acc_idx]);
            }
        }
        sync_cube();
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for m_tile in 0..2usize {
        let m_row0 = b_off + m_tile * 16usize;
        #[unroll]
        for n_tile in 0..wn_tiles {
            let n_row0 = r_off + n_tile * 16usize;
            let tile_base = (m_tile * wn_tiles + n_tile) * elems_per_tile;
            #[unroll]
            for e in 0..elems_per_tile {
                let idx = lane + e * p_dim;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_base + m_row0 + lm;
                let gn = r_base + n_row0 + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = acc[tile_base + e];
                }
            }
        }
    }
}

/// Native INT8 Cooperative Matrix (`16x16x16` `i8 x i8 -> i32`) Split-K 64x128x32 `Q8_0 x Q8_1` GEMM.
/// Uses 17.75 KiB LDS (3 WGs/CU) with zero in-LDS dequantization and `f32` scale accumulation.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_q8_1_cmma_i8_64x128_kernel(
    qs: &[u32],
    scales: &[f16],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let chunk = blocks_per_row.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < blocks_per_row, t_end_raw, blocks_per_row);

    let mut sh_xq = Shared::<[u32]>::new_slice(768usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(1536usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(64usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(128usize);
    let mut sh_c = Shared::<[i32]>::new_slice(2048usize);

    if PLANE_DIM == 32u32 {
        cmma_i8_body(
            qs, scales, x_qs, x_scales, out, &mut sh_xq, &mut sh_wq, &mut sh_xd, &mut sh_wd,
            &mut sh_c, tid, p, lane, b_base, r_base, split_id, batch_u, rows_u, cols_u, qs_stride,
            spr_f16, t_start, t_end, 2usize, 8usize, 32usize,
        );
    } else {
        cmma_i8_body(
            qs, scales, x_qs, x_scales, out, &mut sh_xq, &mut sh_wq, &mut sh_xd, &mut sh_wd,
            &mut sh_c, tid, p, lane, b_base, r_base, split_id, batch_u, rows_u, cols_u, qs_stride,
            spr_f16, t_start, t_end, 4usize, 4usize, 64usize,
        );
    }
}

/// Dedicated Wave64 64x128x64 INT8 Cooperative Matrix (`16x16x16` `i8 x i8 -> i32`) `Q8_0 x Q8_1` GEMM.
/// Uses single-buffered `sh_c` (`20.5 KiB` LDS -> 3 WGs/CU) and register software pipelining across K tiles.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_q8_1_cmma_i8_64x128_w64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let x_vec4_per_row = cols_u / 16usize;
    let k_tiles64 = cols_u / 64usize;
    let chunk = k_tiles64.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles64, t_end_raw, k_tiles64);

    let mut sh_xq = Shared::<[u32]>::new_slice(1280usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(128usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_c = Shared::<[i32]>::new_slice(1024usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let b_off = wm * 32usize;
    let r_off = wn * 64usize;
    let sh_base = p * 256usize;
    let lane_m = lane / 16usize;
    let lane_n = lane % 16usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let mut a0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_mat = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 4usize;
    let w_v = tid % 4usize;
    let gb_x = b_base + r_load;
    let gr0 = r_base + r_load;
    let gr1 = r_base + 64usize + r_load;
    let xd_sub = tid / 64usize;
    let xd_lm = tid % 64usize;
    let gb_xd = b_base + xd_lm;
    let wd_sub = tid / 128usize;
    let wd_ln = tid % 128usize;
    let gr_wd = r_base + wd_ln;

    if t_start < t_end {
        let mut blk = t_start;
        let blk2 = blk * 2usize;
        let mut xv_pref = if gb_x < batch_u {
            x_qs[gb_x * x_vec4_per_row + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut wv0_pref = if gr0 < rows_u {
            qs[gr0 * vec4_w_stride + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut wv1_pref = if gr1 < rows_u {
            qs[gr1 * vec4_w_stride + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut xd_pref = if tid < 128usize && gb_xd < batch_u {
            x_scales[gb_xd * blocks_per_row + blk2 + xd_sub]
        } else {
            0.0f32
        };
        let mut wd_pref = if gr_wd < rows_u {
            f32::cast_from(scales[gr_wd * spr_f16 + blk2 + wd_sub])
        } else {
            0.0f32
        };

        while blk < t_end {
            let x_sh_off = r_load * 20usize + w_v * 4usize;
            let w_sh1 = (r_load + 64usize) * 20usize + w_v * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_xq[x_sh_off + c] = xv_pref.extract(c);
                sh_wq[x_sh_off + c] = wv0_pref.extract(c);
                sh_wq[w_sh1 + c] = wv1_pref.extract(c);
            }
            if tid < 128usize {
                sh_xd[tid] = xd_pref;
            }
            sh_wd[tid] = wd_pref;
            sync_cube();

            let next_blk = blk + 1usize;
            if next_blk < t_end {
                let next_blk2 = next_blk * 2usize;
                xv_pref = if gb_x < batch_u {
                    x_qs[gb_x * x_vec4_per_row + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                wv0_pref = if gr0 < rows_u {
                    qs[gr0 * vec4_w_stride + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                wv1_pref = if gr1 < rows_u {
                    qs[gr1 * vec4_w_stride + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                if tid < 128usize {
                    xd_pref = if gb_xd < batch_u {
                        x_scales[gb_xd * blocks_per_row + next_blk2 + xd_sub]
                    } else {
                        0.0f32
                    };
                }
                wd_pref = if gr_wd < rows_u {
                    f32::cast_from(scales[gr_wd * spr_f16 + next_blk2 + wd_sub])
                } else {
                    0.0f32
                };
            }

            #[unroll]
            for sub_b in 0..2usize {
                let k_w = sub_b * 8usize;
                let xd_base = sub_b * 64usize + b_off;
                let wd_base = sub_b * 128usize;

                #[unroll]
                for m_tile in 0..2usize {
                    let m_row0 = b_off + m_tile * 16usize;
                    let m_off = m_row0 * 20usize + k_w;
                    let xd0 = sh_xd[xd_base + m_tile * 16usize + lane_m];
                    let xd1 = sh_xd[xd_base + m_tile * 16usize + lane_m + 4usize];
                    let xd2 = sh_xd[xd_base + m_tile * 16usize + lane_m + 8usize];
                    let xd3 = sh_xd[xd_base + m_tile * 16usize + lane_m + 12usize];
                    cmma::load(&mut a0, sh_xq.slice(m_off, 1280usize), 20u32);
                    cmma::load(&mut a1, sh_xq.slice(m_off + 4usize, 1280usize), 20u32);

                    #[unroll]
                    for n_tile in 0..4usize {
                        let n_row0 = r_off + n_tile * 16usize;
                        let n_off = n_row0 * 20usize + k_w;
                        let wd_n = sh_wd[wd_base + n_row0 + lane_n];
                        cmma::load(&mut b0, sh_wq.slice(n_off, 2560usize), 20u32);
                        cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 2560usize), 20u32);

                        cmma::fill(&mut c_mat, 0i32);
                        cmma::execute(&a0, &b0, &c_mat, &c_mat);
                        cmma::execute(&a1, &b1, &c_mat, &c_mat);
                        cmma::store(
                            sh_c.slice_mut(sh_base, sh_base + 256usize),
                            &c_mat,
                            16u32,
                            MatrixLayout::RowMajor,
                        );
                        sync_plane();

                        let base = (m_tile * 4usize + n_tile) * 4usize;
                        acc[base] =
                            fma(f32::cast_from(sh_c[sh_base + lane]), xd0 * wd_n, acc[base]);
                        acc[base + 1usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 64usize]),
                            xd1 * wd_n,
                            acc[base + 1usize],
                        );
                        acc[base + 2usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 128usize]),
                            xd2 * wd_n,
                            acc[base + 2usize],
                        );
                        acc[base + 3usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 192usize]),
                            xd3 * wd_n,
                            acc[base + 3usize],
                        );
                    }
                }
            }
            sync_cube();
            blk = next_blk;
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for m_tile in 0..2usize {
        let m_row0 = b_off + m_tile * 16usize;
        #[unroll]
        for n_tile in 0..4usize {
            let n_row0 = r_off + n_tile * 16usize;
            let tile_base = (m_tile * 4usize + n_tile) * 4usize;
            #[unroll]
            for e in 0..4usize {
                let idx = lane + e * 64usize;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_base + m_row0 + lm;
                let gn = r_base + n_row0 + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = acc[tile_base + e];
                }
            }
        }
    }
}

/// Fused Qwen 4 `hc_up` (`[hc * h, hc_lr]` Q8_0) + stream collapse + optional `Q8_1` epilogue (`Wave64` CMMA `i8`).
/// Computes `cur[t, d] = (1 / hc) * sum_{s=0..hc-1} xn[(t * hc + s) * h + d] * sigmoid(dot(lo_q8[t], up_w[s * h + d]))`,
/// eliminating intermediate `[batch, hc * h]` DRAM traffic (`q4_hc_gate`) and a separate `qwen4_hc_collapse_gated_q8_1` launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_q8_1_cmma_i8_hc_up_collapse_w64_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    lo_q8_qs: &[Vector<u32, Const<4>>],
    lo_q8_scales: &[f32],
    xn: &[f32],
    cur: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    batch: u32,
    hc: u32,
    h: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let d_base = (CUBE_POS_X as usize) * 128usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let batch_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let rows_u = hc_u * h_u;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let x_vec4_per_row = cols_u / 16usize;
    let k_tiles64 = cols_u / 64usize;

    let mut sh_xq = Shared::<[u32]>::new_slice(1280usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(128usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_c = Shared::<[i32]>::new_slice(1024usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let b_off = wm * 32usize;
    let r_off = wn * 64usize;
    let sh_base = p * 256usize;
    let lane_m = lane / 16usize;
    let lane_n = lane % 16usize;

    let mut cur_acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        cur_acc[i] = 0.0f32;
    }

    let mut a0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_mat = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 4usize;
    let w_v = tid % 4usize;
    let gb_x = b_base + r_load;
    let xd_sub = tid / 64usize;
    let xd_lm = tid % 64usize;
    let gb_xd = b_base + xd_lm;
    let wd_sub = tid / 128usize;
    let wd_ln = tid % 128usize;

    for s in 0..hc_u {
        let r_base = s * h_u + d_base;
        let gr0 = r_base + r_load;
        let gr1 = r_base + 64usize + r_load;
        let gr_wd = r_base + wd_ln;

        let mut gate_acc = Array::<f32>::new(32usize);
        #[unroll]
        for i in 0..32usize {
            gate_acc[i] = 0.0f32;
        }

        if k_tiles64 > 0usize {
            let mut blk = 0usize;
            let mut xv_pref = if gb_x < batch_u {
                lo_q8_qs[gb_x * x_vec4_per_row + w_v]
            } else {
                Vector::new(0u32)
            };
            let mut wv0_pref = if gr0 < rows_u {
                up_qs[gr0 * vec4_w_stride + w_v]
            } else {
                Vector::new(0u32)
            };
            let mut wv1_pref = if gr1 < rows_u {
                up_qs[gr1 * vec4_w_stride + w_v]
            } else {
                Vector::new(0u32)
            };
            let mut xd_pref = if tid < 128usize && gb_xd < batch_u {
                lo_q8_scales[gb_xd * blocks_per_row + xd_sub]
            } else {
                0.0f32
            };
            let mut wd_pref = if gr_wd < rows_u {
                f32::cast_from(up_scales[gr_wd * spr_f16 + wd_sub])
            } else {
                0.0f32
            };

            while blk < k_tiles64 {
                let x_sh_off = r_load * 20usize + w_v * 4usize;
                let w_sh1 = (r_load + 64usize) * 20usize + w_v * 4usize;
                #[unroll]
                for c in 0..4usize {
                    sh_xq[x_sh_off + c] = xv_pref.extract(c);
                    sh_wq[x_sh_off + c] = wv0_pref.extract(c);
                    sh_wq[w_sh1 + c] = wv1_pref.extract(c);
                }
                if tid < 128usize {
                    sh_xd[tid] = xd_pref;
                }
                sh_wd[tid] = wd_pref;
                sync_cube();

                let next_blk = blk + 1usize;
                if next_blk < k_tiles64 {
                    let next_blk2 = next_blk * 2usize;
                    xv_pref = if gb_x < batch_u {
                        lo_q8_qs[gb_x * x_vec4_per_row + next_blk * 4usize + w_v]
                    } else {
                        Vector::new(0u32)
                    };
                    wv0_pref = if gr0 < rows_u {
                        up_qs[gr0 * vec4_w_stride + next_blk * 4usize + w_v]
                    } else {
                        Vector::new(0u32)
                    };
                    wv1_pref = if gr1 < rows_u {
                        up_qs[gr1 * vec4_w_stride + next_blk * 4usize + w_v]
                    } else {
                        Vector::new(0u32)
                    };
                    if tid < 128usize {
                        xd_pref = if gb_xd < batch_u {
                            lo_q8_scales[gb_xd * blocks_per_row + next_blk2 + xd_sub]
                        } else {
                            0.0f32
                        };
                    }
                    wd_pref = if gr_wd < rows_u {
                        f32::cast_from(up_scales[gr_wd * spr_f16 + next_blk2 + wd_sub])
                    } else {
                        0.0f32
                    };
                }

                #[unroll]
                for sub_b in 0..2usize {
                    let k_w = sub_b * 8usize;
                    let xd_base = sub_b * 64usize + b_off;
                    let wd_base = sub_b * 128usize;

                    #[unroll]
                    for m_tile in 0..2usize {
                        let m_row0 = b_off + m_tile * 16usize;
                        let m_off = m_row0 * 20usize + k_w;
                        let xd0 = sh_xd[xd_base + m_tile * 16usize + lane_m];
                        let xd1 = sh_xd[xd_base + m_tile * 16usize + lane_m + 4usize];
                        let xd2 = sh_xd[xd_base + m_tile * 16usize + lane_m + 8usize];
                        let xd3 = sh_xd[xd_base + m_tile * 16usize + lane_m + 12usize];
                        cmma::load(&mut a0, sh_xq.slice(m_off, 1280usize), 20u32);
                        cmma::load(&mut a1, sh_xq.slice(m_off + 4usize, 1280usize), 20u32);

                        #[unroll]
                        for n_tile in 0..4usize {
                            let n_row0 = r_off + n_tile * 16usize;
                            let n_off = n_row0 * 20usize + k_w;
                            let wd_n = sh_wd[wd_base + n_row0 + lane_n];
                            cmma::load(&mut b0, sh_wq.slice(n_off, 2560usize), 20u32);
                            cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 2560usize), 20u32);

                            cmma::fill(&mut c_mat, 0i32);
                            cmma::execute(&a0, &b0, &c_mat, &c_mat);
                            cmma::execute(&a1, &b1, &c_mat, &c_mat);
                            cmma::store(
                                sh_c.slice_mut(sh_base, sh_base + 256usize),
                                &c_mat,
                                16u32,
                                MatrixLayout::RowMajor,
                            );
                            sync_plane();

                            let base = (m_tile * 4usize + n_tile) * 4usize;
                            gate_acc[base] = fma(
                                f32::cast_from(sh_c[sh_base + lane]),
                                xd0 * wd_n,
                                gate_acc[base],
                            );
                            gate_acc[base + 1usize] = fma(
                                f32::cast_from(sh_c[sh_base + lane + 64usize]),
                                xd1 * wd_n,
                                gate_acc[base + 1usize],
                            );
                            gate_acc[base + 2usize] = fma(
                                f32::cast_from(sh_c[sh_base + lane + 128usize]),
                                xd2 * wd_n,
                                gate_acc[base + 2usize],
                            );
                            gate_acc[base + 3usize] = fma(
                                f32::cast_from(sh_c[sh_base + lane + 192usize]),
                                xd3 * wd_n,
                                gate_acc[base + 3usize],
                            );
                        }
                    }
                }
                sync_cube();
                blk = next_blk;
            }
        }

        #[unroll]
        for m_tile in 0..2usize {
            let m_row0 = b_off + m_tile * 16usize;
            #[unroll]
            for n_tile in 0..4usize {
                let n_row0 = r_off + n_tile * 16usize;
                let tile_base = (m_tile * 4usize + n_tile) * 4usize;
                #[unroll]
                for e in 0..4usize {
                    let gm = b_base + m_row0 + lane_m + e * 4usize;
                    let gd = d_base + n_row0 + lane_n;
                    if gm < batch_u && gd < h_u {
                        let sig = 1.0f32 / (1.0f32 + f32::exp(-gate_acc[tile_base + e]));
                        cur_acc[tile_base + e] =
                            fma(xn[(gm * hc_u + s) * h_u + gd], sig, cur_acc[tile_base + e]);
                    }
                }
            }
        }
    }

    let inv_hc = 1.0f32 / f32::cast_from(hc);
    #[unroll]
    for i in 0..32usize {
        cur_acc[i] *= inv_hc;
    }

    if write_f32 {
        #[unroll]
        for m_tile in 0..2usize {
            let m_row0 = b_off + m_tile * 16usize;
            #[unroll]
            for n_tile in 0..4usize {
                let n_row0 = r_off + n_tile * 16usize;
                let tile_base = (m_tile * 4usize + n_tile) * 4usize;
                #[unroll]
                for e in 0..4usize {
                    let gm = b_base + m_row0 + lane_m + e * 4usize;
                    let gd = d_base + n_row0 + lane_n;
                    if gm < batch_u && gd < h_u {
                        cur[gm * h_u + gd] = cur_acc[tile_base + e];
                    }
                }
            }
        }
    }

    if write_q8_1 {
        let blocks_h = h_u / 32usize;
        #[unroll]
        for m_tile in 0..2usize {
            let m_row0 = b_off + m_tile * 16usize;
            #[unroll]
            for e in 0..4usize {
                let gm = b_base + m_row0 + lane_m + e * 4usize;
                #[unroll]
                for pair in 0..2usize {
                    let blk = (d_base + r_off) / 32usize + pair;
                    let v0 = cur_acc[(m_tile * 4usize + pair * 2usize) * 4usize + e];
                    let v1 = cur_acc[(m_tile * 4usize + pair * 2usize + 1usize) * 4usize + e];
                    let mut amax = f32::max(f32::abs(v0), f32::abs(v1));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
                    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));

                    let d = amax / 127.0f32;
                    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
                    let q0 =
                        i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
                    let q1 =
                        i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));

                    let b0_0 = u32::reinterpret(q0) & 0xFFu32;
                    let p0_lo = b0_0 | (plane_shuffle_xor(b0_0, 1u32) << 8u32);
                    let packed0 = p0_lo | (plane_shuffle_xor(p0_lo, 2u32) << 16u32);

                    let b1_0 = u32::reinterpret(q1) & 0xFFu32;
                    let p1_lo = b1_0 | (plane_shuffle_xor(b1_0, 1u32) << 8u32);
                    let packed1 = p1_lo | (plane_shuffle_xor(p1_lo, 2u32) << 16u32);

                    if gm < batch_u && (lane_n % 4usize) == 0usize {
                        let q_off = (gm * blocks_h + blk) * 8usize + lane_n / 4usize;
                        if lane_n == 0usize {
                            out_q8_scales[gm * blocks_h + blk] = d;
                        }
                        out_q8_qs[q_off] = packed0;
                        out_q8_qs[q_off + 4usize] = packed1;
                    }
                }
            }
        }
    }
}

/// Dedicated 512-thread (8-warp) Wave64 128x128x64 INT8 Cooperative Matrix (`16x16x16` `i8 x i8 -> i32`)
/// `Q8_0 x Q8_1` GEMM (`30.0 KiB` LDS -> 2 WGs/CU = 16 waves/CU, `32` acc VGPRs/lane, single-pass loads + prefetch).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_q8_1_cmma_i8_128x128_w64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x_qs: &[Vector<u32, Const<4>>],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_per_row = cols_u / 32usize;
    let x_vec4_per_row = cols_u / 16usize;
    let k_tiles64 = cols_u / 64usize;
    let chunk = k_tiles64.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < k_tiles64, t_end_raw, k_tiles64);

    let mut sh_xq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(2560usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(256usize);
    let mut sh_c = Shared::<[i32]>::new_slice(2048usize);

    let wm = p / 2usize;
    let wn = p % 2usize;
    let b_off = wm * 32usize;
    let r_off = wn * 64usize;
    let sh_base = p * 256usize;
    let lane_m = lane / 16usize;
    let lane_n = lane % 16usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let mut a0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b0 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut b1 = unsafe {
        cmma::Matrix::<i8>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    let mut c_mat = cmma::Matrix::<i32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0i32,
    );

    let r_load = tid / 4usize;
    let w_v = tid % 4usize;
    let gb_x = b_base + r_load;
    let gr_w = r_base + r_load;
    let is_xd = tid < 256usize;
    let sc_sub = (tid % 256usize) / 128usize;
    let sc_ln = tid % 128usize;
    let gb_sc = b_base + sc_ln;
    let gr_sc = r_base + sc_ln;

    if t_start < t_end {
        let mut blk = t_start;
        let blk2 = blk * 2usize;
        let mut xv_pref = if gb_x < batch_u {
            x_qs[gb_x * x_vec4_per_row + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut wv_pref = if gr_w < rows_u {
            qs[gr_w * vec4_w_stride + blk * 4usize + w_v]
        } else {
            Vector::new(0u32)
        };
        let mut sc_pref = if is_xd {
            if gb_sc < batch_u {
                x_scales[gb_sc * blocks_per_row + blk2 + sc_sub]
            } else {
                0.0f32
            }
        } else if gr_sc < rows_u {
            f32::cast_from(scales[gr_sc * spr_f16 + blk2 + sc_sub])
        } else {
            0.0f32
        };

        while blk < t_end {
            let sh_off = r_load * 20usize + w_v * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_xq[sh_off + c] = xv_pref.extract(c);
                sh_wq[sh_off + c] = wv_pref.extract(c);
            }
            if is_xd {
                sh_xd[tid] = sc_pref;
            } else {
                sh_wd[tid - 256usize] = sc_pref;
            }
            sync_cube();

            let next_blk = blk + 1usize;
            if next_blk < t_end {
                let next_blk2 = next_blk * 2usize;
                xv_pref = if gb_x < batch_u {
                    x_qs[gb_x * x_vec4_per_row + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                wv_pref = if gr_w < rows_u {
                    qs[gr_w * vec4_w_stride + next_blk * 4usize + w_v]
                } else {
                    Vector::new(0u32)
                };
                sc_pref = if is_xd {
                    if gb_sc < batch_u {
                        x_scales[gb_sc * blocks_per_row + next_blk2 + sc_sub]
                    } else {
                        0.0f32
                    }
                } else if gr_sc < rows_u {
                    f32::cast_from(scales[gr_sc * spr_f16 + next_blk2 + sc_sub])
                } else {
                    0.0f32
                };
            }

            #[unroll]
            for sub_b in 0..2usize {
                let k_w = sub_b * 8usize;
                let xd_base = sub_b * 128usize + b_off;
                let wd_base = sub_b * 128usize;

                #[unroll]
                for m_tile in 0..2usize {
                    let m_row0 = b_off + m_tile * 16usize;
                    let m_off = m_row0 * 20usize + k_w;
                    let xd0 = sh_xd[xd_base + m_tile * 16usize + lane_m];
                    let xd1 = sh_xd[xd_base + m_tile * 16usize + lane_m + 4usize];
                    let xd2 = sh_xd[xd_base + m_tile * 16usize + lane_m + 8usize];
                    let xd3 = sh_xd[xd_base + m_tile * 16usize + lane_m + 12usize];
                    cmma::load(&mut a0, sh_xq.slice(m_off, 2560usize), 20u32);
                    cmma::load(&mut a1, sh_xq.slice(m_off + 4usize, 2560usize), 20u32);

                    #[unroll]
                    for n_tile in 0..4usize {
                        let n_row0 = r_off + n_tile * 16usize;
                        let n_off = n_row0 * 20usize + k_w;
                        let wd_n = sh_wd[wd_base + n_row0 + lane_n];
                        cmma::load(&mut b0, sh_wq.slice(n_off, 2560usize), 20u32);
                        cmma::load(&mut b1, sh_wq.slice(n_off + 4usize, 2560usize), 20u32);

                        cmma::fill(&mut c_mat, 0i32);
                        cmma::execute(&a0, &b0, &c_mat, &c_mat);
                        cmma::execute(&a1, &b1, &c_mat, &c_mat);
                        cmma::store(
                            sh_c.slice_mut(sh_base, sh_base + 256usize),
                            &c_mat,
                            16u32,
                            MatrixLayout::RowMajor,
                        );
                        sync_plane();

                        let base = (m_tile * 4usize + n_tile) * 4usize;
                        acc[base] =
                            fma(f32::cast_from(sh_c[sh_base + lane]), xd0 * wd_n, acc[base]);
                        acc[base + 1usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 64usize]),
                            xd1 * wd_n,
                            acc[base + 1usize],
                        );
                        acc[base + 2usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 128usize]),
                            xd2 * wd_n,
                            acc[base + 2usize],
                        );
                        acc[base + 3usize] = fma(
                            f32::cast_from(sh_c[sh_base + lane + 192usize]),
                            xd3 * wd_n,
                            acc[base + 3usize],
                        );
                    }
                }
            }
            sync_cube();
            blk = next_blk;
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for m_tile in 0..2usize {
        let m_row0 = b_off + m_tile * 16usize;
        #[unroll]
        for n_tile in 0..4usize {
            let n_row0 = r_off + n_tile * 16usize;
            let tile_base = (m_tile * 4usize + n_tile) * 4usize;
            #[unroll]
            for e in 0..4usize {
                let idx = lane + e * 64usize;
                let lm = idx / 16usize;
                let ln = idx % 16usize;
                let gm = b_base + m_row0 + lm;
                let gn = r_base + n_row0 + ln;
                if gm < batch_u && gn < rows_u {
                    out[out_base + gm * rows_u + gn] = acc[tile_base + e];
                }
            }
        }
    }
}

/// 64x64x32 Split-K `Q8_0 x Q8_1` `dp4a` GEMM (`CubeDim::new_1d(256)` = 16x16 threads x 4x4 outputs, 4.5 KiB LDS).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_q8_1_dp4a_64x64_kernel(
    qs: &[u32],
    scales: &[f16],
    x_qs: &[u32],
    x_scales: &[f32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    k_split: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ty = tid / 16usize;
    let tx = tid % 16usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let blocks_per_row = cols_u / 32usize;
    let x_words_per_row = blocks_per_row * 8usize;
    let qs_stride = qs_row_stride_u32 as usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let chunk = blocks_per_row.div_ceil(ks);
    let t_start = split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < blocks_per_row, t_end_raw, blocks_per_row);

    let mut sh_xq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_wq = Shared::<[u32]>::new_slice(576usize);
    let mut sh_xd = Shared::<[f32]>::new_slice(64usize);
    let mut sh_wd = Shared::<[f32]>::new_slice(64usize);

    let mut acc00 = 0.0f32;
    let mut acc01 = 0.0f32;
    let mut acc02 = 0.0f32;
    let mut acc03 = 0.0f32;
    let mut acc10 = 0.0f32;
    let mut acc11 = 0.0f32;
    let mut acc12 = 0.0f32;
    let mut acc13 = 0.0f32;
    let mut acc20 = 0.0f32;
    let mut acc21 = 0.0f32;
    let mut acc22 = 0.0f32;
    let mut acc23 = 0.0f32;
    let mut acc30 = 0.0f32;
    let mut acc31 = 0.0f32;
    let mut acc32 = 0.0f32;
    let mut acc33 = 0.0f32;

    let row_load = tid / 8usize;
    let kw_load = tid % 8usize;

    if t_start < t_end {
        for blk in t_start..t_end {
            let blk_w = blk * 8usize + kw_load;
            let gb0 = b_base + row_load;
            let gb1 = gb0 + 32usize;
            sh_xq[row_load * 9usize + kw_load] = if gb0 < batch_u {
                x_qs[gb0 * x_words_per_row + blk_w]
            } else {
                0u32
            };
            sh_xq[(row_load + 32usize) * 9usize + kw_load] = if gb1 < batch_u {
                x_qs[gb1 * x_words_per_row + blk_w]
            } else {
                0u32
            };
            let gr0 = r_base + row_load;
            let gr1 = gr0 + 32usize;
            sh_wq[row_load * 9usize + kw_load] = if gr0 < rows_u {
                qs[gr0 * qs_stride + blk_w]
            } else {
                0u32
            };
            sh_wq[(row_load + 32usize) * 9usize + kw_load] = if gr1 < rows_u {
                qs[gr1 * qs_stride + blk_w]
            } else {
                0u32
            };
            if tid < 64usize {
                let gb = b_base + tid;
                let gr = r_base + tid;
                sh_xd[tid] = if gb < batch_u {
                    x_scales[gb * blocks_per_row + blk]
                } else {
                    0.0f32
                };
                sh_wd[tid] = if gr < rows_u {
                    f32::cast_from(scales[gr * spr_f16 + blk])
                } else {
                    0.0f32
                };
            }
            sync_cube();

            let mut q00 = 0i32;
            let mut q01 = 0i32;
            let mut q02 = 0i32;
            let mut q03 = 0i32;
            let mut q10 = 0i32;
            let mut q11 = 0i32;
            let mut q12 = 0i32;
            let mut q13 = 0i32;
            let mut q20 = 0i32;
            let mut q21 = 0i32;
            let mut q22 = 0i32;
            let mut q23 = 0i32;
            let mut q30 = 0i32;
            let mut q31 = 0i32;
            let mut q32 = 0i32;
            let mut q33 = 0i32;
            let x_row0 = ty * 4usize;
            let w_row0 = tx * 4usize;
            #[unroll]
            for k_w in 0..8usize {
                let x0 = i32::reinterpret(sh_xq[x_row0 * 9usize + k_w]);
                let x1 = i32::reinterpret(sh_xq[(x_row0 + 1usize) * 9usize + k_w]);
                let x2 = i32::reinterpret(sh_xq[(x_row0 + 2usize) * 9usize + k_w]);
                let x3 = i32::reinterpret(sh_xq[(x_row0 + 3usize) * 9usize + k_w]);

                let w0 = i32::reinterpret(sh_wq[w_row0 * 9usize + k_w]);
                let w1 = i32::reinterpret(sh_wq[(w_row0 + 1usize) * 9usize + k_w]);
                let w2 = i32::reinterpret(sh_wq[(w_row0 + 2usize) * 9usize + k_w]);
                let w3 = i32::reinterpret(sh_wq[(w_row0 + 3usize) * 9usize + k_w]);

                q00 = dp4a(x0, w0, q00);
                q01 = dp4a(x0, w1, q01);
                q02 = dp4a(x0, w2, q02);
                q03 = dp4a(x0, w3, q03);

                q10 = dp4a(x1, w0, q10);
                q11 = dp4a(x1, w1, q11);
                q12 = dp4a(x1, w2, q12);
                q13 = dp4a(x1, w3, q13);

                q20 = dp4a(x2, w0, q20);
                q21 = dp4a(x2, w1, q21);
                q22 = dp4a(x2, w2, q22);
                q23 = dp4a(x2, w3, q23);

                q30 = dp4a(x3, w0, q30);
                q31 = dp4a(x3, w1, q31);
                q32 = dp4a(x3, w2, q32);
                q33 = dp4a(x3, w3, q33);
            }

            let dw0 = sh_wd[w_row0];
            let dw1 = sh_wd[w_row0 + 1usize];
            let dw2 = sh_wd[w_row0 + 2usize];
            let dw3 = sh_wd[w_row0 + 3usize];

            let dx0 = sh_xd[x_row0];
            acc00 = fma(f32::cast_from(q00), dx0 * dw0, acc00);
            acc01 = fma(f32::cast_from(q01), dx0 * dw1, acc01);
            acc02 = fma(f32::cast_from(q02), dx0 * dw2, acc02);
            acc03 = fma(f32::cast_from(q03), dx0 * dw3, acc03);

            let dx1 = sh_xd[x_row0 + 1usize];
            acc10 = fma(f32::cast_from(q10), dx1 * dw0, acc10);
            acc11 = fma(f32::cast_from(q11), dx1 * dw1, acc11);
            acc12 = fma(f32::cast_from(q12), dx1 * dw2, acc12);
            acc13 = fma(f32::cast_from(q13), dx1 * dw3, acc13);

            let dx2 = sh_xd[x_row0 + 2usize];
            acc20 = fma(f32::cast_from(q20), dx2 * dw0, acc20);
            acc21 = fma(f32::cast_from(q21), dx2 * dw1, acc21);
            acc22 = fma(f32::cast_from(q22), dx2 * dw2, acc22);
            acc23 = fma(f32::cast_from(q23), dx2 * dw3, acc23);

            let dx3 = sh_xd[x_row0 + 3usize];
            acc30 = fma(f32::cast_from(q30), dx3 * dw0, acc30);
            acc31 = fma(f32::cast_from(q31), dx3 * dw1, acc31);
            acc32 = fma(f32::cast_from(q32), dx3 * dw2, acc32);
            acc33 = fma(f32::cast_from(q33), dx3 * dw3, acc33);
            sync_cube();
        }
    }

    let out_base = split_id * batch_u * rows_u;
    let gm0 = b_base + ty * 4usize;
    let gn0 = r_base + tx * 4usize;
    if gm0 < batch_u {
        let off = out_base + gm0 * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc00;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc01;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc02;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc03;
        }
    }
    if gm0 + 1usize < batch_u {
        let off = out_base + (gm0 + 1usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc10;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc11;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc12;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc13;
        }
    }
    if gm0 + 2usize < batch_u {
        let off = out_base + (gm0 + 2usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc20;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc21;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc22;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc23;
        }
    }
    if gm0 + 3usize < batch_u {
        let off = out_base + (gm0 + 3usize) * rows_u + gn0;
        if gn0 < rows_u {
            out[off] = acc30;
        }
        if gn0 + 1usize < rows_u {
            out[off + 1usize] = acc31;
        }
        if gn0 + 2usize < rows_u {
            out[off + 2usize] = acc32;
        }
        if gn0 + 3usize < rows_u {
            out[off + 3usize] = acc33;
        }
    }
}

fn reduce_gemm_ksplit(
    dev: &UmaDevice,
    partial: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    k_split: u32,
) {
    let total = batch * rows;
    let cubes = (total as u32).div_ceil(256).max(1);
    unsafe {
        reduce_gemm_ksplit_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            partial.as_arg(),
            out.as_arg(),
            total as u32,
            k_split,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum GemmModeOverride {
    Auto,
    CmmaI8,
    WmmaF16,
    WmmaBf16,
    Dp4a,
}

fn uma_gemm_mode() -> GemmModeOverride {
    static MODE: std::sync::OnceLock<GemmModeOverride> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("DUBU_GEMM_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("cmma_i8") => GemmModeOverride::CmmaI8,
            Some("wmma_f16") => GemmModeOverride::WmmaF16,
            Some("wmma_bf16") => GemmModeOverride::WmmaBf16,
            Some("dp4a") => GemmModeOverride::Dp4a,
            _ => GemmModeOverride::Auto,
        }
    })
}

fn pick_gemm_ksplit(
    partial_scratch: Option<&GpuBuffer>,
    m_tiles: usize,
    n_tiles: usize,
    k_units: usize,
    batch: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    let tiles = m_tiles * n_tiles;
    if tiles < 50
        && cols >= 4096
        && k_units >= 8
        && let Some(ps) = partial_scratch
        && ps.len >= batch * rows * 4
    {
        4u32
    } else if tiles < 90
        && cols >= 4096
        && k_units >= 4
        && let Some(ps) = partial_scratch
        && ps.len >= batch * rows * 2
    {
        2u32
    } else {
        1u32
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_wmma_q8_0<F: Float + CubeElement>(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let is_w32_hip = dev.plane_size_min == 32 && dev.profile.plane_dim == 32;
    let is_w64_uma = dev.profile.plane_dim == 64;
    let use_128 = if is_w32_hip {
        batch >= 192
    } else {
        batch >= 65 && is_w64_uma
    };
    let tile_m = if use_128 { 128 } else { 64 };
    let use_bk64 = !use_128
        && is_w32_hip
        && cols.is_multiple_of(64)
        && dev.profile.max_shared_mem_bytes >= 48 * 1024;
    let m_tiles = batch.div_ceil(tile_m);
    let n_tiles = rows.div_ceil(128);
    let k_units = if use_bk64 { cols / 64 } else { cols / 32 };
    let k_split = pick_gemm_ksplit(
        partial_scratch,
        m_tiles,
        n_tiles,
        k_units,
        batch,
        rows,
        cols,
    );
    let target = if k_split > 1 {
        partial_scratch.unwrap()
    } else {
        out
    };
    let count = CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split);
    let dim = CubeDim::new_1d(256);
    unsafe {
        if is_w32_hip {
            if use_128 {
                gemm_q8_0_wmma_128x128_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            } else if use_bk64 {
                gemm_q8_0_wmma_64x128_bk64_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            } else {
                gemm_q8_0_wmma_64x128_w32_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            }
        } else if is_w64_uma {
            if use_128 {
                gemm_q8_0_wmma_128x128_w64_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            } else {
                gemm_q8_0_wmma_64x128_w64_kernel::launch_unchecked::<F>(
                    &dev.client,
                    count,
                    dim,
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    x.as_vec4_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                    x_scale,
                    inv_x_scale,
                );
            }
        } else {
            gemm_q8_0_wmma_64x128_kernel::launch_unchecked::<F>(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                k_split,
                x_scale,
                inv_x_scale,
            );
        }
    }
    dev.record_launch();
    if k_split > 1 {
        reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
    }
}

fn uma_cmma_128_enabled() -> bool {
    static OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        matches!(
            std::env::var("DUBU_CMMA_128")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn try_cmma_i8_gemm(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
) -> bool {
    if dev.supports_cmma_i8_i32
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && let (Some(xqs), Some(xsc)) = (x_q8_qs, x_q8_scales)
    {
        if !x_already_quantized {
            crate::gemv::quantize_f32_to_q8_1(dev, x, xqs, xsc, batch, cols);
        }
        let use_w64_bk64 = dev.profile.plane_dim == 64
            && dev.profile.max_shared_mem_bytes >= 32 * 1024
            && cols.is_multiple_of(64)
            && qs.len.is_multiple_of(4)
            && xqs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4);
        let use_128 =
            uma_cmma_128_enabled() && use_w64_bk64 && dev.max_units_per_cube >= 512 && batch >= 192;
        let tile_m = if use_128 { 128 } else { 64 };
        let m_tiles = batch.div_ceil(tile_m);
        let n_tiles = rows.div_ceil(128);
        let k_units = if use_w64_bk64 { cols / 64 } else { cols / 32 };
        let k_split = pick_gemm_ksplit(
            partial_scratch,
            m_tiles,
            n_tiles,
            k_units,
            batch,
            rows,
            cols,
        );
        let target = if k_split > 1 {
            partial_scratch.unwrap()
        } else {
            out
        };
        if use_128 {
            unsafe {
                gemm_q8_0_q8_1_cmma_i8_128x128_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                    CubeDim::new_1d(512),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    xqs.as_vec4_arg(),
                    xsc.as_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                );
            }
        } else if use_w64_bk64 {
            unsafe {
                gemm_q8_0_q8_1_cmma_i8_64x128_w64_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                    CubeDim::new_1d(256),
                    qs.as_vec4_arg(),
                    scales.as_f16_arg(),
                    xqs.as_vec4_arg(),
                    xsc.as_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                );
            }
        } else {
            unsafe {
                gemm_q8_0_q8_1_cmma_i8_64x128_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales.as_f16_arg(),
                    xqs.as_arg(),
                    xsc.as_arg(),
                    target.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                    qs_row_stride_u32 as u32,
                    scales_per_row_u32 as u32,
                    k_split,
                );
            }
        }
        dev.record_launch();
        if k_split > 1 {
            reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
        }
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn try_dp4a_gemm(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
) -> bool {
    if dev.supports_native_dp4a
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
        && let (Some(xqs), Some(xsc)) = (x_q8_qs, x_q8_scales)
    {
        if !x_already_quantized {
            crate::gemv::quantize_f32_to_q8_1(dev, x, xqs, xsc, batch, cols);
        }
        let m_tiles = batch.div_ceil(64);
        let n_tiles = rows.div_ceil(64);
        let k_split = pick_gemm_ksplit(
            partial_scratch,
            m_tiles,
            n_tiles,
            cols / 32,
            batch,
            rows,
            cols,
        );
        let target = if k_split > 1 {
            partial_scratch.unwrap()
        } else {
            out
        };
        unsafe {
            gemm_q8_0_q8_1_dp4a_64x64_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles as u32, m_tiles as u32, k_split),
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales.as_f16_arg(),
                xqs.as_arg(),
                xsc.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                k_split,
            );
        }
        dev.record_launch();
        if k_split > 1 {
            reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
        }
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_with_scratch(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_with_prequantized_scratch(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch_inner(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_soa_with_scratch_inner(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    x_already_quantized: bool,
) {
    let vec4_ok = cols.is_multiple_of(32)
        && qs.len.is_multiple_of(4)
        && x.len.is_multiple_of(4)
        && qs_row_stride_u32.is_multiple_of(4);
    let (x_scale_f16, inv_x_scale_f16) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };

    match uma_gemm_mode() {
        GemmModeOverride::CmmaI8 => {
            if try_cmma_i8_gemm(
                dev,
                qs,
                scales,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                x_already_quantized,
            ) {
                return;
            }
        }
        GemmModeOverride::WmmaF16 => {
            if dev.supports_cmma_f16_f32 && vec4_ok {
                launch_wmma_q8_0::<f16>(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    partial_scratch,
                    batch,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    x_scale_f16,
                    inv_x_scale_f16,
                );
                return;
            }
        }
        GemmModeOverride::WmmaBf16 => {
            if dev.supports_cmma_bf16_f32 && vec4_ok {
                launch_wmma_q8_0::<bf16>(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    partial_scratch,
                    batch,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    1.0f32,
                    1.0f32,
                );
                return;
            }
        }
        GemmModeOverride::Dp4a => {
            if try_dp4a_gemm(
                dev,
                qs,
                scales,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                x_already_quantized,
            ) {
                return;
            }
        }
        GemmModeOverride::Auto => {}
    }

    if try_cmma_i8_gemm(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        x_already_quantized,
    ) {
        return;
    }
    if dev.supports_cmma_f16_f32
        && vec4_ok
        && !(dev.supports_cmma_bf16_f32
            && cols > 8192
            && dev.profile.family != TargetFamily::AmdRdnaUma)
    {
        launch_wmma_q8_0::<f16>(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            x_scale_f16,
            inv_x_scale_f16,
        );
        return;
    }
    if dev.supports_cmma_bf16_f32 && vec4_ok {
        launch_wmma_q8_0::<bf16>(
            dev,
            qs,
            scales,
            x,
            out,
            partial_scratch,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            1.0f32,
            1.0f32,
        );
        return;
    }
    if try_dp4a_gemm(
        dev,
        qs,
        scales,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        x_already_quantized,
    ) {
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q8_0_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                x_scale_f16,
                inv_x_scale_f16,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols <= 8192 && cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_q_f16_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                false,
            );
        }
        dev.record_launch();
        return;
    }
    if x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
            1,
        );
        return;
    }
    let (count, dim) = gemm_grid_32x32(batch, rows);
    unsafe {
        gemm_q8_0_soa_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}

/// Wave32 FP16 WMMA fused HC Up-Collapse (`batch x hc_lr` Q8_1 -> `[hc, h, hc_lr]` Q8_0 -> sigmoid gate collapse -> `cur` F32 and/or Q8_1).
/// Grid: `(h / 32, batch.div_ceil(16), 1)`, `CubeDim::new_1d(128)` (`4` Wave32 warps, one stream `s in 0..4` per warp).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q8_0_wmma_hc_up_collapse_w32_kernel(
    up_qs: &[Vector<u32, Const<4>>],
    up_scales: &[f16],
    lo_q8_qs: &[Vector<u32, Const<4>>],
    lo_q8_scales: &[f32],
    xn: &[f32],
    cur: &mut [f32],
    out_q8_qs: &mut [u32],
    out_q8_scales: &mut [f32],
    batch: u32,
    hc: u32,
    h: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    #[comptime] write_f32: bool,
    #[comptime] write_q8_1: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let d_base = (CUBE_POS_X as usize) * 32usize;
    let b_base = (CUBE_POS_Y as usize) * 16usize;
    let batch_u = batch as usize;
    let hc_u = hc as usize;
    let h_u = h as usize;
    let cols_u = cols as usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let blocks_k = cols_u / 32usize;
    let out_blocks_h = h_u / 32usize;
    let blk_d = d_base / 32usize;

    let mut sh_x = Shared::<[f16]>::new_slice(16usize * 40usize);
    let mut sh_w = Shared::<[f16]>::new_slice(128usize * 40usize);
    let mut sh_out = Shared::<[f32]>::new_slice(4usize * 256usize);
    let mut sh_cur = Shared::<[f32]>::new_slice(16usize * 32usize);

    let c0 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c1 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    for bk in 0..blocks_k {
        if tid < 32usize {
            let xm = tid / 2usize;
            let xkv = tid % 2usize;
            let gm = b_base + xm;
            let sh_off = xm * 40usize + xkv * 16usize;
            if gm < batch_u {
                let xd = lo_q8_scales[gm * blocks_k + bk];
                let xq = lo_q8_qs[(gm * blocks_k + bk) * 2usize + xkv];
                #[unroll]
                for wi in 0..4usize {
                    let qw = xq.extract(wi);
                    #[unroll]
                    for c in 0..4usize {
                        let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                        sh_x[sh_off + wi * 4usize + c] = f16::cast_from(q_f * xd);
                    }
                }
            } else {
                let z = f16::new(0.0f32);
                #[unroll]
                for c in 0..16usize {
                    sh_x[sh_off + c] = z;
                }
            }
        }

        let r64 = tid / 2usize;
        let wkv = tid % 2usize;
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + r64;
            let s_w = lr / 32usize;
            let d_loc = lr % 32usize;
            let gr = s_w * h_u + d_base + d_loc;
            let wd = f32::cast_from(up_scales[gr * spr_f16 + bk]);
            let wq = up_qs[gr * vec4_w_stride + bk * 2usize + wkv];
            let sh_off = lr * 40usize + wkv * 16usize;
            #[unroll]
            for wi in 0..4usize {
                let qw = wq.extract(wi);
                #[unroll]
                for c in 0..4usize {
                    let q_f = sign_extend_i8((qw >> ((c as u32) * 8u32)) & 0xFFu32);
                    sh_w[sh_off + wi * 4usize + c] = f16::cast_from(q_f * wd);
                }
            }
        }
        sync_cube();

        #[unroll]
        for k_sub in 0..2usize {
            let k_off = k_sub * 16usize;
            cmma::load(&mut a_mat, sh_x.slice(k_off, 16usize * 40usize), 40u32);
            cmma::load(
                &mut b_mat,
                sh_w.slice((p * 32usize) * 40usize + k_off, 128usize * 40usize),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c0, &c0);
            cmma::load(
                &mut b_mat,
                sh_w.slice(
                    (p * 32usize + 16usize) * 40usize + k_off,
                    128usize * 40usize,
                ),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c1, &c1);
        }
        sync_cube();
    }

    let inv_hc = 1.0f32 / f32::cast_from(hc_u);

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c0,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    #[unroll]
    for e in 0..2usize {
        let idx = tid + e * 128usize;
        let t = idx / 16usize;
        let d16 = idx % 16usize;
        let gm = b_base + t;
        if gm < batch_u {
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[s * 256usize + idx];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                acc = fma(xn[(gm * hc_u + s) * h_u + d_base + d16], sig, acc);
            }
            sh_cur[t * 32usize + d16] = acc * inv_hc;
        }
    }
    sync_cube();

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c1,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();
    #[unroll]
    for e in 0..2usize {
        let idx = tid + e * 128usize;
        let t = idx / 16usize;
        let d16 = idx % 16usize;
        let gm = b_base + t;
        if gm < batch_u {
            let mut acc = 0.0f32;
            #[unroll]
            for s in 0..4usize {
                let g_v = sh_out[s * 256usize + idx];
                let sig = 1.0f32 / (1.0f32 + f32::exp(-g_v));
                acc = fma(xn[(gm * hc_u + s) * h_u + d_base + 16usize + d16], sig, acc);
            }
            sh_cur[t * 32usize + 16usize + d16] = acc * inv_hc;
        }
    }
    sync_cube();

    if write_f32 {
        #[unroll]
        for e in 0..4usize {
            let idx = tid + e * 128usize;
            let t = idx / 32usize;
            let d32 = idx % 32usize;
            let gm = b_base + t;
            if gm < batch_u {
                cur[gm * h_u + d_base + d32] = sh_cur[idx];
            }
        }
    }
    if write_q8_1 {
        let qm = tid / 8usize;
        let ql = tid % 8usize;
        let gm = b_base + qm;
        if gm < batch_u {
            let base4 = qm * 32usize + ql * 4usize;
            let v0 = sh_cur[base4];
            let v1 = sh_cur[base4 + 1usize];
            let v2 = sh_cur[base4 + 2usize];
            let v3 = sh_cur[base4 + 3usize];
            let mut amax = f32::max(
                f32::max(f32::abs(v0), f32::abs(v1)),
                f32::max(f32::abs(v2), f32::abs(v3)),
            );
            amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
            amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));

            let out_blk = gm * out_blocks_h + blk_d;
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if ql == 0usize {
                out_q8_scales[out_blk] = d;
            }
            let q0 = i32::cast_from(f32::clamp(f32::round(v0 * inv_d), -127.0f32, 127.0f32));
            let q1 = i32::cast_from(f32::clamp(f32::round(v1 * inv_d), -127.0f32, 127.0f32));
            let q2 = i32::cast_from(f32::clamp(f32::round(v2 * inv_d), -127.0f32, 127.0f32));
            let q3 = i32::cast_from(f32::clamp(f32::round(v3 * inv_d), -127.0f32, 127.0f32));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            out_q8_qs[out_blk * 8usize + ql] = packed;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_q8_1_hc_up_collapse_q8_1(
    dev: &UmaDevice,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    xn: &GpuBuffer,
    cur_opt: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    hc: usize,
    h: usize,
    hc_lr: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    let write_f32 = cur_opt.is_some();
    let write_q8_1 = out_q8_qs.is_some() && out_q8_scales.is_some();
    let cur = cur_opt.unwrap_or_else(|| out_q8_qs.expect("cur_opt or out_q8_qs required"));
    let qs_out = out_q8_qs.unwrap_or(cur);
    let sc_out = out_q8_scales.unwrap_or(cur);
    if dev.profile.plane_dim == 32 && dev.supports_cmma_f16_f32 && hc == 4 {
        assert!(
            h.is_multiple_of(32) && hc_lr.is_multiple_of(32),
            "gemm_q8_0_q8_1_hc_up_collapse_q8_1 Wave32 WMMA requires h%32==0 and hc_lr%32==0"
        );
        let n_tiles = (h / 32) as u32;
        let m_tiles = batch.div_ceil(16) as u32;
        unsafe {
            gemm_q8_0_wmma_hc_up_collapse_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_tiles, m_tiles, 1),
                CubeDim::new_1d(128),
                up_qs.as_vec4_arg(),
                up_scales.as_f16_arg(),
                lo_q8_qs.as_vec4_arg(),
                lo_q8_scales.as_arg(),
                xn.as_arg(),
                cur.as_arg(),
                qs_out.as_arg(),
                sc_out.as_arg(),
                batch as u32,
                hc as u32,
                h as u32,
                hc_lr as u32,
                qs_row_stride_u32 as u32,
                scales_per_row_u32 as u32,
                write_f32,
                write_q8_1,
            );
        }
        dev.record_launch();
        return;
    }
    assert!(
        h.is_multiple_of(128) && hc_lr.is_multiple_of(64),
        "gemm_q8_0_q8_1_hc_up_collapse_q8_1 requires h%128==0 and hc_lr%64==0"
    );
    let n_tiles = (h / 128) as u32;
    let m_tiles = batch.div_ceil(64) as u32;
    unsafe {
        gemm_q8_0_q8_1_cmma_i8_hc_up_collapse_w64_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_tiles, m_tiles, 1),
            CubeDim::new_1d(256),
            up_qs.as_vec4_arg(),
            up_scales.as_f16_arg(),
            lo_q8_qs.as_vec4_arg(),
            lo_q8_scales.as_arg(),
            xn.as_arg(),
            cur.as_arg(),
            qs_out.as_arg(),
            sc_out.as_arg(),
            batch as u32,
            hc as u32,
            h as u32,
            hc_lr as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            write_f32,
            write_q8_1,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa_strided(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_with_scratch(
        dev,
        qs,
        scales,
        x,
        out,
        None,
        None,
        None,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q8_0_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) {
    gemm_q8_0_soa_strided(
        dev,
        qs,
        scales,
        x,
        out,
        batch,
        rows,
        cols,
        cols / 4,
        scales_per_row_u32,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wmma_64x128_load_x_bk32<F: Float>(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 8usize;
    let x_r0 = tid / 8usize;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 32usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 8usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 40usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn wmma_64x128_step_w32<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..2usize {
        let k_off = k_sub * 16usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 32usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 32usize + 16usize) * 40usize + k_off, 2560usize),
            40u32,
        );
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize) * 40usize + k_off, 5120usize),
            40u32,
        );
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize + 16usize) * 40usize + k_off, 5120usize),
            40u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_64x128_load_x_bk64<F: Float>(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[F]>,
    tid: usize,
    k_blk: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
) {
    let x_kv = tid % 16usize;
    let x_r0 = tid / 16usize;
    #[unroll]
    for pass in 0..4usize {
        let m = pass * 16usize + x_r0;
        let gb = b_base + m;
        let xv = if gb < batch_u {
            x[gb * vec4_cols + k_blk * 16usize + x_kv]
        } else {
            Vector::new(0.0f32)
        };
        let sh_off = m * 72usize + x_kv * 4usize;
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_off + c] = F::cast_from(xv.extract(c));
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_64x128_step_bk64_w32<F: Float>(
    sh_x: &Shared<[F]>,
    sh_w: &Shared<[F]>,
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    wm: usize,
    wn: usize,
) {
    let mut a0 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut a1 = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<F>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };
    #[unroll]
    for k_sub in 0..4usize {
        let k_off = k_sub * 16usize;
        cmma::load(
            &mut a0,
            sh_x.slice((wm * 32usize) * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut a1,
            sh_x.slice((wm * 32usize + 16usize) * 72usize + k_off, 4608usize),
            72u32,
        );
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize) * 72usize + k_off, 9216usize),
            72u32,
        );
        cmma::execute(&a0, &b_mat, c00, c00);
        cmma::execute(&a1, &b_mat, c10, c10);
        cmma::load(
            &mut b_mat,
            sh_w.slice((wn * 32usize + 16usize) * 72usize + k_off, 9216usize),
            72u32,
        );
        cmma::execute(&a0, &b_mat, c01, c01);
        cmma::execute(&a1, &b_mat, c11, c11);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_wmma_64x128_tiles_half(
    sh_out: &mut Shared<[f32]>,
    out: &mut [f32],
    c00: &cmma::Matrix<f32>,
    c01: &cmma::Matrix<f32>,
    c10: &cmma::Matrix<f32>,
    c11: &cmma::Matrix<f32>,
    p: usize,
    lane: usize,
    b_base: usize,
    r_base: usize,
    wm: usize,
    wn: usize,
    batch_u: usize,
    rows_u: usize,
) {
    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32_half(
        sh_out, out, c00, p, lane, b_warp, r_warp, batch_u, rows_u, 0usize, 1.0f32,
    );
    store_wmma_tile_f32_half(
        sh_out,
        out,
        c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32_half(
        sh_out,
        out,
        c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32_half(
        sh_out,
        out,
        c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

/// Wave32 `64x128x64` WMMA `Q4_K` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`, halves `sync_cube()` and `qs` loads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_wmma_64x128_bk64_w32_kernel(
    qs: &[u32],
    scales_mins: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let w_u32 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sb = blk / 4usize;
        let chunk = blk % 4usize;
        let sm_base = sb * 16usize + chunk * 4usize;
        let q_off = sb * 32usize + chunk * 8usize + w_u32;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let d0 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base])
            } else {
                0.0f32
            };
            let m0 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base + 1usize])
            } else {
                0.0f32
            };
            let d1 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base + 2usize])
            } else {
                0.0f32
            };
            let m1 = if valid {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_base + 3usize])
            } else {
                0.0f32
            };
            let qw = if valid {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let sh_row = lr * 72usize + w_u32 * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let nib_lo = b & 0x0Fu32;
                let nib_hi = b >> 4u32;
                sh_w[sh_row + byte_i] = f16::cast_from(f32::cast_from(nib_lo) * d0 - m0);
                sh_w[sh_row + 32usize + byte_i] = f16::cast_from(f32::cast_from(nib_hi) * d1 - m1);
            }
        }
        sync_cube();
        wmma_64x128_step_bk64_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    store_wmma_64x128_tiles_half(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
    );
}

/// Wave32 `64x128x64` WMMA `F16Packed` GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_f16_packed_wmma_64x128_bk64_w32_kernel(
    w_packed: &[Vector<f16, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let w_v4 = tid % 16usize;
    let w_r0 = tid / 16usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        #[unroll]
        for pass in 0..8usize {
            let lr = pass * 16usize + w_r0;
            let gr = r_base + lr;
            let wv = if gr < rows_u {
                w_packed[gr * vec4_cols + blk * 16usize + w_v4]
            } else {
                Vector::new(f16::cast_from(0.0f32))
            };
            let sh_off = lr * 72usize + w_v4 * 4usize;
            #[unroll]
            for c in 0..4usize {
                sh_w[sh_off + c] = wv.extract(c);
            }
        }
        sync_cube();
        wmma_64x128_step_bk64_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    store_wmma_64x128_tiles_half(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
    );
}

/// Wave32 `64x128x64` WMMA `Q6_K` SoA GEMM (`31.0 KiB` LDS -> 2 WGs/CU on `gfx1151`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q6k_wmma_64x128_bk64_w32_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let ql_stride = n_sub * 2usize;
    let sc_stride = n_sub / 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(4608usize);
    let mut sh_w = Shared::<[f16]>::new_slice(9216usize);
    let mut sh_out = Shared::<[f32]>::new_slice(1024usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let kc = tid % 8usize;
    let w_r0 = tid / 8usize;
    let s_off = kc / 2usize;
    let wi = kc % 2usize;
    let hi_sc = (s_off % 2usize) != 0usize;
    let qh_shift_base = (wi * 16usize) as u32;

    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk64(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let s_idx = blk * 4usize + s_off;
        let sc_idx = s_idx / 2usize;
        let ql_idx = s_idx * 2usize + wi;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let sc_w = if valid {
                scales[gr * sc_stride + sc_idx]
            } else {
                0u32
            };
            let d = if valid {
                select(hi_sc, unpack_f16_hi(sc_w), unpack_f16_lo(sc_w))
            } else {
                0.0f32
            };
            let qh_w = if valid { qh[gr * n_sub + s_idx] } else { 0u32 };
            let ql_w = if valid {
                ql[gr * ql_stride + ql_idx]
            } else {
                0u32
            };
            let sh_row = lr * 72usize + kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q_u6 = ((ql_w >> l_sh) & 0x0Fu32) | (((qh_w >> h_sh) & 0x03u32) << 4u32);
                sh_w[sh_row + w_i] = f16::cast_from(u6_to_f32_signed_magic(q_u6) * d);
            }
        }
        sync_cube();
        wmma_64x128_step_bk64_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    store_wmma_64x128_tiles_half(
        &mut sh_out,
        out,
        &c00,
        &c01,
        &c10,
        &c11,
        p,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
    );
}

/// Wave32 `64x128x32` WMMA `Q4_0` SoA GEMM (`f16 -> f32` tensor cores).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4_0_wmma_64x128_w32_kernel(
    qs: &[u32],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    scales_per_row_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let blocks_per_row = cols_u / 32usize;
    let qs_stride = blocks_per_row * 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );

    let w_kc = tid % 4usize;
    let w_r0 = tid / 4usize;
    for blk in 0..blocks_per_row {
        wmma_64x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 64usize + w_r0;
            let gr = r_base + lr;
            let d = if gr < rows_u {
                f32::cast_from(scales[gr * spr_f16 + blk])
            } else {
                0.0f32
            };
            let qw = if gr < rows_u {
                qs[gr * qs_stride + blk * 4usize + w_kc]
            } else {
                0u32
            };
            let sh_row = lr * 40usize + w_kc * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let lo = (f32::cast_from(b & 0x0Fu32) - 8.0f32) * d;
                let hi = (f32::cast_from(b >> 4u32) - 8.0f32) * d;
                sh_w[sh_row + byte_i] = f16::cast_from(lo);
                sh_w[sh_row + 16usize + byte_i] = f16::cast_from(hi);
            }
        }
        sync_cube();
        wmma_64x128_step_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

/// Wave32 `64x128x32` WMMA `Q4_K` SoA GEMM (`f16 -> f32` tensor cores).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_wmma_64x128_w32_kernel(
    qs: &[u32],
    scales_mins: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;
    let spr_f16 = (cols_u / 256usize) * 16usize;

    let mut sh_x = Shared::<[f16]>::new_slice(2560usize);
    let mut sh_w = Shared::<[f16]>::new_slice(5120usize);
    let mut sh_out = Shared::<[f32]>::new_slice(2048usize);

    let wm = p / 4usize;
    let wn = p % 4usize;
    let c00 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c01 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c10 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c11 = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let w_u32 = tid % 8usize;
    let w_r0 = tid / 8usize;
    for blk in 0..k_tiles {
        wmma_64x128_load_x_bk32(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols);
        let sb = blk / 8usize;
        let kt = blk % 8usize;
        let chunk = kt / 2usize;
        let use_hi = (kt % 2usize) != 0usize;
        let sm_off = blk * 2usize;
        let q_off = sb * 32usize + chunk * 8usize + w_u32;

        #[unroll]
        for pass in 0..4usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let d = if gr < rows_u {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_off])
            } else {
                0.0f32
            };
            let m = if gr < rows_u {
                f32::cast_from(scales_mins[gr * spr_f16 + sm_off + 1usize])
            } else {
                0.0f32
            };
            let qw = if gr < rows_u {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let sh_row = lr * 40usize + w_u32 * 4usize;
            #[unroll]
            for byte_i in 0..4usize {
                let b = (qw >> ((byte_i * 8usize) as u32)) & 0xFFu32;
                let nib = select(use_hi, b >> 4u32, b & 0x0Fu32);
                sh_w[sh_row + byte_i] = f16::cast_from(f32::cast_from(nib) * d - m);
            }
        }
        sync_cube();
        wmma_64x128_step_w32(&sh_x, &sh_w, &c00, &c01, &c10, &c11, wm, wn);
        sync_cube();
    }

    let b_warp = b_base + wm * 32usize;
    let r_warp = r_base + wn * 32usize;
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c00,
        p,
        lane,
        b_warp,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c01,
        p,
        lane,
        b_warp,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c10,
        p,
        lane,
        b_warp + 16usize,
        r_warp,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
    store_wmma_tile_f32(
        &mut sh_out,
        out,
        &c11,
        p,
        lane,
        b_warp + 16usize,
        r_warp + 16usize,
        batch_u,
        rows_u,
        0usize,
        1.0f32,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4_0_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) {
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q4_0_wmma_64x128_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                scales_per_row_u32 as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(32)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q4_0_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                scales_per_row_u32 as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols.is_multiple_of(32) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_q_f16_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                (cols / 8) as u32,
                scales_per_row_u32 as u32,
                true,
            );
        }
        dev.record_launch();
        return;
    }
    if x.len.is_multiple_of(4) {
        launch_gemm_f32_tiled(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            cols / 8,
            scales_per_row_u32,
            2,
        );
        return;
    }
    let (count, dim) = gemm_grid_32x32(batch, rows);
    unsafe {
        gemm_q4_0_soa_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            scales_per_row_u32 as u32,
        );
    }
    dev.record_launch();
}

/// `64x64x32` F32 `vec4`-shared register-tiled prefill GEMM (`4x8` tile/thread, `CubeDim = 128`)
/// for UMA-SoA `Q4_K` on non-F16 backends (e.g., Qualcomm Adreno / `wgpu`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_64x64_q4k_f32_vec4_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;
    let qs_stride = (cols_u / 256usize) * 32usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let v0 = gm0 < rows_u;
    let v1 = gm1 < rows_u;
    let v2 = gm2 < rows_u;
    let v3 = gm3 < rows_u;

    for blk in 0..k_tiles {
        if tid < 64usize {
            let sb = blk / 8usize;
            let kt = blk % 8usize;
            let chunk = kt / 2usize;
            let use_hi = (kt % 2usize) != 0usize;

            let sm0 = if v0 {
                scales_mins[gm0 * k_tiles + blk]
            } else {
                0u32
            };
            let sm1 = if v1 {
                scales_mins[gm1 * k_tiles + blk]
            } else {
                0u32
            };
            let sm2 = if v2 {
                scales_mins[gm2 * k_tiles + blk]
            } else {
                0u32
            };
            let sm3 = if v3 {
                scales_mins[gm3 * k_tiles + blk]
            } else {
                0u32
            };

            let d_vec = pack_f32_vec4(
                unpack_f16_lo(sm0),
                unpack_f16_lo(sm1),
                unpack_f16_lo(sm2),
                unpack_f16_lo(sm3),
            );
            let m_vec = pack_f32_vec4(
                unpack_f16_hi(sm0),
                unpack_f16_hi(sm1),
                unpack_f16_hi(sm2),
                unpack_f16_hi(sm3),
            );
            let neg_m_vec = Vector::new(0.0f32) - m_vec;
            let shift_nib = select(use_hi, 4u32, 0u32);

            let q_base = sb * 32usize + chunk * 8usize + kc * 2usize;
            #[unroll]
            for sub in 0..2usize {
                let q_off = q_base + sub;
                let q0 = if v0 {
                    qs[gm0 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q1 = if v1 {
                    qs[gm1 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q2 = if v2 {
                    qs[gm2 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q3 = if v3 {
                    qs[gm3 * qs_stride + q_off]
                } else {
                    0u32
                };
                let q0s = q0 >> shift_nib;
                let q1s = q1 >> shift_nib;
                let q2s = q2 >> shift_nib;
                let q3s = q3 >> shift_nib;
                let k_base = kc * 8usize + sub * 4usize;

                #[unroll]
                for byte_i in 0..4usize {
                    let sh = (byte_i * 8usize) as u32;
                    let nv = pack_f32_vec4(
                        u4_to_f32_unsigned_magic((q0s >> sh) & 0x0Fu32),
                        u4_to_f32_unsigned_magic((q1s >> sh) & 0x0Fu32),
                        u4_to_f32_unsigned_magic((q2s >> sh) & 0x0Fu32),
                        u4_to_f32_unsigned_magic((q3s >> sh) & 0x0Fu32),
                    );
                    buf_w[(k_base + byte_i) * 16usize + mg] = fma(nv, d_vec, neg_m_vec);
                }
            }
        } else {
            load_x_tile_64x32_f32_vec4(
                x,
                &mut buf_x,
                blk,
                b_base,
                batch_u,
                vec4_cols,
                tid - 64usize,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        m_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q4k_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            if dev.profile.max_shared_mem_bytes >= 48 * 1024 {
                gemm_q4k_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales_mins.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            } else {
                gemm_q4k_wmma_64x128_w32_kernel::launch_unchecked(
                    &dev.client,
                    count,
                    CubeDim::new_1d(256),
                    qs.as_arg(),
                    scales_mins.as_f16_arg(),
                    x.as_vec4_arg(),
                    out.as_arg(),
                    batch as u32,
                    rows as u32,
                    cols as u32,
                );
            }
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 8
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q4k_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                qs.as_arg(),
                scales_mins.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if dev.supports_f16 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64_wave(batch, rows);
        unsafe {
            gemm_64x64_q4k_f16_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales_mins.as_f16_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_f16 && batch >= 8 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64(batch, rows);
        unsafe {
            gemm_64x64_q4k_f32_vec4_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_arg(),
                scales_mins.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let (count, dim) = gemm_grid(batch, rows);
    unsafe {
        gemm_q4k_soa_kernel::launch_unchecked(
            &dev.client,
            count,
            dim,
            qs.as_arg(),
            scales_mins.as_arg(),
            x.as_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

fn gemm_plane_grid(dev: &UmaDevice, rows: usize) -> (u32, u32, u32) {
    let plane_dim = dev.profile.plane_dim.max(1);
    let cube_dim = dev
        .profile
        .preferred_gemv_cube_dim(rows)
        .max(plane_dim)
        .min(dev.max_units_per_cube);
    let rows_per_cube = (cube_dim / plane_dim).max(1);
    let total_cubes = (rows as u32).div_ceil(rows_per_cube).max(1);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    (cube_dim, cubes_x, cubes_y)
}

/// Coalesced 128-bit `vec4` plane-reduced UMA-SoA `Q5_K` GEMM: each plane reads one row coalesced
/// along `K` and reuses unpacked weights across a tile of up to 4 tokens (`CUBE_POS_Z`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q5k_soa_kernel(
    qs: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let b_base = (CUBE_POS_Z as usize) * 4usize;
    let n_sub = (cols_u / 256usize) * 8usize;
    let x_v4_stride = cols_u / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let sub_base = row * n_sub;
        let x0_base = b_base * x_v4_stride;
        let x1_base = select(b_rem > 1usize, x0_base + x_v4_stride, x0_base);
        let x2_base = select(b_rem > 2usize, x0_base + 2usize * x_v4_stride, x0_base);
        let x3_base = select(b_rem > 3usize, x0_base + 3usize * x_v4_stride, x0_base);

        let mut s_idx = lane;
        while s_idx < n_sub {
            let sm = scales_mins[sub_base + s_idx];
            let qh_w = qh[sub_base + s_idx];
            let qs_v = qs[sub_base + s_idx];
            let d = unpack_f16_lo(sm);
            let m = unpack_f16_hi(sm);
            let xv_base = s_idx * 8usize;

            #[unroll]
            for wi in 0..4usize {
                let qw = qs_v.extract(wi);
                let xv0_0 = x[x0_base + xv_base + wi * 2usize];
                let xv0_1 = x[x0_base + xv_base + wi * 2usize + 1usize];
                let xv1_0 = x[x1_base + xv_base + wi * 2usize];
                let xv1_1 = x[x1_base + xv_base + wi * 2usize + 1usize];
                let xv2_0 = x[x2_base + xv_base + wi * 2usize];
                let xv2_1 = x[x2_base + xv_base + wi * 2usize + 1usize];
                let xv3_0 = x[x3_base + xv_base + wi * 2usize];
                let xv3_1 = x[x3_base + xv_base + wi * 2usize + 1usize];

                #[unroll]
                for ni in 0..4usize {
                    let sh4 = (ni * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni) as u32;
                    let qv = ((qw >> sh4) & 0x0Fu32) | (((qh_w >> hb_sh) & 1u32) << 4u32);
                    let w = d * f32::cast_from(qv) - m;
                    acc0 = fma(w, xv0_0.extract(ni), acc0);
                    acc1 = fma(w, xv1_0.extract(ni), acc1);
                    acc2 = fma(w, xv2_0.extract(ni), acc2);
                    acc3 = fma(w, xv3_0.extract(ni), acc3);
                }
                #[unroll]
                for ni in 0..4usize {
                    let sh4 = ((ni + 4usize) * 4usize) as u32;
                    let hb_sh = (wi * 8usize + ni + 4usize) as u32;
                    let qv = ((qw >> sh4) & 0x0Fu32) | (((qh_w >> hb_sh) & 1u32) << 4u32);
                    let w = d * f32::cast_from(qv) - m;
                    acc0 = fma(w, xv0_1.extract(ni), acc0);
                    acc1 = fma(w, xv1_1.extract(ni), acc1);
                    acc2 = fma(w, xv2_1.extract(ni), acc2);
                    acc3 = fma(w, xv3_1.extract(ni), acc3);
                }
            }
            s_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let o0 = b_base * rows_u + row;
        out[o0] = s0;
        if b_rem > 1usize {
            out[o0 + rows_u] = s1;
        }
        if b_rem > 2usize {
            out[o0 + 2usize * rows_u] = s2;
        }
        if b_rem > 3usize {
            out[o0 + 3usize * rows_u] = s3;
        }
    }
}

/// Coalesced 128-bit `vec4` plane-reduced UMA-SoA `Q6_K` GEMM: each plane reads one row coalesced
/// along `K` and reuses unpacked weights across a tile of up to 4 tokens (`CUBE_POS_Z`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_q6k_soa_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    cubes_x: u32,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let plane_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS;
    let row = plane_id as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let b_base = (CUBE_POS_Z as usize) * 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let x_v4_stride = cols_u / 4usize;

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    if row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let qh_base = row * n_sub;
        let sc_base = row * (n_sub / 2usize);
        let ql_base = row * (n_sub * 2usize);
        let x0_base = b_base * x_v4_stride;
        let x1_base = select(b_rem > 1usize, x0_base + x_v4_stride, x0_base);
        let x2_base = select(b_rem > 2usize, x0_base + 2usize * x_v4_stride, x0_base);
        let x3_base = select(b_rem > 3usize, x0_base + 3usize * x_v4_stride, x0_base);

        let mut s_idx = lane;
        while s_idx < n_sub {
            let sc_w = scales[sc_base + s_idx / 2usize];
            let d = select(
                (s_idx % 2usize) == 0usize,
                unpack_f16_lo(sc_w),
                unpack_f16_hi(sc_w),
            );
            let qh_w = qh[qh_base + s_idx];
            let xv_base = s_idx * 4usize;

            #[unroll]
            for wi in 0..2usize {
                let qw = ql[ql_base + s_idx * 2usize + wi];
                let xv0_0 = x[x0_base + xv_base + wi * 2usize];
                let xv0_1 = x[x0_base + xv_base + wi * 2usize + 1usize];
                let xv1_0 = x[x1_base + xv_base + wi * 2usize];
                let xv1_1 = x[x1_base + xv_base + wi * 2usize + 1usize];
                let xv2_0 = x[x2_base + xv_base + wi * 2usize];
                let xv2_1 = x[x2_base + xv_base + wi * 2usize + 1usize];
                let xv3_0 = x[x3_base + xv_base + wi * 2usize];
                let xv3_1 = x[x3_base + xv_base + wi * 2usize + 1usize];

                #[unroll]
                for ni in 0..4usize {
                    let e = wi * 8usize + ni;
                    let q_u6 = ((qw >> ((ni * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = d * (f32::cast_from(q_u6) - 32.0f32);
                    acc0 = fma(w, xv0_0.extract(ni), acc0);
                    acc1 = fma(w, xv1_0.extract(ni), acc1);
                    acc2 = fma(w, xv2_0.extract(ni), acc2);
                    acc3 = fma(w, xv3_0.extract(ni), acc3);
                }
                #[unroll]
                for ni in 0..4usize {
                    let e = wi * 8usize + ni + 4usize;
                    let q_u6 = ((qw >> (((ni + 4usize) * 4usize) as u32)) & 0x0Fu32)
                        | (((qh_w >> ((e * 2usize) as u32)) & 3u32) << 4u32);
                    let w = d * (f32::cast_from(q_u6) - 32.0f32);
                    acc0 = fma(w, xv0_1.extract(ni), acc0);
                    acc1 = fma(w, xv1_1.extract(ni), acc1);
                    acc2 = fma(w, xv2_1.extract(ni), acc2);
                    acc3 = fma(w, xv3_1.extract(ni), acc3);
                }
            }
            s_idx += stride;
        }
    }

    let s0 = plane_sum(acc0);
    let s1 = plane_sum(acc1);
    let s2 = plane_sum(acc2);
    let s3 = plane_sum(acc3);
    if UNIT_POS_PLANE == 0u32 && row < rows_u && b_base < batch_u {
        let b_rem = batch_u - b_base;
        let o0 = b_base * rows_u + row;
        out[o0] = s0;
        if b_rem > 1usize {
            out[o0 + rows_u] = s1;
        }
        if b_rem > 2usize {
            out[o0 + 2usize * rows_u] = s2;
        }
        if b_rem > 3usize {
            out[o0 + 3usize * rows_u] = s3;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q5k_soa(
    dev: &UmaDevice,
    qs: &GpuBuffer,
    qh: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    assert!(
        qs.len.is_multiple_of(4) && x.len.is_multiple_of(4) && cols >= 256,
        "gemm_q5k_soa requires vec4-aligned qs/x and cols >= 256"
    );
    let (cube_dim, cubes_x, cubes_y) = gemm_plane_grid(dev, rows);
    let cubes_z = (batch as u32).div_ceil(4).max(1);
    unsafe {
        gemm_q5k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            qs.as_vec4_arg(),
            qh.as_arg(),
            scales_mins.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

/// High-throughput `64x64x32` `vec4`-shared `f32` `Q6_K` SoA GEMM (`CubeDim = 128`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_64x64_q6k_f32_vec4_kernel(
    ql: &[u32],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let m_base = (CUBE_POS_X as usize) * BLK64_N;
    let b_base = (CUBE_POS_Y as usize) * BLK64_M;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let batch_u = batch as usize;
    let vec4_cols = cols_u / 4usize;
    let n_sub = (cols_u / 256usize) * 16usize;
    let k_tiles = n_sub / 2usize;
    let ql_stride = n_sub * 2usize;

    let mut buf_w = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);
    let mut buf_x = Shared::<[Vector<f32, Const<4>>]>::new_slice(512usize);

    let mut c0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c4 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c5 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c6 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut c7 = Vector::<f32, Const<4>>::new(0.0f32);

    let th_r = tid % 16usize;
    let th_c = tid / 16usize;
    let bg0 = th_c * 2usize;
    let bg1 = bg0 + 1usize;

    let mg = tid / 4usize;
    let kc = tid % 4usize;
    let sub_off = kc / 2usize;
    let wi = kc % 2usize;
    let qh_shift_base = (wi * 16usize) as u32;
    let gm0 = m_base + mg * 4usize;
    let gm1 = gm0 + 1usize;
    let gm2 = gm0 + 2usize;
    let gm3 = gm0 + 3usize;
    let v0 = gm0 < rows_u;
    let v1 = gm1 < rows_u;
    let v2 = gm2 < rows_u;
    let v3 = gm3 < rows_u;

    for blk in 0..k_tiles {
        if tid < 64usize {
            let sc0 = if v0 {
                scales[gm0 * k_tiles + blk]
            } else {
                0u32
            };
            let sc1 = if v1 {
                scales[gm1 * k_tiles + blk]
            } else {
                0u32
            };
            let sc2 = if v2 {
                scales[gm2 * k_tiles + blk]
            } else {
                0u32
            };
            let sc3 = if v3 {
                scales[gm3 * k_tiles + blk]
            } else {
                0u32
            };
            let d_vec = if sub_off == 0usize {
                pack_f32_vec4(
                    if v0 { unpack_f16_lo(sc0) } else { 0.0f32 },
                    if v1 { unpack_f16_lo(sc1) } else { 0.0f32 },
                    if v2 { unpack_f16_lo(sc2) } else { 0.0f32 },
                    if v3 { unpack_f16_lo(sc3) } else { 0.0f32 },
                )
            } else {
                pack_f32_vec4(
                    if v0 { unpack_f16_hi(sc0) } else { 0.0f32 },
                    if v1 { unpack_f16_hi(sc1) } else { 0.0f32 },
                    if v2 { unpack_f16_hi(sc2) } else { 0.0f32 },
                    if v3 { unpack_f16_hi(sc3) } else { 0.0f32 },
                )
            };

            let s_idx = blk * 2usize + sub_off;
            let qh0 = if v0 { qh[gm0 * n_sub + s_idx] } else { 0u32 };
            let qh1 = if v1 { qh[gm1 * n_sub + s_idx] } else { 0u32 };
            let qh2 = if v2 { qh[gm2 * n_sub + s_idx] } else { 0u32 };
            let qh3 = if v3 { qh[gm3 * n_sub + s_idx] } else { 0u32 };

            let ql_idx = s_idx * 2usize + wi;
            let ql0 = if v0 {
                ql[gm0 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql1 = if v1 {
                ql[gm1 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql2 = if v2 {
                ql[gm2 * ql_stride + ql_idx]
            } else {
                0u32
            };
            let ql3 = if v3 {
                ql[gm3 * ql_stride + ql_idx]
            } else {
                0u32
            };

            let k_base = kc * 8usize;
            #[unroll]
            for w_i in 0..8usize {
                let l_sh = (w_i * 4usize) as u32;
                let h_sh = qh_shift_base + (w_i * 2usize) as u32;
                let q0 = ((ql0 >> l_sh) & 0x0Fu32) | (((qh0 >> h_sh) & 0x03u32) << 4u32);
                let q1 = ((ql1 >> l_sh) & 0x0Fu32) | (((qh1 >> h_sh) & 0x03u32) << 4u32);
                let q2 = ((ql2 >> l_sh) & 0x0Fu32) | (((qh2 >> h_sh) & 0x03u32) << 4u32);
                let q3 = ((ql3 >> l_sh) & 0x0Fu32) | (((qh3 >> h_sh) & 0x03u32) << 4u32);
                let wv = pack_f32_vec4(
                    u6_to_f32_signed_magic(q0),
                    u6_to_f32_signed_magic(q1),
                    u6_to_f32_signed_magic(q2),
                    u6_to_f32_signed_magic(q3),
                );
                buf_w[(k_base + w_i) * 16usize + mg] = wv * d_vec;
            }
        } else {
            load_x_tile_64x32_f32_vec4(
                x,
                &mut buf_x,
                blk,
                b_base,
                batch_u,
                vec4_cols,
                tid - 64usize,
            );
        }
        sync_cube();

        let mut k = 0usize;
        while k < BLK64_K {
            #[unroll]
            for dk in 0..4usize {
                let kk = k + dk;
                let wv = buf_w[kk * 16usize + th_r];
                let x0 = buf_x[kk * 16usize + bg0];
                let x1 = buf_x[kk * 16usize + bg1];
                c0 = fma(wv, Vector::new(x0.extract(0usize)), c0);
                c1 = fma(wv, Vector::new(x0.extract(1usize)), c1);
                c2 = fma(wv, Vector::new(x0.extract(2usize)), c2);
                c3 = fma(wv, Vector::new(x0.extract(3usize)), c3);
                c4 = fma(wv, Vector::new(x1.extract(0usize)), c4);
                c5 = fma(wv, Vector::new(x1.extract(1usize)), c5);
                c6 = fma(wv, Vector::new(x1.extract(2usize)), c6);
                c7 = fma(wv, Vector::new(x1.extract(3usize)), c7);
            }
            k += 4usize;
        }
        sync_cube();
    }

    store_tile_64x64(
        out,
        b_base + th_c * 8usize,
        m_base + th_r * 4usize,
        batch_u,
        rows_u,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_q6k_soa(
    dev: &UmaDevice,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) {
    assert!(
        x.len.is_multiple_of(4) && cols >= 256,
        "gemm_q6k_soa requires vec4-aligned x and cols >= 256"
    );
    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(128) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q6k_wmma_64x128_bk64_w32_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if !dev.supports_cmma_f16_f32
        && dev.supports_cmma8_f16_f32
        && dev.profile.plane_dim == 32
        && batch >= 16
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
    {
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);
        unsafe {
            gemm_q6k_cmma8_64x64_metal_kernel::launch_unchecked(
                &dev.client,
                count,
                CubeDim::new_1d(256),
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    if batch >= 8 && cols.is_multiple_of(256) && x.len.is_multiple_of(4) {
        let (count, dim) = gemm_grid_64x64(batch, rows);
        unsafe {
            gemm_64x64_q6k_f32_vec4_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                ql.as_arg(),
                qh.as_arg(),
                scales.as_arg(),
                x.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
            );
        }
        dev.record_launch();
        return;
    }
    let (cube_dim, cubes_x, cubes_y) = gemm_plane_grid(dev, rows);
    let cubes_z = (batch as u32).div_ceil(4).max(1);
    unsafe {
        gemm_q6k_soa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, cubes_z),
            CubeDim::new_1d(cube_dim),
            ql.as_arg(),
            qh.as_arg(),
            scales.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            batch as u32,
            rows as u32,
            cols as u32,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[cfg(test)]
mod tests {
    use super::swizzle_tile_index;

    #[test]
    fn swizzle_tile_packed_is_bijection_and_uses_group8() {
        for &(m_tiles, n_tiles) in &[(1usize, 10usize), (2, 4), (4, 6), (5, 8), (7, 19), (13, 33)] {
            let total = m_tiles * n_tiles;
            let mut seen = vec![false; total];
            for by in 0..m_tiles {
                for bx in 0..n_tiles {
                    let lin = swizzle_tile_index(bx, by, n_tiles, m_tiles);
                    assert!(lin < total, "oob lin={lin} total={total}");
                    assert!(!seen[lin], "duplicate tile {lin} at ({bx},{by})");
                    seen[lin] = true;
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
        // Verify GroupSize=8 grouping keeps first 8*m_tiles launches inside tn in 0..8.
        let (m, n) = (4usize, 19usize);
        for linear in 0..(m * 8) {
            let bx = linear % n;
            let by = linear / n;
            let lin = swizzle_tile_index(bx, by, n, m);
            let tn = lin % n;
            assert!(tn < 8, "expected first GroupSize=8 block tn<8, got {tn}");
        }
    }
}
