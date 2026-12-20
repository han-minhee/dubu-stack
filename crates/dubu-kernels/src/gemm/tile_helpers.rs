#[allow(unused_imports)]
use super::cmma_i8::*;
#[allow(unused_imports)]
use super::cmma8_metal::*;
#[allow(unused_imports)]
use super::f32_f16::*;
#[allow(unused_imports)]
use super::kquants::*;
#[allow(unused_imports)]
use super::wmma_q8::*;

use crate::fp16_util::{sign_extend_i8, unpack_f16_hi, unpack_f16_lo};
use half::f16;

#[allow(unused_imports)]
use super::*;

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
pub(super) fn load_w_tile_vec4_f32(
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
pub(super) fn load_w_tile_vec4_f32_128t(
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
pub(super) fn pack_f16_vec4(a: f16, b: f16, c: f16, d: f16) -> Vector<f16, Const<4>> {
    let mut v = Vector::<f16, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_col4_f32(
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
pub(super) fn store_tile_64x64_f32(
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
pub(super) fn load_x_tile_64x32_f16(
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
pub(super) fn store_col4_f16(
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
pub(super) fn store_tile_64x64_f16(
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

pub(super) fn gemm_grid(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(TILE_N as u32);
    let cy = (batch as u32).div_ceil(TILE_M as u32);
    (
        CubeCount::Static(cx, cy, 1),
        CubeDim::new_2d(TILE_N as u32, TILE_M as u32),
    )
}

pub(super) fn gemm_grid_32x32(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(BLK_N as u32);
    let cy = (batch as u32).div_ceil(BLK_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_2d(16, 16))
}

pub(super) fn gemm_grid_64x64(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(BLK64_N as u32);
    let cy = (batch as u32).div_ceil(BLK64_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(128))
}

pub(super) fn gemm_grid_32x64_wave(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(32u32);
    let cy = (batch as u32).div_ceil(BLK64_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(64))
}

pub(super) fn gemm_grid_64x64_wave(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(BLK64_N as u32);
    let cy = (batch as u32).div_ceil(BLK64_M as u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(64))
}

pub(super) fn gemm_grid_32x32_wave(batch: usize, rows: usize) -> (CubeCount, CubeDim) {
    let cx = (rows as u32).div_ceil(32u32);
    let cy = (batch as u32).div_ceil(32u32);
    (CubeCount::Static(cx, cy, 1), CubeDim::new_1d(64))
}
