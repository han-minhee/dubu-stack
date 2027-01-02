use crate::npu::error::{NpuError, Result};

use super::bfp16::{
    BFP16_BLOCK_COLS, BFP16_COLUMNS, BFP16_CORE_ROWS, BFP16_CT_RTP_ADDR, BFP16_KC_DOUBLE,
    BFP16_KC_SINGLE, BFP16_MAX_ROUNDS, BFP16_MT_BD_BASE, BFP16_MT_BD_STRIDE, BFP16_MT_CHUNK_HI,
    BFP16_MT_CHUNK_LO, BFP16_MT_HI_BD, BFP16_MT_HI_PANEL_BD, BFP16_MT_LO_BD, BFP16_MT_LO_PANEL_BD,
    BFP16_MT_LOCK_BASE, BFP16_MT_LOCK_STRIDE, BFP16_MT_MM2S0_QUEUE, BFP16_MT_MM2S1_QUEUE,
    BFP16_MT_OWN_LOCK, BFP16_MT_OWN_WORDS, BFP16_MT_PANEL_ADDR, BFP16_MT_PANEL_CONS,
    BFP16_MT_PANEL_PROD, BFP16_MT_RING_FREE, BFP16_MT_RING_HI, BFP16_MT_RING_LO, BFP16_MT_S2MM0_BD,
    BFP16_MT_S2MM0_QUEUE, BFP16_ROUND_ROWS, BFP16_W_CHUNK_WORDS, BFP16_W_HALF_WORDS,
    BFP16_X_BLOCK_WORDS,
};

/// Pure-Rust AIE2P (XDNA 2) transaction builder matching `npu_instr_utils.hpp`.
struct NpuTxBuilder {
    words: Vec<u32>,
    cmd_count: u32,
}

impl NpuTxBuilder {
    const XAIE_IO_WRITE: u32 = 0;
    const XAIE_IO_BLOCKWRITE: u32 = 1;
    const XAIE_IO_MASKWRITE: u32 = 3;
    const XAIE_IO_CUSTOM_OP_TCT: u32 = 0x80;
    const XAIE_IO_CUSTOM_OP_DDR_PATCH: u32 = 0x81;

    fn new() -> Self {
        Self {
            // 4-word header filled in finish()
            words: vec![0, 0, 0, 0],
            cmd_count: 0,
        }
    }

    fn rtp_write(&mut self, row: u32, col: u32, addr: u32, val: u32) {
        self.words.push(Self::XAIE_IO_WRITE);
        self.words.push(0);
        self.words.push((row << 20) | (col << 25) | addr);
        self.words.push(0);
        self.words.push(val);
        self.words.push(6 << 2);
        self.cmd_count += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn dma_memcpy_nd(
        &mut self,
        arg_idx: u32,
        is_mm2s: bool,
        col: u32,
        bd_id: u32,
        ch_id: u32,
        offset_words: u32,
        size: [u32; 4],
        stride: [u32; 4],
        packet_id: Option<u32>,
        issue_token: bool,
        cache_flag: u32,
    ) {
        let is_linear = size[1] == 1 && size[2] == 1;
        let buffer_length = size[3] * size[2] * size[1];
        let (d0_s, d0_st, d1_s, d1_st, d2_st) = if is_linear {
            (0, 1, 0, 1, 1)
        } else {
            (
                size[3],
                if size[3] != 1 { stride[3] } else { 1 },
                size[2],
                if size[2] != 1 { stride[2] } else { 1 },
                if size[1] != 1 { stride[1] } else { 1 },
            )
        };
        let (iter_size, iter_stride) = if is_linear || size[0] <= 1 || stride[0] == 0 {
            (1, 1)
        } else {
            (size[0], stride[0])
        };
        let pkt = match packet_id {
            Some(pid) => (1u32 << 30) | (pid << 19),
            None => 0,
        };
        self.words.push(Self::XAIE_IO_BLOCKWRITE);
        self.words.push(0);
        self.words.push((col << 25) | (bd_id << 5) | 0x1D000);
        self.words.push(12 * 4);
        self.words.push(buffer_length);
        self.words.push(0);
        self.words.push(pkt);
        self.words.push((d0_s << 20) | (d0_st - 1));
        self.words.push(0xC000_0000 | (d1_s << 20) | (d1_st - 1));
        self.words.push((cache_flag << 24) | (d2_st - 1));
        self.words.push(((iter_size - 1) << 20) | (iter_stride - 1));
        self.words.push(1u32 << 25);
        self.cmd_count += 1;

        self.words.push(Self::XAIE_IO_CUSTOM_OP_DDR_PATCH);
        self.words.push(12 << 2);
        self.words.push(0);
        self.words.push(0);
        self.words.push(0);
        self.words.push(0);
        self.words.push((col << 25) | (bd_id << 5) | 0x1D004);
        self.words.push(0);
        self.words.push(arg_idx);
        self.words.push(0);
        self.words.push(offset_words * 4);
        self.words.push(0);
        self.cmd_count += 1;

        if issue_token {
            let dir = u32::from(is_mm2s);
            self.words.push(Self::XAIE_IO_MASKWRITE);
            self.words.push(0);
            self.words
                .push(0x1D200 + ch_id * 0x08 + 0x10 * dir + (col << 25));
            self.words.push(0);
            self.words.push(15u32 << 8); // shm_control_packet_id = 15
            self.words.push(0x0000_1F00);
            self.words.push(7 << 2);
            self.cmd_count += 1;
        }

        let dir = u32::from(is_mm2s);
        let reg_addr =
            0x1D204 + if dir != 0 { 0x10 } else { 0 } + if ch_id == 1 { 0x08 } else { 0 };
        let qval = (bd_id & 0xF) | (((size[0] - 1) & 0xFF) << 16) | (u32::from(issue_token) << 31);
        self.words.push(Self::XAIE_IO_WRITE);
        self.words.push(0);
        self.words.push((col << 25) | reg_addr);
        self.words.push(0);
        self.words.push(qval);
        self.words.push(6 << 2);
        self.cmd_count += 1;
    }

    fn dma_wait_s2mm(&mut self, col: u32, ch_id: u32) {
        self.words.push(Self::XAIE_IO_CUSTOM_OP_TCT);
        self.words.push(4 << 2);
        self.words.push(col << 16);
        self.words.push((ch_id << 24) | 0x1_0100);
        self.cmd_count += 1;
    }

    fn finish(mut self) -> Vec<u32> {
        let lines = self.words.len() as u32;
        // device_npu2: major=0, minor=1, dev_gen=4, rows=6, cols=8, mem_tile_rows=1
        self.words[0] = (6 << 24) | (4 << 16) | (1 << 8);
        self.words[1] = (1 << 8) | 8;
        self.words[2] = self.cmd_count;
        self.words[3] = lines << 2;
        self.words
    }
}

#[inline]
fn mt_lock_word(acq_id: u32, acq_ge: i32, rel_id: u32, rel_val: i32) -> u32 {
    (1u32 << 31)
        | (((rel_val & 0x7F) as u32) << 24)
        | ((BFP16_MT_OWN_LOCK + rel_id) << 16)
        | (1u32 << 15)
        | ((((-acq_ge) & 0x7F) as u32) << 8)
        | (BFP16_MT_OWN_LOCK + acq_id)
}
#[inline]
fn mt_release_word(rel_id: u32, rel_val: i32) -> u32 {
    (1u32 << 31) | (((rel_val & 0x7F) as u32) << 24) | ((BFP16_MT_OWN_LOCK + rel_id) << 16)
}
#[inline]
fn mt_acquire_word(acq_id: u32, acq_ge: i32) -> u32 {
    (1u32 << 31) | (1u32 << 15) | ((((-acq_ge) & 0x7F) as u32) << 8) | (BFP16_MT_OWN_LOCK + acq_id)
}
#[inline]
fn mt_dim(wrap: u32, stride: u32) -> u32 {
    (wrap << 17) | (stride - 1)
}
#[inline]
fn mt_iter(wrap: u32, stride: u32) -> u32 {
    ((wrap - 1) << 17) | (stride - 1)
}
#[inline]
fn mt_bd_word(bd: u32, w: u32) -> u32 {
    BFP16_MT_BD_BASE + BFP16_MT_BD_STRIDE * bd + 4 * w
}

/// Generate an AIE2P (`audio_gemm.xclbin`) transaction sequence for `Y = X W^T`.
/// Arguments: `arg0 = Y (bf16)`, `arg1 = X (bfp16ebs8)`, `arg2 = W (bfp16ebs8 + bias)`.
pub fn gen_bfp16_gemm_seq(rounds: u32, kc: u32, nb: u32, ldy: u32) -> Result<Vec<u32>> {
    if rounds == 0 || rounds > BFP16_MAX_ROUNDS as u32 {
        return Err(NpuError::CompileFailed(format!(
            "bfp16_gemm rounds {rounds} out of 1..={BFP16_MAX_ROUNDS}"
        )));
    }
    if kc == 0 || nb == 0 || !ldy.is_multiple_of(2) || ldy < (BFP16_BLOCK_COLS as u32) * nb {
        return Err(NpuError::CompileFailed(format!(
            "invalid bfp16_gemm shape: rounds={rounds} kc={kc} nb={nb} ldy={ldy}"
        )));
    }
    let stream = kc > BFP16_KC_SINGLE;
    if stream && (!kc.is_multiple_of(4) || kc * rounds > 256) {
        return Err(NpuError::CompileFailed(format!(
            "streamed bfp16_gemm requires kc%4==0 and kc*rounds<=256 (got kc={kc}, rounds={rounds})"
        )));
    }
    let hybrid = !stream && kc <= BFP16_KC_DOUBLE;
    let two_panels = !stream && kc <= BFP16_KC_DOUBLE;
    let panel_words = kc * (BFP16_W_CHUNK_WORDS as u32);
    let slots = if (kc * rounds).is_multiple_of(8) {
        8
    } else {
        4
    };
    let w_half = BFP16_W_HALF_WORDS as u32;
    let w_chunk = BFP16_W_CHUNK_WORDS as u32;
    let x_blk = BFP16_X_BLOCK_WORDS as u32;

    let mut tx = NpuTxBuilder::new();
    for row in 2u32..6 {
        for col in 0u32..(BFP16_COLUMNS as u32) {
            tx.rtp_write(row, col, BFP16_CT_RTP_ADDR, kc);
            tx.rtp_write(row, col, BFP16_CT_RTP_ADDR + 4, rounds * nb);
            tx.rtp_write(row, col, BFP16_CT_RTP_ADDR + 8, 0);
        }
    }

    for col in 0u32..(BFP16_COLUMNS as u32) {
        if stream {
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_RING_FREE,
                slots,
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_RING_LO,
                0,
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_RING_HI,
                0,
            );
            let base = BFP16_MT_OWN_WORDS + BFP16_MT_PANEL_ADDR[0] / 4;
            let it = mt_iter(slots, w_chunk);
            let fill = [
                w_chunk,
                base,
                0,
                0,
                0,
                0,
                it,
                mt_lock_word(BFP16_MT_RING_FREE, 1, BFP16_MT_RING_LO, 1),
            ];
            let lo = [
                w_half,
                base,
                0,
                0,
                0,
                0,
                it,
                mt_lock_word(BFP16_MT_RING_LO, 1, BFP16_MT_RING_HI, 1),
            ];
            let hi = [
                w_half,
                base + w_half,
                0,
                0,
                0,
                0,
                it,
                mt_lock_word(BFP16_MT_RING_HI, 1, BFP16_MT_RING_FREE, 1),
            ];
            for w in 0..8u32 {
                tx.rtp_write(
                    1,
                    col,
                    mt_bd_word(BFP16_MT_S2MM0_BD[0], w),
                    fill[w as usize],
                );
                tx.rtp_write(1, col, mt_bd_word(BFP16_MT_LO_BD[0], w), lo[w as usize]);
                tx.rtp_write(1, col, mt_bd_word(BFP16_MT_HI_BD[0], w), hi[w as usize]);
            }
            continue;
        }
        if hybrid {
            for b in 0..2usize {
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_CHUNK_LO[b],
                    0,
                );
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_CHUNK_HI[b],
                    0,
                );
                let base = BFP16_MT_OWN_WORDS + BFP16_MT_PANEL_ADDR[b] / 4;
                let it = mt_iter(kc, w_chunk);
                let fill = [
                    w_chunk,
                    base,
                    0,
                    0,
                    0,
                    0,
                    it,
                    mt_release_word(BFP16_MT_CHUNK_LO[b], 1),
                ];
                let lo = [
                    w_half,
                    base,
                    0,
                    0,
                    0,
                    0,
                    it,
                    mt_lock_word(BFP16_MT_CHUNK_LO[b], 1, BFP16_MT_CHUNK_HI[b], 1),
                ];
                let hi = [
                    w_half,
                    base + w_half,
                    0,
                    0,
                    0,
                    0,
                    it,
                    mt_acquire_word(BFP16_MT_CHUNK_HI[b], 1),
                ];
                for w in 0..8u32 {
                    tx.rtp_write(
                        1,
                        col,
                        mt_bd_word(BFP16_MT_S2MM0_BD[b], w),
                        fill[w as usize],
                    );
                    tx.rtp_write(1, col, mt_bd_word(BFP16_MT_LO_BD[b], w), lo[w as usize]);
                    tx.rtp_write(1, col, mt_bd_word(BFP16_MT_HI_BD[b], w), hi[w as usize]);
                }
                if rounds > 1 {
                    for h in 0..2u32 {
                        let send = [
                            kc * w_half,
                            base + h * w_half,
                            mt_dim(584, 1),
                            mt_dim(4, 584),
                            mt_dim(kc, w_chunk),
                            0,
                            0,
                            1u32 << 31,
                        ];
                        let bd = if h != 0 {
                            BFP16_MT_HI_PANEL_BD[b]
                        } else {
                            BFP16_MT_LO_PANEL_BD[b]
                        };
                        for w in 0..8u32 {
                            tx.rtp_write(1, col, mt_bd_word(bd, w), send[w as usize]);
                        }
                    }
                }
            }
            continue;
        }
        let n_panels = if two_panels { 2 } else { 1 };
        for b in 0..n_panels {
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_PANEL_PROD[b],
                2 * rounds,
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_PANEL_CONS[b],
                0,
            );
            let base = BFP16_MT_OWN_WORDS + BFP16_MT_PANEL_ADDR[b] / 4;
            let fill = [
                panel_words,
                base,
                0,
                0,
                0,
                0,
                0,
                mt_lock_word(
                    BFP16_MT_PANEL_PROD[b],
                    (2 * rounds) as i32,
                    BFP16_MT_PANEL_CONS[b],
                    (2 * rounds) as i32,
                ),
            ];
            for w in 0..8u32 {
                tx.rtp_write(
                    1,
                    col,
                    mt_bd_word(BFP16_MT_S2MM0_BD[b], w),
                    fill[w as usize],
                );
            }
            for h in 0..2u32 {
                let send = [
                    kc * w_half,
                    base + h * w_half,
                    mt_dim(584, 1),
                    mt_dim(4, 584),
                    mt_dim(kc, w_chunk),
                    0,
                    0,
                    mt_lock_word(BFP16_MT_PANEL_CONS[b], 1, BFP16_MT_PANEL_PROD[b], 1),
                ];
                let bd = if h != 0 {
                    BFP16_MT_HI_BD[b]
                } else {
                    BFP16_MT_LO_BD[b]
                };
                for w in 0..8u32 {
                    tx.rtp_write(1, col, mt_bd_word(bd, w), send[w as usize]);
                }
            }
        }
    }

    for j in 0..nb {
        let b = if two_panels { (j & 1) as usize } else { 0 };
        let o = (j & 1) * 4;
        let fills = if stream {
            kc * rounds
        } else if hybrid {
            kc
        } else {
            1
        };
        let sends = if stream {
            kc * rounds
        } else if hybrid {
            kc
        } else {
            rounds
        };
        for col in 0u32..(BFP16_COLUMNS as u32) {
            tx.rtp_write(
                1,
                col,
                BFP16_MT_S2MM0_QUEUE,
                ((fills - 1) << 16) | BFP16_MT_S2MM0_BD[b],
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_MM2S0_QUEUE,
                ((sends - 1) << 16) | BFP16_MT_LO_BD[b],
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_MM2S1_QUEUE,
                ((sends - 1) << 16) | BFP16_MT_HI_BD[b],
            );
            if hybrid && rounds > 1 {
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_MM2S0_QUEUE,
                    ((rounds - 2) << 16) | BFP16_MT_LO_PANEL_BD[b],
                );
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_MM2S1_QUEUE,
                    ((rounds - 2) << 16) | BFP16_MT_HI_PANEL_BD[b],
                );
            }
        }
        for col in 0u32..(BFP16_COLUMNS as u32) {
            tx.dma_memcpy_nd(
                2,
                true,
                col,
                o,
                0,
                (j * (BFP16_COLUMNS as u32) + col) * panel_words,
                [if stream { rounds } else { 1 }, 1, 1, panel_words],
                [0, 0, 0, 1],
                None,
                false,
                0x0E,
            );
            tx.dma_memcpy_nd(
                0,
                false,
                col,
                2 + o,
                0,
                (j * (BFP16_BLOCK_COLS as u32) + 128 * col) / 2,
                [rounds, 1, BFP16_ROUND_ROWS as u32, 64],
                [128 * ldy, 0, ldy / 2, 1],
                None,
                true,
                0x02,
            );
        }
        for r in 0u32..(BFP16_CORE_ROWS as u32) {
            tx.dma_memcpy_nd(
                1,
                true,
                r,
                1 + o,
                1,
                4 * r * kc * x_blk,
                [rounds, kc, 4, x_blk],
                [16 * kc * x_blk, x_blk, kc * x_blk, 1],
                None,
                false,
                0x02,
            );
        }
        if j > 0 {
            for col in 0u32..(BFP16_COLUMNS as u32) {
                tx.dma_wait_s2mm(col, 0);
            }
        }
    }
    for col in 0u32..(BFP16_COLUMNS as u32) {
        tx.dma_wait_s2mm(col, 0);
    }
    Ok(tx.finish())
}
