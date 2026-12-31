//! Native Q8_0 projections for x86 CPUs. Keep the weights in CubeCL's SoA storage.
use super::{Device, GpuBuffer};
use cubecl::cpu::compute::server::CpuServer;
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::sync::OnceLock;

#[allow(clippy::too_many_arguments)]
pub(super) fn try_linear(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    q_stride: usize,
    s_stride: usize,
    batch: usize,
) -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if dev.profile.backend_name != "cpu"
        || !(1..=512).contains(&batch)
        || rows < 8
        // For tiny decode and prompt matrices, fetching three resources
        // separately costs more than the CubeCL CPU projection.
        || (batch <= 8 && rows.saturating_mul(cols) <= 8192)
        || cols < 32
        || !cols.is_multiple_of(32)
        || !*ENABLED.get_or_init(|| {
            std::env::var("DUBU_CPU_Q8").as_deref() != Ok("0")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        })
        || dev.is_capturing()
        || q_stride < cols / 4
        || s_stride < cols.div_ceil(64)
        || rows > qs.len / q_stride
        || rows > scales.len / s_stride
        || rows > out.len / batch
        || cols > x.len / batch
    {
        return false;
    }
    // Resource access runs pending CPU work. Keep the three allocations live
    // until all workers finish, including when the output aliases an input.
    let resource = |b: &GpuBuffer| dev.client.get_resource::<CpuServer>(b.handle.clone());
    let (Ok(input), Ok(q), Ok(s)) = (resource(x), resource(qs), resource(scales)) else {
        return false;
    };
    let Ok(values) = bytemuck::try_cast_slice::<u8, f32>(input.resource().read()) else {
        return false;
    };
    let matrix = Matrix {
        q: q.resource().read(),
        s: s.resource().read(),
        q_stride: q_stride * 4,
        s_stride: s_stride * 4,
        cols,
    };
    let mut result = vec![0.0; batch * rows];
    matrix.project(
        &values[..batch * cols],
        &mut result,
        rows,
        is_x86_feature_detected!("avx512f"),
    );
    drop((input, q, s));
    dev.client.write(
        &out.slice_elems(0, result.len()).handle,
        cubecl::bytes::Bytes::from_elems(result),
    );
    dev.record_launch();
    true
}

struct Matrix<'a> {
    q: &'a [u8],
    s: &'a [u8],
    q_stride: usize,
    s_stride: usize,
    cols: usize,
}

impl Matrix<'_> {
    fn project(&self, input: &[f32], out: &mut [f32], rows: usize, wide: bool) {
        let batch = input.len() / self.cols;
        let mut tile = Vec::new();
        let mut b = 0;
        while b < batch {
            let x = &input[b * self.cols..];
            let y = &mut out[b * rows..];
            // AVX-512 has space for twice as many accumulators as AVX2.
            let n = match batch - b {
                8.. if wide => self.tile::<8>(x, y, rows, wide, &mut tile),
                4.. => self.tile::<4>(x, y, rows, wide, &mut tile),
                2.. => self.tile::<2>(x, y, rows, wide, &mut tile),
                _ => {
                    self.compute(x, y.as_chunks_mut::<1>().0, wide);
                    1
                }
            };
            b += n;
        }
    }

    fn tile<const B: usize>(
        &self,
        x: &[f32],
        y: &mut [f32],
        rows: usize,
        wide: bool,
        scratch: &mut Vec<f32>,
    ) -> usize {
        scratch.resize(rows * B, 0.);
        let tile = scratch.as_chunks_mut::<B>().0;
        self.compute(x, tile, wide);
        for (i, dst) in y[..B * rows].chunks_exact_mut(rows).enumerate() {
            for (v, row) in dst.iter_mut().zip(tile.iter()) {
                *v = row[i];
            }
        }
        B
    }

    fn compute<const B: usize>(&self, x: &[f32], out: &mut [[f32; B]], wide: bool) {
        let cols = self.cols;
        assert!(x.len() >= cols * B);
        out.par_iter_mut()
            .with_min_len(64.max(32768 / cols))
            .enumerate()
            .for_each(|(r, y)| {
                let q = &self.q[r * self.q_stride..][..cols];
                let s = &self.s[r * self.s_stride..][..cols / 16];
                // SAFETY: dispatch checked the ISA. Each 32-byte weight block has
                // one half scale and 32 corresponding f32s in each input row.
                *y = unsafe {
                    if wide {
                        dot512(q, s, x)
                    } else {
                        dot256(q, s, x)
                    }
                };
            });
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot256<const B: usize>(q: &[u8], s: &[u8], x: &[f32]) -> [f32; B] {
    if B >= 2 {
        // 2 accumulators per lane keep B=4 at 8 live YMM registers (no AVX2 stack spills).
        let mut acc = [[_mm256_setzero_ps(); 2]; B];
        for (k, block) in q.as_chunks::<32>().0.iter().enumerate() {
            let d = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]);
            let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d))));
            for i in 0..4 {
                // SAFETY: four 8-byte loads partition the block. The caller
                // supplies B complete input rows with the same width as q.
                unsafe {
                    let bytes = _mm_loadl_epi64(block.as_ptr().add(i * 8).cast());
                    let w = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)));
                    let slot = i & 1;
                    for (b, a) in acc.iter_mut().enumerate() {
                        let v = _mm256_loadu_ps(x.as_ptr().add(b * q.len() + k * 32 + i * 8));
                        a[slot] = _mm256_fmadd_ps(w, v, a[slot]);
                    }
                }
            }
        }
        return acc.map(|a| {
            let v = _mm256_add_ps(a[0], a[1]);
            let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<0x55>(v, v)))
        });
    }
    let mut acc = [[_mm256_setzero_ps(); 4]; B];
    for (k, block) in q.as_chunks::<32>().0.iter().enumerate() {
        let d = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]);
        let scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d))));
        for i in 0..4 {
            // SAFETY: four 8-byte loads partition the block. The caller
            // supplies B complete input rows with the same width as q.
            unsafe {
                let bytes = _mm_loadl_epi64(block.as_ptr().add(i * 8).cast());
                let w = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)));
                for (b, a) in acc.iter_mut().enumerate() {
                    let v = _mm256_loadu_ps(x.as_ptr().add(b * q.len() + k * 32 + i * 8));
                    a[i] = _mm256_fmadd_ps(w, v, a[i]);
                }
            }
        }
    }
    acc.map(|a| {
        let v = _mm256_add_ps(_mm256_add_ps(a[0], a[2]), _mm256_add_ps(a[1], a[3]));
        let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<0x55>(v, v)))
    })
}

#[target_feature(enable = "avx512f,f16c")]
unsafe fn dot512<const B: usize>(q: &[u8], s: &[u8], x: &[f32]) -> [f32; B] {
    let mut acc = [[_mm512_setzero_ps(); 2]; B];
    for (k, block) in q.as_chunks::<32>().0.iter().enumerate() {
        let d = u16::from_le_bytes([s[k * 2], s[k * 2 + 1]]);
        let scale = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(d)))));
        for i in 0..2 {
            // SAFETY: two 16-byte loads partition the block. Input bounds
            // follow from the same B-row contract as dot256.
            unsafe {
                let bytes = _mm_loadu_si128(block.as_ptr().add(i * 16).cast());
                let w = _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)));
                for (b, a) in acc.iter_mut().enumerate() {
                    let v = _mm512_loadu_ps(x.as_ptr().add(b * q.len() + k * 32 + i * 16));
                    a[i] = _mm512_fmadd_ps(w, v, a[i]);
                }
            }
        }
    }
    acc.map(|a| _mm512_reduce_add_ps(_mm512_add_ps(a[0], a[1])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::BackendPreference;
    use half::f16;

    #[test]
    fn cpu_q8_padded_rows_and_batch_tails() {
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c"))
        {
            return;
        }
        let dev = Device::init(BackendPreference::Cpu).unwrap();
        let (rows, cols, batch) = (131, 96, 15);
        let (qs, ss) = (cols + 16, 12);
        let q: Vec<u8> = (0..rows * qs).map(|i| (i * 37) as u8).collect();
        let s: Vec<u16> = (0..rows * ss / 2)
            .map(|i| f16::from_f32((i % 13) as f32 / 100.).to_bits())
            .collect();
        let x: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.23).sin()).collect();
        let expected: Vec<f32> = x
            .chunks_exact(cols)
            .flat_map(|v| {
                (0..rows)
                    .map(|r| {
                        v.iter()
                            .enumerate()
                            .map(|(i, &a)| {
                                a * f32::from(q[r * qs + i] as i8)
                                    * f16::from_bits(s[r * ss / 2 + i / 32]).to_f32()
                            })
                            .sum::<f32>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let matrix = Matrix {
            q: &q,
            s: bytemuck::cast_slice(&s),
            q_stride: qs,
            s_stride: ss,
            cols,
        };
        let mut y = vec![0.; expected.len()];
        matrix.project(&x, &mut y, rows, false);
        let check = |y: &[f32]| {
            for (&a, &b) in y.iter().zip(&expected) {
                assert!((a - b).abs() < 2e-4, "{a} vs {b}");
            }
        };
        check(&y);
        if std::env::var("DUBU_CPU_Q8").as_deref() == Ok("0") {
            return;
        }
        let out = dev.create_f32(&vec![-1.; y.len() + 2]);
        let mut padded = vec![f32::NAN];
        padded.extend_from_slice(&x);
        padded.push(f32::NAN);
        assert!(try_linear(
            &dev,
            &dev.create_u32(bytemuck::cast_slice(&q)),
            &dev.create_u32(bytemuck::cast_slice(&s)),
            &dev.create_f32(&padded).slice_elems(1, x.len()),
            &out.slice_elems(1, y.len()),
            rows,
            cols,
            qs / 4,
            ss / 4,
            batch
        ));
        let got = dev.read_f32(&out).unwrap();
        assert_eq!(got[0], -1.);
        assert_eq!(got[y.len() + 1], -1.);
        check(&got[1..=y.len()]);
    }

    #[test]
    #[ignore = "CPU bandwidth benchmark, run in release mode with --ignored --nocapture"]
    fn cpu_q8_bandwidth() {
        use std::hint::black_box;
        use std::time::Instant;

        assert!(
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        );
        let wide = is_x86_feature_detected!("avx512f");
        // Qwen3 0.6B output projection, larger than the last-level cache.
        let (rows, cols) = (151_936, 1024);
        let q = vec![7u8; rows * cols];
        let s = vec![52u8; rows * cols / 16];
        let matrix = Matrix {
            q: &q,
            s: &s,
            q_stride: cols,
            s_stride: cols / 16,
            cols,
        };
        let x = vec![0.25; cols];
        let mut y = vec![0.; rows];
        let mut samples = [[0.0; 21]; 2];
        for round in 0..=21 {
            for i in 0..2 {
                let mode = (round + i) % 2;
                let start = Instant::now();
                if mode == 0 {
                    let sum: u64 = q
                        .par_chunks(65536)
                        .chain(s.par_chunks(65536))
                        .map(|chunk| {
                            chunk
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .fold(0u64, |a, &v| a.wrapping_add(u64::from_le_bytes(v)))
                        })
                        .reduce(|| 0, u64::wrapping_add);
                    black_box(sum);
                } else {
                    matrix.project(&x, &mut y, rows, wide);
                    black_box(&y);
                }
                if round > 0 {
                    samples[mode][round - 1] =
                        (q.len() + s.len()) as f64 / start.elapsed().as_nanos() as f64;
                }
            }
        }
        for sample in &mut samples {
            sample.sort_by(f64::total_cmp);
        }
        println!(
            "{} workers, AVX-512F {wide}, median streaming {:.2} GB/s, Q8_0 GEMV {:.2} GB/s",
            rayon::current_num_threads(),
            samples[0][10],
            samples[1][10]
        );
    }
}
