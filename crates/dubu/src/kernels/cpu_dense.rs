//! Dense CPU projections for host media layers and CubeCL CPU buffers.
pub(crate) fn linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    if out.is_empty() {
        return;
    }
    assert!(rows > 0 && out.len().is_multiple_of(rows));
    let batch = out.len() / rows;
    assert!(w.len() >= rows * cols && x.len() >= batch * cols);
    assert!(bias.is_none_or(|b| b.len() >= rows));
    #[cfg(target_arch = "x86_64")]
    if native::enabled(rows, cols, batch) {
        native::project::<{ native::F32 }>(x, bytemuck::cast_slice(w), bias, out, rows, cols);
        return;
    }
    for (t, y) in out.chunks_exact_mut(rows).enumerate() {
        let input = &x[t * cols..][..cols];
        for (r, v) in y.iter_mut().enumerate() {
            *v = input
                .iter()
                .zip(&w[r * cols..][..cols])
                .fold(bias.map_or(0., |b| b[r]), |s, (a, b)| s + a * b);
        }
    }
}

#[cfg(all(feature = "cpu", target_arch = "x86_64"))]
pub(super) use native::{BF16, F16, F32, try_linear};

#[cfg(target_arch = "x86_64")]
mod native {
    use rayon::prelude::*;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    pub(crate) const F32: u8 = 0;
    #[cfg(feature = "cpu")]
    pub(crate) const F16: u8 = 1;
    pub(crate) const BF16: u8 = 2;

    pub(super) fn enabled(rows: usize, cols: usize, batch: usize) -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        rows >= 8
            && cols >= 32
            && cols.is_multiple_of(32)
            && batch != 0
            && *ENABLED.get_or_init(|| {
                std::env::var("DUBU_CPU_DENSE").as_deref() != Ok("0")
                    && is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c")
            })
    }

    #[cfg(feature = "cpu")]
    pub(crate) fn try_linear<const FORMAT: u8>(
        dev: &crate::kernels::Device,
        w: &crate::kernels::GpuBuffer,
        x: &crate::kernels::GpuBuffer,
        out: &crate::kernels::GpuBuffer,
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        use cubecl::cpu::compute::server::CpuServer;
        if dev.profile.backend_name != "cpu"
            || !enabled(rows, cols, batch)
            || dev.is_capturing()
            || batch > out.len / rows
            || batch > x.len / cols
            || rows > w.len / (cols / if FORMAT == F32 { 1 } else { 2 })
        {
            return false;
        }
        let (Ok(input), Ok(weights)) = (
            dev.client.get_resource::<CpuServer>(x.handle.clone()),
            dev.client.get_resource::<CpuServer>(w.handle.clone()),
        ) else {
            return false;
        };
        let Ok(values) = bytemuck::try_cast_slice(input.resource().read()) else {
            return false;
        };
        let mut result = vec![0.; batch * rows];
        project::<FORMAT>(
            values,
            weights.resource().read(),
            None,
            &mut result,
            rows,
            cols,
        );
        drop((input, weights));
        dev.client.write(
            &out.slice_elems(0, result.len()).handle,
            cubecl::bytes::Bytes::from_elems(result),
        );
        dev.record_launch();
        true
    }

    pub(super) fn project<const FORMAT: u8>(
        x: &[f32],
        w: &[u8],
        bias: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) {
        let stride = cols * if FORMAT == F32 { 4 } else { 2 };
        let wide = is_x86_feature_detected!("avx512f");
        let batch = out.len() / rows;
        assert!(w.len() / stride >= rows && x.len() / cols >= batch);
        let tile = if wide { 8 } else { 4 };
        // Long sequences distribute token tiles. For decode and short prompts
        // distribute weight rows instead, with a single bounded transpose buffer.
        let parallel_tokens = batch >= tile * rayon::current_num_threads();
        let run = |(index, y): (usize, &mut [f32])| {
            let input = &x[index * tile * cols..];
            let mat = Matrix::<FORMAT> {
                w,
                bias,
                rows,
                cols,
                stride,
                wide,
                serial: parallel_tokens || rows * cols < 65536,
            };
            let mut start = 0;
            while start < y.len() / rows {
                let x = &input[start * cols..];
                let y = &mut y[start * rows..];
                start += match y.len() / rows {
                    8.. => mat.tile::<8>(x, y),
                    4.. => mat.tile::<4>(x, y),
                    2.. => mat.tile::<2>(x, y),
                    _ => mat.tile::<1>(x, y),
                };
            }
        };
        if parallel_tokens {
            out.par_chunks_mut(tile * rows).enumerate().for_each(run);
        } else {
            out.chunks_mut(tile * rows).enumerate().for_each(run);
        }
    }

    struct Matrix<'a, const FORMAT: u8> {
        w: &'a [u8],
        bias: Option<&'a [f32]>,
        rows: usize,
        cols: usize,
        stride: usize,
        wide: bool,
        serial: bool,
    }

    impl<const FORMAT: u8> Matrix<'_, FORMAT> {
        fn tile<const N: usize>(&self, x: &[f32], y: &mut [f32]) -> usize {
            let Self {
                w,
                bias,
                rows,
                cols,
                stride,
                wide,
                serial,
            } = *self;
            assert!(x.len() / cols >= N);
            let dot = |r: usize| {
                let wr = &w[r * stride..][..stride];
                // SAFETY: enabled() gated the ISA and 32-column blocks.
                // Each tile has N full inputs and a complete weight row.
                let mut a = unsafe {
                    if wide {
                        dot512::<FORMAT, N>(wr, x, cols)
                    } else {
                        dot256::<FORMAT, N>(wr, x, cols)
                    }
                };
                if let Some(b) = bias {
                    for v in &mut a {
                        *v += b[r];
                    }
                }
                a
            };
            if serial {
                for r in 0..rows {
                    for (i, v) in dot(r).into_iter().enumerate() {
                        y[i * rows + r] = v;
                    }
                }
            } else if N == 1 {
                y[..rows]
                    .par_iter_mut()
                    .with_min_len(32)
                    .enumerate()
                    .for_each(|(r, dst)| *dst = dot(r)[0]);
            } else {
                let mut block = vec![[0.0f32; N]; rows];
                block
                    .par_iter_mut()
                    .with_min_len(32)
                    .enumerate()
                    .for_each(|(r, dst)| *dst = dot(r));
                for i in 0..N {
                    for (dst, src) in y[i * rows..].iter_mut().zip(&block) {
                        *dst = src[i];
                    }
                }
            }
            N
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot256<const FORMAT: u8, const N: usize>(
        w: &[u8],
        x: &[f32],
        cols: usize,
    ) -> [f32; N] {
        let mut acc = [[_mm256_setzero_ps(); 2]; N];
        for k in (0..cols).step_by(16) {
            for i in 0..2 {
                let j = k + 8 * i;
                // SAFETY: j + 8 <= cols, and input and weight lengths were checked in project.
                unsafe {
                    let v = match FORMAT {
                        F32 => _mm256_loadu_ps(w.as_ptr().cast::<f32>().add(j)),
                        BF16 => _mm256_castsi256_ps(_mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm_loadu_si128(w.as_ptr().add(2 * j).cast())),
                            16,
                        )),
                        _ => _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(2 * j).cast())),
                    };
                    for (t, a) in acc.iter_mut().enumerate() {
                        a[i] =
                            _mm256_fmadd_ps(v, _mm256_loadu_ps(x.as_ptr().add(t * cols + j)), a[i]);
                    }
                }
            }
        }
        acc.map(|a| {
            let v = _mm256_add_ps(a[0], a[1]);
            let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<0x55>(v, v)))
        })
    }

    #[target_feature(enable = "avx512f,f16c")]
    unsafe fn dot512<const FORMAT: u8, const N: usize>(
        w: &[u8],
        x: &[f32],
        cols: usize,
    ) -> [f32; N] {
        let mut acc = [[_mm512_setzero_ps(); 2]; N];
        for k in (0..cols).step_by(32) {
            for i in 0..2 {
                let j = k + 16 * i;
                // SAFETY: j + 16 <= cols, with two bytes per half or four per f32.
                unsafe {
                    let v = match FORMAT {
                        F32 => _mm512_loadu_ps(w.as_ptr().cast::<f32>().add(j)),
                        BF16 => _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(_mm256_loadu_si256(w.as_ptr().add(2 * j).cast())),
                            16,
                        )),
                        _ => _mm512_cvtph_ps(_mm256_loadu_si256(w.as_ptr().add(2 * j).cast())),
                    };
                    for (t, a) in acc.iter_mut().enumerate() {
                        a[i] =
                            _mm512_fmadd_ps(v, _mm512_loadu_ps(x.as_ptr().add(t * cols + j)), a[i]);
                    }
                }
            }
        }
        acc.map(|a| _mm512_reduce_add_ps(_mm512_add_ps(a[0], a[1])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn values(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.) / 200.)
            .collect()
    }
    fn scalar(x: &[f32], w: &[f32], bias: Option<&[f32]>, cols: usize) -> Vec<f32> {
        x.chunks_exact(cols)
            .flat_map(|a| {
                w.chunks_exact(cols).enumerate().map(move |(r, b)| {
                    a.iter()
                        .zip(b)
                        .fold(bias.map_or(0., |v| v[r]), |s, (u, v)| s + u * v)
                })
            })
            .collect()
    }
    fn check(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&v, &e) in actual.iter().zip(expected) {
            assert!((v - e).abs() < 2e-4 * (1. + e.abs()), "{v} vs {e}");
        }
    }
    #[test]
    fn dense_bias_and_tails() {
        for (rows, cols, batch) in [(19, 33, 1), (17, 96, 15), (263, 256, 7), (34, 64, 259)] {
            let (x, w, b) = (values(cols * batch), values(cols * rows), values(rows));
            let mut out = vec![0.; batch * rows];
            linear(&x, &w, Some(&b), &mut out, rows, cols);
            check(&out, &scalar(&x, &w, Some(&b), cols));
        }
    }

    #[cfg(all(feature = "cpu", target_arch = "x86_64"))]
    #[test]
    fn packed_dense_slices() {
        use crate::kernels::{BackendPreference, Device};
        use half::{bf16, f16};
        let (rows, cols) = (137, 512);
        if !native::enabled(rows, cols, 1) {
            return;
        }
        let dev = Device::init(BackendPreference::Cpu).unwrap();
        let w = values(rows * cols);
        for format in [F32, F16, BF16] {
            let (bytes, decoded) = match format {
                F32 => (bytemuck::cast_slice::<f32, u8>(&w).to_vec(), w.clone()),
                _ => {
                    let words: Vec<u16> = w
                        .iter()
                        .map(|&v| {
                            if format == F16 {
                                f16::from_f32(v).to_bits()
                            } else {
                                bf16::from_f32(v).to_bits()
                            }
                        })
                        .collect();
                    let decoded = words
                        .iter()
                        .map(|&v| {
                            if format == F16 {
                                f16::from_bits(v).to_f32()
                            } else {
                                bf16::from_bits(v).to_f32()
                            }
                        })
                        .collect();
                    (bytemuck::cast_slice(&words).to_vec(), decoded)
                }
            };
            let weight = dev.create_u32(bytemuck::cast_slice(&bytes));
            for batch in [1, 3, 15] {
                let x = values(cols * batch);
                let input = dev.create_f32(&x);
                let out = dev.create_f32(&vec![-1.; batch * rows + 2]);
                let y = out.slice_elems(1, batch * rows);
                let run = match format {
                    F32 => try_linear::<F32>,
                    F16 => try_linear::<F16>,
                    _ => try_linear::<BF16>,
                };
                assert!(run(&dev, &weight, &input, &y, batch, rows, cols));
                let got = dev.read_f32(&out).unwrap();
                assert_eq!((got[0], got[batch * rows + 1]), (-1., -1.));
                check(&got[1..=batch * rows], &scalar(&x, &decoded, None, cols));
            }
        }
    }

    #[test]
    #[ignore = "release host projection benchmark"]
    fn dense_media_speed() {
        use std::{hint::black_box, time::Instant};
        for (rows, cols, batch) in [(1024, 5376, 1), (1024, 5376, 16), (1024, 2048, 64)] {
            let (x, w, b) = (values(cols * batch), values(cols * rows), values(rows));
            let mut out = vec![0.; batch * rows];
            let expected = scalar(&x, &w, Some(&b), cols);
            let mut samples = [0.; 11];
            for i in 0..12 {
                let start = Instant::now();
                linear(
                    black_box(&x),
                    black_box(&w),
                    Some(&b),
                    black_box(&mut out),
                    rows,
                    cols,
                );
                if i > 0 {
                    samples[i - 1] = start.elapsed().as_secs_f64() * 1e3;
                }
                check(&out, &expected);
            }
            samples.sort_by(f64::total_cmp);
            println!("{batch}x{cols} by {rows} median {:.3} ms", samples[5]);
        }
    }
}
