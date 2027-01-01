//! Pure-Rust audio DSP frontends: radix-2 FFT, Kaldi 80-bin Fbank (TinyASR),
//! Whisper 128-bin log-mel (LLaDA3.0-Live / TinyLID), and PCM16 WAV I/O.

use std::f32::consts::PI;

use anyhow::{Result, ensure};

/// In-place iterative radix-2 Cooley-Tukey FFT (`re.len() == im.len()`, power of 2).
pub fn radix2_fft_inplace(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f32);
        let (w_sin, w_cos) = ang.sin_cos();
        for start in (0..n).step_by(len) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..len / 2 {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + len / 2] * wr - im[start + k + len / 2] * wi;
                let v_im = re[start + k + len / 2] * wi + im[start + k + len / 2] * wr;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + len / 2] = u_re - v_re;
                im[start + k + len / 2] = u_im - v_im;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

/// Real DFT power spectrum `[0..=n_fft/2]` via zero-padded radix-2 FFT (handles arbitrary `n_fft`).
fn power_spectrum(frame: &[f32], n_fft: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    if n_fft.is_power_of_two() {
        let mut re = vec![0.0f32; n_fft];
        let mut im = vec![0.0f32; n_fft];
        let copy_len = frame.len().min(n_fft);
        re[..copy_len].copy_from_slice(&frame[..copy_len]);
        radix2_fft_inplace(&mut re, &mut im);
        (0..bins).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
    } else {
        // Exact DFT fallback for non-power-of-2 sizes like Whisper n_fft=400.
        let mut out = vec![0.0f32; bins];
        let inv_n = -2.0 * PI / (n_fft as f32);
        let len = frame.len().min(n_fft);
        for (k, slot) in out.iter_mut().enumerate() {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let step = inv_n * (k as f32);
            for (n, &s) in frame[..len].iter().enumerate() {
                let (sn, cs) = (step * (n as f32)).sin_cos();
                re += s * cs;
                im += s * sn;
            }
            *slot = re * re + im * im;
        }
        out
    }
}

#[inline]
fn hz_to_mel_kaldi(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Kaldi 80-bin Fbank extractor matching `TinyASR` (`16 kHz`, `25 ms` win, `10 ms` shift, `n_fft=512`).
pub struct KaldiFbankExtractor {
    pub sample_rate: u32,
    pub frame_len: usize,
    pub frame_shift: usize,
    pub n_fft: usize,
    pub n_mels: usize,
    window: Vec<f32>,
    filters: Vec<(usize, Vec<f32>)>,
}

impl Default for KaldiFbankExtractor {
    fn default() -> Self {
        Self::new(16_000, 400, 160, 512, 80, 20.0, 7600.0)
    }
}

impl KaldiFbankExtractor {
    pub fn new(
        sample_rate: u32,
        frame_len: usize,
        frame_shift: usize,
        n_fft: usize,
        n_mels: usize,
        low_freq: f32,
        high_freq: f32,
    ) -> Self {
        let window: Vec<f32> = (0..frame_len)
            .map(|i| {
                let a = 2.0 * PI * (i as f32) / ((frame_len.saturating_sub(1)).max(1) as f32);
                (0.5 - 0.5 * a.cos()).powf(0.85)
            })
            .collect();
        let mel_lo = hz_to_mel_kaldi(low_freq);
        let mel_hi = hz_to_mel_kaldi(high_freq);
        let delta = (mel_hi - mel_lo) / ((n_mels + 1) as f32);
        let mut filters = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let l = mel_lo + (m as f32) * delta;
            let c = mel_lo + ((m + 1) as f32) * delta;
            let r = mel_lo + ((m + 2) as f32) * delta;
            let mut first = usize::MAX;
            let mut w = Vec::new();
            for k in 0..n_fft / 2 {
                let mel = hz_to_mel_kaldi((k as f32) * (sample_rate as f32) / (n_fft as f32));
                if mel > l && mel < r {
                    if first == usize::MAX {
                        first = k;
                    }
                    let val = if mel <= c {
                        (mel - l) / (c - l)
                    } else {
                        (r - mel) / (r - c)
                    };
                    w.push(val);
                }
            }
            if first == usize::MAX {
                first = 0;
            }
            filters.push((first, w));
        }
        Self {
            sample_rate,
            frame_len,
            frame_shift,
            n_fft,
            n_mels,
            window,
            filters,
        }
    }

    /// Extract `[n_frames, n_mels]` log-mel features with Kaldi reflection padding.
    pub fn extract(&self, pcm: &[f32]) -> Vec<f32> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let n = pcm.len() as isize;
        let n_frames = (pcm.len() + self.frame_shift / 2) / self.frame_shift;
        let mut out = vec![0.0f32; n_frames * self.n_mels];
        let mut frame = vec![0.0f32; self.n_fft];
        for fi in 0..n_frames {
            frame.fill(0.0);
            let start = (fi * self.frame_shift) as isize + (self.frame_shift / 2) as isize
                - (self.frame_len / 2) as isize;
            let mut mean = 0.0f32;
            for (j, slot) in frame[..self.frame_len].iter_mut().enumerate() {
                let mut idx = start + j as isize;
                if idx < 0 {
                    idx = -idx - 1;
                }
                if idx >= n {
                    idx = (2 * n - 1 - idx).clamp(0, n - 1);
                }
                let s = pcm[idx.clamp(0, n - 1) as usize];
                *slot = s;
                mean += s;
            }
            mean /= self.frame_len as f32;
            let mut prev = 0.0f32;
            for (j, slot) in frame[..self.frame_len].iter_mut().enumerate() {
                let centered = *slot - mean;
                let pre = if j == 0 {
                    centered
                } else {
                    centered - 0.97 * prev
                };
                prev = centered;
                *slot = pre * self.window[j];
            }
            let pow = power_spectrum(&frame, self.n_fft);
            let dst = &mut out[fi * self.n_mels..(fi + 1) * self.n_mels];
            for (m, (first, weights)) in self.filters.iter().enumerate() {
                let mut e = 0.0f32;
                for (i, &w) in weights.iter().enumerate() {
                    if let Some(&p) = pow.get(*first + i) {
                        e += p * w;
                    }
                }
                dst[m] = e.max(1e-10).ln();
            }
        }
        out
    }
}

/// Whisper 128-bin log-mel extractor (`n_fft=400`, `hop_length=160`, `16 kHz`)
/// matching `LLaDA3.0-Live` audio encoder and `TinyLID`.
pub struct WhisperMelExtractor {
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub sample_rate: u32,
    window: Vec<f32>,
    filters: Vec<(usize, Vec<f32>)>,
}

impl Default for WhisperMelExtractor {
    fn default() -> Self {
        Self::new(16_000, 400, 160, 128)
    }
}

impl WhisperMelExtractor {
    pub fn new(sample_rate: u32, n_fft: usize, hop_length: usize, n_mels: usize) -> Self {
        let window: Vec<f32> = (0..n_fft)
            .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (n_fft as f32)).cos()))
            .collect();
        let mel_lo = hz_to_mel_kaldi(0.0);
        let mel_hi = hz_to_mel_kaldi((sample_rate / 2) as f32);
        let delta = (mel_hi - mel_lo) / ((n_mels + 1) as f32);
        let mut filters = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let l = mel_lo + (m as f32) * delta;
            let c = mel_lo + ((m + 1) as f32) * delta;
            let r = mel_lo + ((m + 2) as f32) * delta;
            let mut first = usize::MAX;
            let mut w = Vec::new();
            for k in 0..=(n_fft / 2) {
                let mel = hz_to_mel_kaldi((k as f32) * (sample_rate as f32) / (n_fft as f32));
                if mel > l && mel < r {
                    if first == usize::MAX {
                        first = k;
                    }
                    let val = if mel <= c {
                        (mel - l) / (c - l)
                    } else {
                        (r - mel) / (r - c)
                    };
                    w.push(val);
                }
            }
            if first == usize::MAX {
                first = 0;
            }
            filters.push((first, w));
        }
        Self {
            n_fft,
            hop_length,
            n_mels,
            sample_rate,
            window,
            filters,
        }
    }

    /// Extract normalized `[n_frames, n_mels]` Whisper log10-mel spectrogram.
    pub fn extract(&self, pcm: &[f32]) -> Vec<f32> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let pad = self.n_fft / 2;
        let padded_len = pcm.len() + 2 * pad;
        let n_frames = (padded_len.saturating_sub(self.n_fft)) / self.hop_length + 1;
        let mut out = vec![0.0f32; n_frames * self.n_mels];
        let mut frame = vec![0.0f32; self.n_fft];
        let mut max_val = f32::NEG_INFINITY;
        for fi in 0..n_frames {
            let start = (fi * self.hop_length) as isize - pad as isize;
            for (j, slot) in frame.iter_mut().enumerate() {
                let mut idx = start + j as isize;
                if idx < 0 {
                    idx = -idx;
                }
                if idx >= pcm.len() as isize {
                    idx = (2 * (pcm.len() as isize) - 2 - idx).clamp(0, pcm.len() as isize - 1);
                }
                *slot = pcm[idx.clamp(0, pcm.len() as isize - 1) as usize] * self.window[j];
            }
            let pow = power_spectrum(&frame, self.n_fft);
            let dst = &mut out[fi * self.n_mels..(fi + 1) * self.n_mels];
            for (m, (first, weights)) in self.filters.iter().enumerate() {
                let mut e = 0.0f32;
                for (i, &w) in weights.iter().enumerate() {
                    if let Some(&p) = pow.get(*first + i) {
                        e += p * w;
                    }
                }
                let lv = e.max(1e-10).log10();
                dst[m] = lv;
                if lv > max_val {
                    max_val = lv;
                }
            }
        }
        let clamp_min = max_val - 8.0;
        for v in &mut out {
            *v = (v.max(clamp_min) + 4.0) / 4.0;
        }
        out
    }
}

/// Convert interleaved little-endian PCM16 samples to normalized `f32` in `[-1, 1]`.
pub fn pcm16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c) as f32 / 32768.0)
        .collect()
}

/// Decoded PCM audio container.
#[derive(Debug, Clone, PartialEq)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

/// Encode `WavAudio` as a standard 16-bit PCM WAV byte buffer.
pub fn write_wav_bytes(audio: &WavAudio) -> Vec<u8> {
    let data_bytes = (audio.samples.len() * 2) as u32;
    let byte_rate = audio.sample_rate * (audio.channels as u32) * 2;
    let block_align = audio.channels * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&audio.channels.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in &audio.samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Decode a minimal 16-bit PCM or 32-bit float RIFF/WAVE buffer.
pub fn read_wav_bytes(bytes: &[u8]) -> Result<WavAudio> {
    ensure!(bytes.len() >= 44, "WAV too short");
    ensure!(
        &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "not a RIFF/WAVE file"
    );
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end - pos >= 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data_slice = &bytes[pos..end];
        }
        pos = end + (size & 1);
    }
    ensure!(sample_rate > 0 && channels > 0, "missing WAV fmt chunk");
    let samples = match (audio_format, bits_per_sample) {
        (1, 16) => pcm16_to_f32(data_slice),
        (3, 32) => data_slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        _ => anyhow::bail!("unsupported WAV format={audio_format} bps={bits_per_sample}"),
    };
    Ok(WavAudio {
        sample_rate,
        channels,
        samples,
    })
}
