//! Shared pure-Rust audio DSP, codec primitives, and native audio/speech model engines.
//!
//! Exposed under `dubu_models::models::audio` and `dubu::research::models::audio`.

pub mod codec_ops;
#[cfg(feature = "model-drama3")]
pub mod drama3;
pub mod dsp;
#[cfg(feature = "model-groova-music")]
pub mod groova_music;
#[cfg(feature = "model-llada3-live")]
pub mod llada3_live;
#[cfg(feature = "model-tinyasr")]
pub mod tinyasr;

pub use codec_ops::{
    Activation1d, CausalConv1d, CausalConvTranspose1d, decode_fp8_e4m3fn,
    dequant_fp8_block128_matrix, gemm_fp8_block128_cpu, gunzip, inflate_deflate, snake_beta,
    weight_norm_fold,
};
pub use dsp::{
    KaldiFbankExtractor, WavAudio, WhisperMelExtractor, pcm16_to_f32, radix2_fft_inplace,
    read_wav_bytes, write_wav_bytes,
};
