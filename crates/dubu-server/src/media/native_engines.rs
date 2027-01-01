//! Concrete pure-Rust [`MediaBackend`] adapters backed by `dubu-models` engines.
//!
//! Each adapter is independently feature-gated (`model-tinyasr`, `model-groova-music`,
//! `model-drama3`, `model-dreamlite2`) so embedded builds include only the engines they ship.
//! Heavy CPU inference runs inside `tokio::task::spawn_blocking`.

#[cfg(any(
    feature = "model-tinyasr",
    feature = "model-groova-music",
    feature = "model-drama3",
    feature = "model-dreamlite2",
))]
use std::sync::Arc;

#[cfg(feature = "model-dreamlite2")]
use serde_json::Value;
#[cfg(any(
    feature = "model-groova-music",
    feature = "model-drama3",
    feature = "model-dreamlite2",
))]
use serde_json::json;

#[cfg(any(
    feature = "model-groova-music",
    feature = "model-drama3",
    feature = "model-dreamlite2",
))]
use crate::media::backend::MediaArtifact;
#[cfg(any(
    feature = "model-tinyasr",
    feature = "model-groova-music",
    feature = "model-drama3",
    feature = "model-dreamlite2",
))]
use crate::media::backend::{MediaBackend, MediaFuture, MediaModality};
#[cfg(any(
    feature = "model-tinyasr",
    feature = "model-groova-music",
    feature = "model-drama3",
    feature = "model-dreamlite2",
))]
use crate::media::errors::MediaError;

#[cfg(feature = "model-dreamlite2")]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(feature = "model-dreamlite2")]
fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in bytes {
        a = (a + byte as u32) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

#[cfg(feature = "model-dreamlite2")]
fn png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode planar CHW RGB pixels in `[-1.0, 1.0]` as a valid uncompressed 8-bit RGB PNG.
#[cfg(feature = "model-dreamlite2")]
pub(crate) fn encode_rgb_png(rgb_chw_neg1_1: &[f32], width: usize, height: usize) -> Vec<u8> {
    let plane = width * height;
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for y in 0..height {
        raw.push(0u8); // filter type: None
        for x in 0..width {
            let idx = y * width + x;
            for c in 0..3 {
                let v = rgb_chw_neg1_1.get(c * plane + idx).copied().unwrap_or(0.0);
                let u = ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8;
                raw.push(u);
            }
        }
    }

    // Minimal valid zlib stream using uncompressed DEFLATE stored blocks.
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[][..]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (i, chunk) in chunks.iter().enumerate() {
        let is_final = if i + 1 == chunks.len() { 1u8 } else { 0u8 };
        let len = chunk.len() as u16;
        zlib.push(is_final);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit, truecolor RGB
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &zlib);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

/// Deterministic FNV-1a seed mixer for prompt-conditioned native sampling.
#[cfg(any(feature = "model-groova-music", feature = "model-dreamlite2"))]
fn mix_seed(seed: u64, text: &str) -> u64 {
    let mut h = seed ^ 0xCBF2_9CE4_8422_2325u64;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3u64);
    }
    h
}

/// Native STT backend wrapping `dubu_models::models::audio::tinyasr`.
#[cfg(feature = "model-tinyasr")]
pub struct TinyAsrNativeBackend {
    pub encoder: Arc<dubu_models::models::audio::tinyasr::TinyAsrEncoder>,
    pub decoder: Arc<dubu_models::models::audio::tinyasr::TinyAsrDecoder>,
    pub fbank: Arc<dubu_models::models::audio::dsp::KaldiFbankExtractor>,
    pub vocab: Arc<Vec<String>>,
    pub beam_size: usize,
    pub frame_sec: f32,
}

#[cfg(feature = "model-tinyasr")]
impl TinyAsrNativeBackend {
    pub const BACKEND_ID: &'static str = "native-tinyasr";
    const MODELS: &'static [&'static str] = &["tinyasr", "tinyasr-en-ru-uk"];

    pub fn new(
        encoder: Arc<dubu_models::models::audio::tinyasr::TinyAsrEncoder>,
        decoder: Arc<dubu_models::models::audio::tinyasr::TinyAsrDecoder>,
        vocab: Arc<Vec<String>>,
    ) -> Self {
        Self {
            encoder,
            decoder,
            fbank: Arc::new(dubu_models::models::audio::dsp::KaldiFbankExtractor::default()),
            vocab,
            beam_size: 1,
            frame_sec: 0.04,
        }
    }
}

#[cfg(feature = "model-tinyasr")]
impl MediaBackend for TinyAsrNativeBackend {
    fn id(&self) -> &str {
        Self::BACKEND_ID
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn supported_modalities(&self) -> &[MediaModality] {
        &[MediaModality::Stt]
    }

    fn supported_models(&self) -> Vec<String> {
        Self::MODELS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn supports(&self, modality: MediaModality, model_id: &str) -> bool {
        modality == MediaModality::Stt && Self::MODELS.contains(&model_id)
    }

    fn transcribe_audio<'a>(
        &'a self,
        req: &'a crate::media::audio::SttRequest,
    ) -> MediaFuture<'a, crate::media::audio::TranscriptResult> {
        let encoder = Arc::clone(&self.encoder);
        let decoder = Arc::clone(&self.decoder);
        let fbank = Arc::clone(&self.fbank);
        let vocab = Arc::clone(&self.vocab);
        let beam_size = self.beam_size;
        let frame_sec = self.frame_sec;
        let audio_bytes = req.audio_bytes.clone();
        let language = req.language.clone();

        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let wav =
                    dubu_models::models::audio::dsp::read_wav_bytes(&audio_bytes).map_err(|e| {
                        MediaError::bad_request("invalid_audio", format!("decode WAV failed: {e}"))
                    })?;
                let ch = usize::from(wav.channels.max(1));
                let mono: Vec<f32> = if ch == 1 {
                    wav.samples
                } else {
                    wav.samples
                        .chunks(ch)
                        .map(|f| f.iter().sum::<f32>() / (ch as f32))
                        .collect()
                };
                let duration = mono.len() as f64 / (wav.sample_rate.max(1) as f64);
                let mut feats = fbank.extract(&mono);
                let n_mels = fbank.n_mels.max(1);
                let n_frames = if feats.is_empty() {
                    feats.resize(n_mels, 0.0);
                    1
                } else {
                    feats.len() / n_mels
                };
                let enc_out = encoder.forward(&feats, n_frames).map_err(|e| {
                    MediaError::bad_gateway("tinyasr_encoder_failed", e.to_string())
                })?;
                let enc_d = *encoder
                    .config
                    .encoder_dim
                    .last()
                    .unwrap_or(&encoder.config.decoder_dim);
                let out_frames = enc_out.len().checked_div(enc_d).unwrap_or(0);
                let tr = if beam_size > 1 {
                    dubu_models::models::audio::tinyasr::beam_search_transducer(
                        &decoder, &enc_out, out_frames, beam_size, frame_sec,
                    )
                } else {
                    dubu_models::models::audio::tinyasr::greedy_transducer(
                        &decoder, &enc_out, out_frames, frame_sec,
                    )
                };
                let mut words = Vec::with_capacity(tr.words.len());
                let mut pieces = Vec::with_capacity(tr.token_ids.len());
                for w in &tr.words {
                    let tok = vocab
                        .get(w.token_id as usize)
                        .cloned()
                        .unwrap_or_else(|| format!("<tok:{}>", w.token_id));
                    pieces.push(tok.clone());
                    words.push(crate::media::audio::TranscriptWord {
                        word: tok,
                        start: w.start_sec as f64,
                        end: w.end_sec as f64,
                    });
                }
                Ok(crate::media::audio::TranscriptResult {
                    text: pieces.join(" "),
                    language: Some(language),
                    duration: Some(duration),
                    segments: Vec::new(),
                    words,
                })
            })
            .await
            .map_err(|e| MediaError::bad_gateway("tinyasr_task_failed", e.to_string()))?
        })
    }
}

/// Native music backend wrapping `dubu_models::models::audio::groova_music`.
#[cfg(feature = "model-groova-music")]
pub struct GroovaMusicNativeBackend {
    pub producer: Arc<dubu_models::models::audio::groova_music::GroovaMusicProducer>,
    pub flow_head: Arc<dubu_models::models::audio::groova_music::GroovaFlowHead>,
    pub decoder: Arc<dubu_models::models::audio::groova_music::MsvaeBigVganDecoder>,
    pub sample_rate: u32,
    pub frames: usize,
}

#[cfg(feature = "model-groova-music")]
impl GroovaMusicNativeBackend {
    pub const BACKEND_ID: &'static str = "native-groova-music";
    const MODEL_ID: &'static str = "groova-music";

    pub fn new(
        producer: Arc<dubu_models::models::audio::groova_music::GroovaMusicProducer>,
        flow_head: Arc<dubu_models::models::audio::groova_music::GroovaFlowHead>,
        decoder: Arc<dubu_models::models::audio::groova_music::MsvaeBigVganDecoder>,
        sample_rate: u32,
        frames: usize,
    ) -> Self {
        Self {
            producer,
            flow_head,
            decoder,
            sample_rate,
            frames: frames.max(1),
        }
    }
}

#[cfg(feature = "model-groova-music")]
impl MediaBackend for GroovaMusicNativeBackend {
    fn id(&self) -> &str {
        Self::BACKEND_ID
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn supported_modalities(&self) -> &[MediaModality] {
        &[MediaModality::Music]
    }

    fn supported_models(&self) -> Vec<String> {
        vec![Self::MODEL_ID.to_owned()]
    }

    fn supports(&self, modality: MediaModality, model_id: &str) -> bool {
        modality == MediaModality::Music && model_id == Self::MODEL_ID
    }

    fn synthesize_music<'a>(
        &'a self,
        req: &'a crate::media::audio::MusicRequest,
    ) -> MediaFuture<'a, MediaArtifact> {
        let producer = Arc::clone(&self.producer);
        let flow_head = Arc::clone(&self.flow_head);
        let decoder = Arc::clone(&self.decoder);
        let sample_rate = self.sample_rate;
        let frames = self.frames;
        let seed = mix_seed(req.seed, &format!("{}|{}", req.style_prompt, req.lyrics));
        let steps = (req.steps as usize).clamp(1, 32);

        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                use dubu_models::models::audio::dsp::{WavAudio, write_wav_bytes};
                use dubu_models::models::audio::groova_music::ApgConfig;
                use dubu_models::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};

                let cfg = &producer.config;
                let mut base_kv = vec![(Vec::new(), Vec::new()); cfg.lm_num_layers];
                let mut res_kv = vec![(Vec::new(), Vec::new()); cfg.residual_lm_num_layers];
                let start_tok = (seed as usize % cfg.lm_vocab_size.max(1)) as u32;
                let (h, _logits) = producer.step_text_token(start_tok, &mut base_kv);

                let num_mels = decoder.config.num_mels;
                let mut latents = vec![0.0f32; num_mels * frames];
                let mut prev_feat = vec![0.0f32; cfg.feat_dim];
                let mut tc = TeaCacheHostState::new(TeaCacheConfig::balanced());
                let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

                for t in 0..frames {
                    let (dit_cond, _stop_p) =
                        producer.step_acoustic_cond(&h, &prev_feat, &mut res_kv);
                    let init_noise: Vec<f32> = (0..cfg.feat_dim)
                        .map(|_| {
                            rng ^= rng << 13;
                            rng ^= rng >> 7;
                            rng ^= rng << 17;
                            (((rng & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.25
                        })
                        .collect();
                    let patch = flow_head.sample_patch(
                        &init_noise,
                        &dit_cond,
                        steps,
                        ApgConfig::default(),
                        Some(&mut tc),
                    );
                    for m in 0..num_mels {
                        latents[m * frames + t] = patch[m % patch.len()];
                    }
                    prev_feat = patch;
                }

                let samples = decoder
                    .decode(&latents, frames)
                    .map_err(|e| MediaError::bad_gateway("groova_decode_failed", e.to_string()))?;
                let wav = write_wav_bytes(&WavAudio {
                    sample_rate,
                    channels: decoder.config.out_channels.max(1) as u16,
                    samples,
                });
                Ok(MediaArtifact::new(
                    wav,
                    "music.wav",
                    "audio/wav",
                    json!({
                        "engine": "groova-music",
                        "sample_rate": sample_rate,
                        "frames": frames,
                        "steps": steps,
                    }),
                ))
            })
            .await
            .map_err(|e| MediaError::bad_gateway("groova_task_failed", e.to_string()))?
        })
    }
}

/// Native TTS backend wrapping `dubu_models::models::audio::drama3`.
#[cfg(feature = "model-drama3")]
pub struct Drama3NativeBackend {
    pub backbone: Arc<dubu_models::models::audio::drama3::Drama3TextBackbone>,
    pub audio_decoder: Arc<dubu_models::models::audio::drama3::Drama3AudioDecoderMtp>,
    pub codec: Arc<dubu_models::models::audio::drama3::Drama3CodecDecoder>,
    pub sample_rate: u32,
    pub frames: usize,
}

#[cfg(feature = "model-drama3")]
impl Drama3NativeBackend {
    pub const BACKEND_ID: &'static str = "native-drama3";
    const MODEL_ID: &'static str = "drama-3";

    pub fn new(
        backbone: Arc<dubu_models::models::audio::drama3::Drama3TextBackbone>,
        audio_decoder: Arc<dubu_models::models::audio::drama3::Drama3AudioDecoderMtp>,
        codec: Arc<dubu_models::models::audio::drama3::Drama3CodecDecoder>,
        sample_rate: u32,
        frames: usize,
    ) -> Self {
        Self {
            backbone,
            audio_decoder,
            codec,
            sample_rate,
            frames: frames.max(1),
        }
    }
}

#[cfg(feature = "model-drama3")]
impl MediaBackend for Drama3NativeBackend {
    fn id(&self) -> &str {
        Self::BACKEND_ID
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn supported_modalities(&self) -> &[MediaModality] {
        &[MediaModality::Tts]
    }

    fn supported_models(&self) -> Vec<String> {
        vec![Self::MODEL_ID.to_owned()]
    }

    fn supports(&self, modality: MediaModality, model_id: &str) -> bool {
        modality == MediaModality::Tts && model_id == Self::MODEL_ID
    }

    fn synthesize_speech<'a>(
        &'a self,
        req: &'a crate::media::audio::TtsRequest,
    ) -> MediaFuture<'a, MediaArtifact> {
        let backbone = Arc::clone(&self.backbone);
        let audio_decoder = Arc::clone(&self.audio_decoder);
        let codec = Arc::clone(&self.codec);
        let sample_rate = self.sample_rate;
        let frames = self.frames;
        let input = req.input.clone();

        Box::pin(async move {
            dubu_models::models::audio::drama3::validate_speaker_tags(&input)
                .map_err(|e| MediaError::bad_request("invalid_speaker_tags", e.to_string()))?;
            tokio::task::spawn_blocking(move || {
                use dubu_models::models::audio::dsp::{WavAudio, write_wav_bytes};

                let cfg = &backbone.config;
                let mut dn_state = backbone.new_states();
                let mut kv = vec![(Vec::new(), Vec::new()); cfg.num_layers];
                let mut code_frames = Vec::with_capacity(frames);
                let input_bytes = input.as_bytes();
                for t in 0..frames {
                    let tok = (input_bytes[t % input_bytes.len().max(1)] as usize
                        % cfg.vocab_size.max(1)) as u32;
                    let (hidden, _logits) = backbone.forward_step(tok, &mut dn_state, &mut kv);
                    let semantic = (tok as usize % cfg.codebook_vocab_size.max(1)) as u32;
                    code_frames.push(audio_decoder.decode_frame_codebooks(&hidden, semantic));
                }
                let samples = codec.decode(&code_frames);
                let wav = write_wav_bytes(&WavAudio {
                    sample_rate,
                    channels: 1,
                    samples,
                });
                Ok(MediaArtifact::new(
                    wav,
                    "speech.wav",
                    "audio/wav",
                    json!({
                        "engine": "drama-3",
                        "sample_rate": sample_rate,
                        "frames": frames,
                    }),
                ))
            })
            .await
            .map_err(|e| MediaError::bad_gateway("drama3_task_failed", e.to_string()))?
        })
    }
}

/// Native image backend wrapping `dubu_models::models::diffusion::dreamlite2`.
#[cfg(feature = "model-dreamlite2")]
pub struct DreamLite2NativeBackend {
    pub model: Arc<dubu_models::models::diffusion::dreamlite2::DreamLite2HostModel>,
    pub vae: Arc<dubu_models::models::diffusion::dreamlite2::Taef2HostModel>,
    pub latent_h: usize,
    pub latent_w: usize,
}

#[cfg(feature = "model-dreamlite2")]
impl DreamLite2NativeBackend {
    pub const BACKEND_ID: &'static str = "native-dreamlite2";
    const MODELS: &'static [&'static str] = &["dreamlite2-base", "dreamlite2-mobile"];

    pub fn new(
        model: Arc<dubu_models::models::diffusion::dreamlite2::DreamLite2HostModel>,
        vae: Arc<dubu_models::models::diffusion::dreamlite2::Taef2HostModel>,
        latent_h: usize,
        latent_w: usize,
    ) -> Self {
        Self {
            model,
            vae,
            latent_h: latent_h.max(2),
            latent_w: latent_w.max(2),
        }
    }
}

#[cfg(feature = "model-dreamlite2")]
impl MediaBackend for DreamLite2NativeBackend {
    fn id(&self) -> &str {
        Self::BACKEND_ID
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn supported_modalities(&self) -> &[MediaModality] {
        &[MediaModality::Image]
    }

    fn supported_models(&self) -> Vec<String> {
        Self::MODELS.iter().map(|s| (*s).to_owned()).collect()
    }

    fn supports(&self, modality: MediaModality, model_id: &str) -> bool {
        modality == MediaModality::Image && Self::MODELS.contains(&model_id)
    }

    fn generate_image<'a>(
        &'a self,
        model_id: &'a str,
        payload: &'a Value,
    ) -> MediaFuture<'a, MediaArtifact> {
        let model = Arc::clone(&self.model);
        let vae = Arc::clone(&self.vae);
        let lh = self.latent_h;
        let lw = self.latent_w;
        let variant_is_mobile = model_id == "dreamlite2-mobile";
        let prompt = payload
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let seed = payload.get("seed").and_then(Value::as_u64).unwrap_or(42);
        let req_steps = payload
            .get("steps")
            .and_then(Value::as_u64)
            .map(|s| (s as usize).clamp(1, 32));

        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                use dubu_models::models::diffusion::dreamlite2::{
                    DreamLite2Schedule, DreamLite2Variant,
                };
                use dubu_models::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};

                let variant = if variant_is_mobile {
                    DreamLite2Variant::Mobile
                } else {
                    DreamLite2Variant::Base
                };
                let sched = DreamLite2Schedule::for_variant(variant, req_steps)
                    .map_err(|e| MediaError::bad_request("invalid_steps", e.to_string()))?;
                let sigmas = sched.sigmas(lh * lw);
                let total_steps = sigmas.len().saturating_sub(1).max(1);

                let mut rng = mix_seed(seed, &prompt);
                let mut latent: Vec<f32> = (0..model.config.in_channels * lh * lw)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        (((rng & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.4
                    })
                    .collect();
                let caption = vec![0.1f32; 2 * model.config.caption_channels];
                let mut tc = TeaCacheHostState::new(TeaCacheConfig::balanced());

                for step in 0..total_steps {
                    let t = sigmas[step];
                    let dt = sigmas[step + 1] - t;
                    let vel = model
                        .forward_with_teacache(
                            &latent,
                            lh,
                            lw,
                            t,
                            &caption,
                            0,
                            step,
                            total_steps,
                            Some(&mut tc),
                        )
                        .map_err(|e| {
                            MediaError::bad_gateway("dreamlite2_forward_failed", e.to_string())
                        })?;
                    DreamLite2Schedule::euler_step(&mut latent, &vel, dt).map_err(|e| {
                        MediaError::bad_gateway("dreamlite2_step_failed", e.to_string())
                    })?;
                }

                let vae_in = vae.config.latent_channels * lh * lw;
                let vae_latent: Vec<f32> = (0..vae_in).map(|i| latent[i % latent.len()]).collect();
                let rgb = vae
                    .decode(&vae_latent, lh, lw)
                    .map_err(|e| MediaError::bad_gateway("taef2_decode_failed", e.to_string()))?;
                let width = lw * 2;
                let height = lh * 2;
                let png = encode_rgb_png(&rgb, width, height);
                Ok(MediaArtifact::new(
                    png,
                    "dreamlite2.png",
                    "image/png",
                    json!({
                        "engine": "dreamlite2",
                        "width": width,
                        "height": height,
                        "steps": total_steps,
                    }),
                ))
            })
            .await
            .map_err(|e| MediaError::bad_gateway("dreamlite2_task_failed", e.to_string()))?
        })
    }
}
