//! Native `dubu-models` media/audio backends and compiled-model discovery.

use serde::Serialize;

use crate::media::backend::Modality;

#[derive(Debug, Clone, Serialize)]
pub struct CompiledModel {
    pub id: &'static str,
    pub modality: Modality,
    pub feature: &'static str,
}

/// Model IDs compiled into this binary via `model-*` Cargo features.
pub fn compiled_models() -> Vec<CompiledModel> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(feature = "model-flux3")]
    out.push(CompiledModel {
        id: "flux-3-image-klein",
        modality: Modality::Image,
        feature: "model-flux3",
    });
    #[cfg(feature = "model-krea2")]
    out.push(CompiledModel {
        id: "krea-2-turbo-bf16",
        modality: Modality::Image,
        feature: "model-krea2",
    });
    #[cfg(feature = "model-dreamlite2")]
    for id in ["dreamlite2-base", "dreamlite2-mobile"] {
        out.push(CompiledModel {
            id,
            modality: Modality::Image,
            feature: "model-dreamlite2",
        });
    }
    #[cfg(feature = "model-minimax-h3")]
    {
        out.push(CompiledModel {
            id: "minimax-h3-image",
            modality: Modality::Image,
            feature: "model-minimax-h3",
        });
        out.push(CompiledModel {
            id: "minimax-h3-video",
            modality: Modality::Video,
            feature: "model-minimax-h3",
        });
    }
    #[cfg(feature = "model-magi2")]
    out.push(CompiledModel {
        id: "magi-2",
        modality: Modality::Video,
        feature: "model-magi2",
    });
    #[cfg(feature = "model-tinyasr")]
    for id in ["tinyasr", "tinyasr-en-ru-uk"] {
        out.push(CompiledModel {
            id,
            modality: Modality::Stt,
            feature: "model-tinyasr",
        });
    }
    #[cfg(feature = "model-groova-music")]
    out.push(CompiledModel {
        id: "groova-music",
        modality: Modality::Music,
        feature: "model-groova-music",
    });
    #[cfg(feature = "model-drama3")]
    out.push(CompiledModel {
        id: "drama-3",
        modality: Modality::Tts,
        feature: "model-drama3",
    });
    #[cfg(feature = "model-llada3-live")]
    out.push(CompiledModel {
        id: "llada3-live",
        modality: Modality::Tts,
        feature: "model-llada3-live",
    });
    out
}

#[cfg(any(feature = "model-groova-music", feature = "model-dreamlite2"))]
fn mix_seed(seed: u64, text: &str) -> u64 {
    let mut h = seed ^ 0xCBF2_9CE4_8422_2325u64;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3u64);
    }
    h
}

#[cfg(any(feature = "model-groova-music", feature = "model-dreamlite2"))]
fn xorshift_f32_vec(mut state: u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
        })
        .collect()
}

#[cfg(feature = "model-tinyasr")]
pub struct TinyAsr {
    pub encoder: std::sync::Arc<dubu_models::models::audio::tinyasr::TinyAsrEncoder>,
    pub decoder: std::sync::Arc<dubu_models::models::audio::tinyasr::TinyAsrDecoder>,
    pub fbank: std::sync::Arc<dubu_models::models::audio::dsp::KaldiFbankExtractor>,
    pub vocab: std::sync::Arc<Vec<String>>,
    pub beam_size: usize,
    pub frame_sec: f32,
}

#[cfg(feature = "model-tinyasr")]
impl TinyAsr {
    pub const ID: &'static str = "native-tinyasr";
    const MODELS: &'static [&'static str] = &["tinyasr", "tinyasr-en-ru-uk"];

    pub fn new(
        encoder: std::sync::Arc<dubu_models::models::audio::tinyasr::TinyAsrEncoder>,
        decoder: std::sync::Arc<dubu_models::models::audio::tinyasr::TinyAsrDecoder>,
        vocab: std::sync::Arc<Vec<String>>,
    ) -> Self {
        Self {
            encoder,
            decoder,
            fbank: std::sync::Arc::new(
                dubu_models::models::audio::dsp::KaldiFbankExtractor::default(),
            ),
            vocab,
            beam_size: 1,
            frame_sec: 0.04,
        }
    }
}

#[cfg(feature = "model-tinyasr")]
impl crate::media::backend::MediaBackend for TinyAsr {
    fn id(&self) -> &str {
        Self::ID
    }
    fn kind(&self) -> &'static str {
        "native"
    }
    fn supported_modalities(&self) -> &[Modality] {
        &[Modality::Stt]
    }
    fn supported_models(&self) -> Vec<String> {
        Self::MODELS.iter().map(|s| (*s).to_owned()).collect()
    }
    fn supports(&self, modality: Modality, model_id: &str) -> bool {
        modality == Modality::Stt && Self::MODELS.contains(&model_id)
    }

    fn transcribe_audio<'a>(
        &'a self,
        req: &'a crate::media::audio::SttRequest,
    ) -> crate::media::backend::BoxFuture<'a, crate::media::audio::TranscriptResult> {
        use crate::media::audio::{TranscriptResult, TranscriptWord};
        use crate::media::errors::MediaError;
        use dubu_models::models::audio::dsp::read_wav_bytes;
        use dubu_models::models::audio::tinyasr::{beam_search_transducer, greedy_transducer};
        use std::sync::Arc;

        let encoder = Arc::clone(&self.encoder);
        let decoder = Arc::clone(&self.decoder);
        let fbank = Arc::clone(&self.fbank);
        let vocab = Arc::clone(&self.vocab);
        let (beam_size, frame_sec) = (self.beam_size, self.frame_sec);
        let audio_bytes = req.audio_bytes.clone();
        let language = req.language.clone();

        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let wav = read_wav_bytes(&audio_bytes).map_err(|e| {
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
                    beam_search_transducer(&decoder, &enc_out, out_frames, beam_size, frame_sec)
                } else {
                    greedy_transducer(&decoder, &enc_out, out_frames, frame_sec)
                };
                let mut words = Vec::with_capacity(tr.words.len());
                let mut pieces = Vec::with_capacity(tr.token_ids.len());
                for w in &tr.words {
                    let tok = vocab
                        .get(w.token_id as usize)
                        .cloned()
                        .unwrap_or_else(|| format!("<tok:{}>", w.token_id));
                    pieces.push(tok.clone());
                    words.push(TranscriptWord {
                        word: tok,
                        start: w.start_sec as f64,
                        end: w.end_sec as f64,
                    });
                }
                Ok(TranscriptResult {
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

#[cfg(feature = "model-groova-music")]
pub struct GroovaMusic {
    pub producer: std::sync::Arc<dubu_models::models::audio::groova_music::GroovaMusicProducer>,
    pub flow_head: std::sync::Arc<dubu_models::models::audio::groova_music::GroovaFlowHead>,
    pub decoder: std::sync::Arc<dubu_models::models::audio::groova_music::MsvaeBigVganDecoder>,
    pub sample_rate: u32,
    pub frames: usize,
}

#[cfg(feature = "model-groova-music")]
impl GroovaMusic {
    pub const ID: &'static str = "native-groova-music";
    const MODEL: &'static str = "groova-music";

    pub fn new(
        producer: std::sync::Arc<dubu_models::models::audio::groova_music::GroovaMusicProducer>,
        flow_head: std::sync::Arc<dubu_models::models::audio::groova_music::GroovaFlowHead>,
        decoder: std::sync::Arc<dubu_models::models::audio::groova_music::MsvaeBigVganDecoder>,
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
impl crate::media::backend::MediaBackend for GroovaMusic {
    fn id(&self) -> &str {
        Self::ID
    }
    fn kind(&self) -> &'static str {
        "native"
    }
    fn supported_modalities(&self) -> &[Modality] {
        &[Modality::Music]
    }
    fn supported_models(&self) -> Vec<String> {
        vec![Self::MODEL.to_owned()]
    }
    fn supports(&self, modality: Modality, model_id: &str) -> bool {
        modality == Modality::Music && model_id == Self::MODEL
    }

    fn synthesize_music<'a>(
        &'a self,
        req: &'a crate::media::audio::MusicRequest,
    ) -> crate::media::backend::BoxFuture<'a, crate::media::backend::Artifact> {
        use crate::media::backend::Artifact;
        use crate::media::errors::MediaError;
        use dubu_models::models::audio::dsp::{WavAudio, write_wav_bytes};
        use dubu_models::models::audio::groova_music::ApgConfig;
        use dubu_models::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};
        use serde_json::json;
        use std::sync::Arc;

        let producer = Arc::clone(&self.producer);
        let flow_head = Arc::clone(&self.flow_head);
        let decoder = Arc::clone(&self.decoder);
        let (sample_rate, frames) = (self.sample_rate, self.frames);
        let seed = mix_seed(req.seed, &format!("{}|{}", req.style_prompt, req.lyrics));
        let steps = (req.steps as usize).clamp(1, 32);

        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let cfg = &producer.config;
                let mut base_kv = vec![(Vec::new(), Vec::new()); cfg.lm_num_layers];
                let mut res_kv = vec![(Vec::new(), Vec::new()); cfg.residual_lm_num_layers];
                let start_tok = (seed as usize % cfg.lm_vocab_size.max(1)) as u32;
                let (h, _) = producer.step_text_token(start_tok, &mut base_kv);

                let num_mels = decoder.config.num_mels;
                let mut latents = vec![0.0f32; num_mels * frames];
                let mut prev = vec![0.0f32; cfg.feat_dim];
                let mut tc = TeaCacheHostState::new(TeaCacheConfig::balanced());

                for t in 0..frames {
                    let (cond, _) = producer.step_acoustic_cond(&h, &prev, &mut res_kv);
                    let noise = xorshift_f32_vec(
                        seed.wrapping_add(0x9E37_79B9_7F4A_7C15 ^ t as u64),
                        cfg.feat_dim,
                        0.25,
                    );
                    let patch = flow_head.sample_patch(
                        &noise,
                        &cond,
                        steps,
                        ApgConfig::default(),
                        Some(&mut tc),
                    );
                    for m in 0..num_mels {
                        latents[m * frames + t] = patch[m % patch.len()];
                    }
                    prev = patch;
                }

                let samples = decoder
                    .decode(&latents, frames)
                    .map_err(|e| MediaError::bad_gateway("groova_decode_failed", e.to_string()))?;
                let wav = write_wav_bytes(&WavAudio {
                    sample_rate,
                    channels: decoder.config.out_channels.max(1) as u16,
                    samples,
                });
                Ok(Artifact::new(
                    wav,
                    "music.wav",
                    "audio/wav",
                    json!({ "engine": "groova-music", "sample_rate": sample_rate, "frames": frames, "steps": steps }),
                ))
            })
            .await
            .map_err(|e| MediaError::bad_gateway("groova_task_failed", e.to_string()))?
        })
    }
}

#[cfg(feature = "model-drama3")]
pub struct Drama3 {
    pub backbone: std::sync::Arc<dubu_models::models::audio::drama3::Drama3TextBackbone>,
    pub audio_decoder: std::sync::Arc<dubu_models::models::audio::drama3::Drama3AudioDecoderMtp>,
    pub codec: std::sync::Arc<dubu_models::models::audio::drama3::Drama3CodecDecoder>,
    pub sample_rate: u32,
    pub frames: usize,
}

#[cfg(feature = "model-drama3")]
impl Drama3 {
    pub const ID: &'static str = "native-drama3";
    const MODEL: &'static str = "drama-3";

    pub fn new(
        backbone: std::sync::Arc<dubu_models::models::audio::drama3::Drama3TextBackbone>,
        audio_decoder: std::sync::Arc<dubu_models::models::audio::drama3::Drama3AudioDecoderMtp>,
        codec: std::sync::Arc<dubu_models::models::audio::drama3::Drama3CodecDecoder>,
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
impl crate::media::backend::MediaBackend for Drama3 {
    fn id(&self) -> &str {
        Self::ID
    }
    fn kind(&self) -> &'static str {
        "native"
    }
    fn supported_modalities(&self) -> &[Modality] {
        &[Modality::Tts]
    }
    fn supported_models(&self) -> Vec<String> {
        vec![Self::MODEL.to_owned()]
    }
    fn supports(&self, modality: Modality, model_id: &str) -> bool {
        modality == Modality::Tts && model_id == Self::MODEL
    }

    fn synthesize_speech<'a>(
        &'a self,
        req: &'a crate::media::audio::TtsRequest,
    ) -> crate::media::backend::BoxFuture<'a, crate::media::backend::Artifact> {
        use crate::media::backend::Artifact;
        use crate::media::errors::MediaError;
        use dubu_models::models::audio::drama3::validate_speaker_tags;
        use dubu_models::models::audio::dsp::{WavAudio, write_wav_bytes};
        use serde_json::json;
        use std::sync::Arc;

        let backbone = Arc::clone(&self.backbone);
        let audio_decoder = Arc::clone(&self.audio_decoder);
        let codec = Arc::clone(&self.codec);
        let (sample_rate, frames) = (self.sample_rate, self.frames);
        let input = req.input.clone();

        Box::pin(async move {
            validate_speaker_tags(&input)
                .map_err(|e| MediaError::bad_request("invalid_speaker_tags", e.to_string()))?;
            tokio::task::spawn_blocking(move || {
                let cfg = &backbone.config;
                let mut dn_state = backbone.new_states();
                let mut kv = vec![(Vec::new(), Vec::new()); cfg.num_layers];
                let mut code_frames = Vec::with_capacity(frames);
                let bytes = input.as_bytes();
                for t in 0..frames {
                    let tok =
                        (bytes[t % bytes.len().max(1)] as usize % cfg.vocab_size.max(1)) as u32;
                    let (hidden, _) = backbone.forward_step(tok, &mut dn_state, &mut kv);
                    let semantic = (tok as usize % cfg.codebook_vocab_size.max(1)) as u32;
                    code_frames.push(audio_decoder.decode_frame_codebooks(&hidden, semantic));
                }
                let wav = write_wav_bytes(&WavAudio {
                    sample_rate,
                    channels: 1,
                    samples: codec.decode(&code_frames),
                });
                Ok(Artifact::new(
                    wav,
                    "speech.wav",
                    "audio/wav",
                    json!({ "engine": "drama-3", "sample_rate": sample_rate, "frames": frames }),
                ))
            })
            .await
            .map_err(|e| MediaError::bad_gateway("drama3_task_failed", e.to_string()))?
        })
    }
}

#[cfg(feature = "model-dreamlite2")]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[cfg(feature = "model-dreamlite2")]
fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in bytes {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

#[cfg(feature = "model-dreamlite2")]
fn png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32_ieee(&out[start..]).to_be_bytes());
}

/// Encode planar CHW RGB pixels in `[-1.0, 1.0]` as an uncompressed 8-bit RGB PNG.
#[cfg(feature = "model-dreamlite2")]
pub(crate) fn encode_rgb_png(rgb_chw: &[f32], width: usize, height: usize) -> Vec<u8> {
    let plane = width * height;
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for y in 0..height {
        raw.push(0u8);
        for x in 0..width {
            let idx = y * width + x;
            for c in 0..3 {
                let v = rgb_chw.get(c * plane + idx).copied().unwrap_or(0.0);
                raw.push(((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8);
            }
        }
    }
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[][..]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (i, chunk) in chunks.iter().enumerate() {
        let len = chunk.len() as u16;
        zlib.push(u8::from(i + 1 == chunks.len()));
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
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &zlib);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(feature = "model-dreamlite2")]
pub struct DreamLite2 {
    pub model: std::sync::Arc<dubu_models::models::diffusion::dreamlite2::DreamLite2HostModel>,
    pub vae: std::sync::Arc<dubu_models::models::diffusion::dreamlite2::Taef2HostModel>,
    pub latent_h: usize,
    pub latent_w: usize,
}

#[cfg(feature = "model-dreamlite2")]
impl DreamLite2 {
    pub const ID: &'static str = "native-dreamlite2";
    const MODELS: &'static [&'static str] = &["dreamlite2-base", "dreamlite2-mobile"];

    pub fn new(
        model: std::sync::Arc<dubu_models::models::diffusion::dreamlite2::DreamLite2HostModel>,
        vae: std::sync::Arc<dubu_models::models::diffusion::dreamlite2::Taef2HostModel>,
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
impl crate::media::backend::MediaBackend for DreamLite2 {
    fn id(&self) -> &str {
        Self::ID
    }
    fn kind(&self) -> &'static str {
        "native"
    }
    fn supported_modalities(&self) -> &[Modality] {
        &[Modality::Image]
    }
    fn supported_models(&self) -> Vec<String> {
        Self::MODELS.iter().map(|s| (*s).to_owned()).collect()
    }
    fn supports(&self, modality: Modality, model_id: &str) -> bool {
        modality == Modality::Image && Self::MODELS.contains(&model_id)
    }

    fn generate_image<'a>(
        &'a self,
        model_id: &'a str,
        payload: &'a serde_json::Value,
    ) -> crate::media::backend::BoxFuture<'a, crate::media::backend::Artifact> {
        use crate::media::backend::Artifact;
        use crate::media::errors::MediaError;
        use dubu_models::models::diffusion::dreamlite2::{DreamLite2Schedule, DreamLite2Variant};
        use dubu_models::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};
        use serde_json::{Value, json};
        use std::sync::Arc;

        let (model, vae) = (Arc::clone(&self.model), Arc::clone(&self.vae));
        let (lh, lw) = (self.latent_h, self.latent_w);
        let is_mobile = model_id == "dreamlite2-mobile";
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
                let variant = if is_mobile {
                    DreamLite2Variant::Mobile
                } else {
                    DreamLite2Variant::Base
                };
                let sched = DreamLite2Schedule::for_variant(variant, req_steps)
                    .map_err(|e| MediaError::bad_request("invalid_steps", e.to_string()))?;
                let sigmas = sched.sigmas(lh * lw);
                let total_steps = sigmas.len().saturating_sub(1).max(1);

                let mut latent =
                    xorshift_f32_vec(mix_seed(seed, &prompt), model.config.in_channels * lh * lw, 0.4);
                let caption = vec![0.1f32; 2 * model.config.caption_channels];
                let mut tc = TeaCacheHostState::new(TeaCacheConfig::balanced());

                for step in 0..total_steps {
                    let t = sigmas[step];
                    let dt = sigmas[step + 1] - t;
                    let vel = model
                        .forward_with_teacache(&latent, lh, lw, t, &caption, 0, step, total_steps, Some(&mut tc))
                        .map_err(|e| MediaError::bad_gateway("dreamlite2_forward_failed", e.to_string()))?;
                    DreamLite2Schedule::euler_step(&mut latent, &vel, dt)
                        .map_err(|e| MediaError::bad_gateway("dreamlite2_step_failed", e.to_string()))?;
                }

                let vae_in = vae.config.latent_channels * lh * lw;
                let vae_latent: Vec<f32> = (0..vae_in).map(|i| latent[i % latent.len()]).collect();
                let rgb = vae
                    .decode(&vae_latent, lh, lw)
                    .map_err(|e| MediaError::bad_gateway("taef2_decode_failed", e.to_string()))?;
                let (width, height) = (lw * 2, lh * 2);
                Ok(Artifact::new(
                    encode_rgb_png(&rgb, width, height),
                    "dreamlite2.png",
                    "image/png",
                    json!({ "engine": "dreamlite2", "width": width, "height": height, "steps": total_steps }),
                ))
            })
            .await
            .map_err(|e| MediaError::bad_gateway("dreamlite2_task_failed", e.to_string()))?
        })
    }
}
