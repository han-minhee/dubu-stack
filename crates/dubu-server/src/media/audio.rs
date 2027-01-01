use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::media::errors::MediaError;

pub const DEFAULT_TTS_MODEL: &str = "zonos3-mini";
pub const DEFAULT_STT_MODEL: &str = "cohere-transcribe-2.0";
pub const MAX_TTS_INPUT_CHARS: usize = 8192;
pub const MAX_STT_AUDIO_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    Wav,
    Mp3,
    Opus,
    Flac,
    Aac,
    Pcm,
}

impl AudioFormat {
    pub fn parse(raw: &str) -> Result<Self, MediaError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "mp3" => Ok(Self::Mp3),
            "opus" => Ok(Self::Opus),
            "flac" => Ok(Self::Flac),
            "aac" => Ok(Self::Aac),
            "pcm" => Ok(Self::Pcm),
            other => Err(MediaError::bad_request(
                "invalid_response_format",
                format!("Unsupported TTS audio format: {other:?}"),
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Opus => "opus",
            Self::Flac => "flac",
            Self::Aac => "aac",
            Self::Pcm => "pcm",
        }
    }

    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mp3 => "audio/mpeg",
            Self::Opus => "audio/ogg",
            Self::Flac => "audio/flac",
            Self::Aac => "audio/aac",
            Self::Pcm => "audio/pcm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SttResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl SttResponseFormat {
    pub fn parse(raw: &str) -> Result<Self, MediaError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            other => Err(MediaError::bad_request(
                "invalid_response_format",
                format!("Unsupported STT response_format: {other:?}"),
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TtsRequest {
    pub model: String,
    pub input: String,
    pub voice: String,
    pub response_format: AudioFormat,
    pub speed: f64,
    pub language: String,
    pub emotion: Option<String>,
    pub reference_audio: Option<Vec<u8>>,
    pub seed: u64,
}

impl TtsRequest {
    pub fn from_json(body: &Value) -> Result<Self, MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "Expected JSON object"))?;
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_TTS_MODEL)
            .to_owned();
        if !matches!(
            model.as_str(),
            "zonos3-mini" | "libra-tts" | "drama-3" | "llada3-live"
        ) {
            return Err(MediaError::bad_request(
                "unknown_model",
                format!("Unsupported TTS model: {model:?}"),
            ));
        }
        let input = obj
            .get("input")
            .or_else(|| obj.get("text"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= MAX_TTS_INPUT_CHARS)
            .ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_input",
                    "TTS input text must be non-empty and <= 8192 bytes",
                )
            })?
            .to_owned();
        let voice = obj
            .get("voice")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("alloy")
            .to_owned();
        let response_format = match obj.get("response_format").and_then(Value::as_str) {
            Some(fmt) => AudioFormat::parse(fmt)?,
            None => AudioFormat::Wav,
        };
        let speed = obj.get("speed").and_then(Value::as_f64).unwrap_or(1.0);
        if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
            return Err(MediaError::bad_request(
                "invalid_speed",
                "TTS speed must be in [0.25, 4.0]",
            ));
        }
        let language = obj
            .get("language")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("en-us")
            .to_owned();
        let emotion = obj
            .get("emotion")
            .or_else(|| obj.get("instructions"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let reference_audio = if let Some(b64) = obj
            .get("reference_audio_b64")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let bytes = BASE64.decode(b64).map_err(|_| {
                MediaError::bad_request("invalid_reference_audio", "Invalid base64 audio")
            })?;
            if bytes.len() > MAX_STT_AUDIO_BYTES {
                return Err(MediaError::bad_request(
                    "invalid_reference_audio",
                    "Reference audio exceeds 32 MiB",
                ));
            }
            Some(bytes)
        } else {
            None
        };
        let seed = obj.get("seed").and_then(Value::as_u64).unwrap_or(42);
        Ok(Self {
            model,
            input,
            voice,
            response_format,
            speed,
            language,
            emotion,
            reference_audio,
            seed,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SttRequest {
    pub model: String,
    pub audio_bytes: Vec<u8>,
    pub filename: String,
    pub language: String,
    pub prompt: String,
    pub response_format: SttResponseFormat,
    pub temperature: f64,
    pub word_timestamps: bool,
    pub transcript_mode: String,
    pub task: String,
}

impl SttRequest {
    pub fn validate(&self) -> Result<(), MediaError> {
        if !matches!(
            self.model.as_str(),
            "cohere-transcribe-2.0" | "cohere-transcribe-2.0-nano" | "tinyasr" | "tinyasr-en-ru-uk"
        ) {
            return Err(MediaError::bad_request(
                "unknown_model",
                format!("Unsupported STT model: {:?}", self.model),
            ));
        }
        if self.audio_bytes.is_empty() || self.audio_bytes.len() > MAX_STT_AUDIO_BYTES {
            return Err(MediaError::bad_request(
                "invalid_audio",
                "Audio payload must be 1..=33554432 bytes",
            ));
        }
        if !self.temperature.is_finite() || !(0.0..=1.0).contains(&self.temperature) {
            return Err(MediaError::bad_request(
                "invalid_temperature",
                "STT temperature must be in [0.0, 1.0]",
            ));
        }
        if !matches!(self.transcript_mode.as_str(), "clean" | "verbatim") {
            return Err(MediaError::bad_request(
                "invalid_transcript_mode",
                "transcript_mode must be 'clean' or 'verbatim'",
            ));
        }
        if !matches!(self.task.as_str(), "transcribe" | "translate") {
            return Err(MediaError::bad_request(
                "invalid_task",
                "task must be 'transcribe' or 'translate'",
            ));
        }
        Ok(())
    }

    pub fn from_json(body: &Value, default_task: &str) -> Result<Self, MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "Expected JSON object"))?;
        let audio_b64 = obj
            .get("audio_b64")
            .or_else(|| obj.get("file_b64"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                MediaError::bad_request(
                    "missing_audio",
                    "JSON STT requests require 'audio_b64' (or use multipart/form-data 'file')",
                )
            })?;
        let audio_bytes = BASE64
            .decode(audio_b64)
            .map_err(|_| MediaError::bad_request("invalid_audio", "Invalid base64 audio"))?;
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_STT_MODEL)
            .to_owned();
        let filename = obj
            .get("filename")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("audio.wav")
            .to_owned();
        let language = obj
            .get("language")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("auto")
            .to_owned();
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let response_format = match obj.get("response_format").and_then(Value::as_str) {
            Some(fmt) => SttResponseFormat::parse(fmt)?,
            None => SttResponseFormat::Json,
        };
        let temperature = obj
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let word_timestamps = obj
            .get("timestamp_granularities")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("word")))
            || obj
                .get("word_timestamps")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let transcript_mode = obj
            .get("transcript_mode")
            .and_then(Value::as_str)
            .unwrap_or("clean")
            .to_owned();
        let task = obj
            .get("task")
            .and_then(Value::as_str)
            .unwrap_or(default_task)
            .to_owned();
        let req = Self {
            model,
            audio_bytes,
            filename,
            language,
            prompt,
            response_format,
            temperature,
            word_timestamps,
            transcript_mode,
            task,
        };
        req.validate()?;
        Ok(req)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptResult {
    pub text: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default)]
    pub segments: Vec<TranscriptSegment>,
    #[serde(default)]
    pub words: Vec<TranscriptWord>,
}

impl TranscriptResult {
    pub fn from_comfy_value(val: &Value) -> Self {
        if let Some(s) = val.as_str() {
            return Self {
                text: s.to_owned(),
                language: None,
                duration: None,
                segments: Vec::new(),
                words: Vec::new(),
            };
        }
        if let Some(arr) = val.as_array() {
            if let Some(first) = arr.first() {
                return Self::from_comfy_value(first);
            }
            return Self {
                text: String::new(),
                language: None,
                duration: None,
                segments: Vec::new(),
                words: Vec::new(),
            };
        }
        serde_json::from_value::<Self>(val.clone()).unwrap_or_else(|_| Self {
            text: val
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            language: val
                .get("language")
                .and_then(Value::as_str)
                .map(str::to_owned),
            duration: val.get("duration").and_then(Value::as_f64),
            segments: Vec::new(),
            words: Vec::new(),
        })
    }
}

fn format_timestamp(secs: f64, decimal_sep: char) -> String {
    let clamped = if secs.is_finite() && secs >= 0.0 {
        secs
    } else {
        0.0
    };
    let total_ms = (clamped * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02}{decimal_sep}{ms:03}")
}

/// Format a [`TranscriptResult`] according to OpenAI's `/v1/audio/transcriptions` response formats.
pub fn format_stt_response(
    result: &TranscriptResult,
    format: SttResponseFormat,
) -> (String, &'static str) {
    match format {
        SttResponseFormat::Json => (
            json!({ "text": result.text }).to_string(),
            "application/json",
        ),
        SttResponseFormat::Text => (result.text.clone(), "text/plain; charset=utf-8"),
        SttResponseFormat::VerboseJson => {
            let body = json!({
                "task": "transcribe",
                "language": result.language.as_deref().unwrap_or("en"),
                "duration": result.duration.unwrap_or(0.0),
                "text": result.text,
                "segments": result.segments,
                "words": result.words,
            });
            (body.to_string(), "application/json")
        }
        SttResponseFormat::Srt => {
            let mut out = String::new();
            if result.segments.is_empty() {
                let end = result.duration.unwrap_or(1.0).max(0.1);
                out.push_str(&format!(
                    "1\n{} --> {}\n{}\n\n",
                    format_timestamp(0.0, ','),
                    format_timestamp(end, ','),
                    result.text.trim()
                ));
            } else {
                for (i, seg) in result.segments.iter().enumerate() {
                    out.push_str(&format!(
                        "{}\n{} --> {}\n{}\n\n",
                        i + 1,
                        format_timestamp(seg.start, ','),
                        format_timestamp(seg.end, ','),
                        seg.text.trim()
                    ));
                }
            }
            (out, "application/x-subrip; charset=utf-8")
        }
        SttResponseFormat::Vtt => {
            let mut out = String::from("WEBVTT\n\n");
            if result.segments.is_empty() {
                let end = result.duration.unwrap_or(1.0).max(0.1);
                out.push_str(&format!(
                    "{} --> {}\n{}\n\n",
                    format_timestamp(0.0, '.'),
                    format_timestamp(end, '.'),
                    result.text.trim()
                ));
            } else {
                for seg in &result.segments {
                    out.push_str(&format!(
                        "{} --> {}\n{}\n\n",
                        format_timestamp(seg.start, '.'),
                        format_timestamp(seg.end, '.'),
                        seg.text.trim()
                    ));
                }
            }
            (out, "text/vtt; charset=utf-8")
        }
    }
}

/// Inspect a RIFF/WAVE header and return `(sample_rate, channels, bits_per_sample)`.
pub fn parse_wav_header(bytes: &[u8]) -> Option<(u32, u16, u16)> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size =
            u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        if chunk_id == b"fmt " && offset + 24 <= bytes.len() && chunk_size >= 16 {
            let channels = u16::from_le_bytes(bytes[offset + 10..offset + 12].try_into().ok()?);
            let sample_rate = u32::from_le_bytes(bytes[offset + 12..offset + 16].try_into().ok()?);
            let bits = u16::from_le_bytes(bytes[offset + 22..offset + 24].try_into().ok()?);
            return Some((sample_rate, channels, bits));
        }
        offset = offset.saturating_add(8).saturating_add(chunk_size);
        if !chunk_size.is_multiple_of(2) {
            offset = offset.saturating_add(1);
        }
    }
    None
}

/// Wrap raw little-endian PCM16 samples in a canonical RIFF/WAVE container.
pub fn pcm16_to_wav(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let byte_rate = sample_rate
        .saturating_mul(u32::from(channels))
        .saturating_mul(2);
    let block_align = channels.saturating_mul(2);
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX - 36);
    let riff_len = data_len.saturating_add(36);
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm[..data_len as usize]);
    out
}

pub fn voices_catalog() -> Value {
    json!({
        "voices": [
            { "id": "alloy", "model": "zonos3-mini", "language": "en-us", "zero_shot_cloning": true },
            { "id": "echo", "model": "zonos3-mini", "language": "en-us", "zero_shot_cloning": true },
            { "id": "fable", "model": "zonos3-mini", "language": "en-gb", "zero_shot_cloning": true },
            { "id": "onyx", "model": "zonos3-mini", "language": "en-us", "zero_shot_cloning": true },
            { "id": "nova", "model": "zonos3-mini", "language": "en-us", "zero_shot_cloning": true },
            { "id": "shimmer", "model": "zonos3-mini", "language": "en-us", "zero_shot_cloning": true },
            { "id": "default", "model": "libra-tts", "language": "en-us", "zero_shot_cloning": true },
            { "id": "llada_female", "model": "llada3-live", "language": "zh", "zero_shot_cloning": false },
            { "id": "speaker:0", "model": "drama-3", "language": "multi", "zero_shot_cloning": true },
            { "id": "speaker:1", "model": "drama-3", "language": "multi", "zero_shot_cloning": true }
        ],
        "tts_models": {
            "zonos3-mini": {
                "sample_rate_hz": 44100,
                "languages": 43,
                "zero_shot_cloning": true,
                "emotions": ["neutral", "happy", "sad", "angry", "calm", "excited"]
            },
            "libra-tts": {
                "sample_rate_hz": 24000,
                "languages": 12,
                "zero_shot_cloning": true,
                "emotions": ["neutral"]
            },
            "drama-3": {
                "sample_rate_hz": 44100,
                "languages": 83,
                "speakers": 16,
                "zero_shot_cloning": true,
                "speech_template": "reference-bracket-v1",
                "point_tags": ["[sighs]", "[laughs]"]
            },
            "llada3-live": {
                "sample_rate_hz": 24000,
                "languages": 2,
                "full_duplex": true,
                "chunk_ms": 400,
                "zero_shot_cloning": false
            }
        },
        "stt_models": {
            "cohere-transcribe-2.0": {
                "languages": 14,
                "word_timestamps": true,
                "transcript_modes": ["clean", "verbatim"]
            },
            "cohere-transcribe-2.0-nano": {
                "languages": 14,
                "word_timestamps": true,
                "transcript_modes": ["clean", "verbatim"]
            },
            "tinyasr-en-ru-uk": {
                "languages": 3,
                "word_timestamps": true,
                "streaming": true,
                "quant": "int4",
                "transcript_modes": ["clean", "verbatim"]
            }
        },
        "music_models": {
            "groova-music": {
                "sample_rate_hz": 48000,
                "channels": 2,
                "abc_cot": true
            }
        }
    })
}

/// Request payload for `inclusionAI/GroovaMusic` text/lyrics-to-song synthesis.
#[derive(Debug, Clone)]
pub struct MusicRequest {
    pub model: String,
    pub style_prompt: String,
    pub lyrics: String,
    pub cot: bool,
    pub seed: u64,
    pub steps: u32,
    pub cfg: f64,
    pub response_format: AudioFormat,
}

impl MusicRequest {
    pub fn from_json(body: &Value) -> Result<Self, MediaError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MediaError::bad_request("invalid_json", "Expected JSON object"))?;
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("groova-music")
            .to_owned();
        if model != "groova-music" {
            return Err(MediaError::bad_request(
                "unknown_model",
                format!("Unsupported music model: {model:?}"),
            ));
        }
        let style_prompt = obj
            .get("style_prompt")
            .or_else(|| obj.get("prompt"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 4096)
            .ok_or_else(|| {
                MediaError::bad_request(
                    "invalid_style_prompt",
                    "style_prompt (or prompt) must be non-empty and <= 4096 bytes",
                )
            })?
            .to_owned();
        let lyrics = obj
            .get("lyrics")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if lyrics.len() > 16384 {
            return Err(MediaError::bad_request(
                "invalid_lyrics",
                "lyrics must be <= 16384 bytes",
            ));
        }
        let cot = obj.get("cot").and_then(Value::as_bool).unwrap_or(false);
        let seed = obj.get("seed").and_then(Value::as_u64).unwrap_or(42);
        let steps = obj.get("steps").and_then(Value::as_u64).unwrap_or(16) as u32;
        if !(1..=100).contains(&steps) {
            return Err(MediaError::bad_request(
                "invalid_steps",
                "music steps must be in [1, 100]",
            ));
        }
        let cfg = obj.get("cfg").and_then(Value::as_f64).unwrap_or(2.0);
        if !cfg.is_finite() || !(0.0..=20.0).contains(&cfg) {
            return Err(MediaError::bad_request(
                "invalid_cfg",
                "music cfg must be in [0.0, 20.0]",
            ));
        }
        let response_format = match obj.get("response_format").and_then(Value::as_str) {
            Some(fmt) => AudioFormat::parse(fmt)?,
            None => AudioFormat::Wav,
        };
        Ok(Self {
            model,
            style_prompt,
            lyrics,
            cot,
            seed,
            steps,
            cfg,
            response_format,
        })
    }
}

/// Optional HTTP client for OpenAI-compatible external TTS/STT sidecars (e.g. ZONOS3-Mini, Cohere Transcribe 2.0 vLLM).
#[derive(Debug, Clone)]
pub struct OpenAiAudioClient {
    client: Client,
    timeout: Duration,
}

impl OpenAiAudioClient {
    pub fn new(timeout: Duration) -> Result<Self, MediaError> {
        let client = Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|err| MediaError::bad_gateway("audio_client_init_failed", err.to_string()))?;
        Ok(Self { client, timeout })
    }

    pub async fn speech(&self, base_url: &str, req: &TtsRequest) -> Result<Vec<u8>, MediaError> {
        let url = format!("{}/v1/audio/speech", base_url.trim_end_matches('/'));
        let mut payload = json!({
            "model": req.model,
            "input": req.input,
            "voice": req.voice,
            "response_format": req.response_format.as_str(),
            "speed": req.speed,
            "language": req.language,
            "seed": req.seed,
        });
        if let Some(emo) = &req.emotion {
            payload["emotion"] = json!(emo);
        }
        if let Some(ref_bytes) = &req.reference_audio {
            payload["reference_audio_b64"] = json!(BASE64.encode(ref_bytes));
        }
        let resp = self
            .client
            .post(url)
            .timeout(self.timeout)
            .json(&payload)
            .send()
            .await
            .map_err(|err| MediaError::bad_gateway("tts_upstream_unreachable", err.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(MediaError::bad_gateway(
                "tts_upstream_error",
                format!("TTS upstream returned {status}: {txt}"),
            ));
        }
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|err| MediaError::bad_gateway("tts_upstream_read_failed", err.to_string()))
    }

    pub async fn transcribe(
        &self,
        base_url: &str,
        req: &SttRequest,
    ) -> Result<TranscriptResult, MediaError> {
        let suffix = if req.task == "translate" {
            "/v1/audio/translations"
        } else {
            "/v1/audio/transcriptions"
        };
        let url = format!("{}{suffix}", base_url.trim_end_matches('/'));
        let file_part = Part::bytes(req.audio_bytes.clone())
            .file_name(req.filename.clone())
            .mime_str("application/octet-stream")
            .map_err(|err| MediaError::bad_gateway("stt_multipart_failed", err.to_string()))?;
        let mut form = Form::new()
            .part("file", file_part)
            .text("model", req.model.clone())
            .text("response_format", "verbose_json")
            .text("temperature", req.temperature.to_string())
            .text("transcript_mode", req.transcript_mode.clone());
        if req.language != "auto" {
            form = form.text("language", req.language.clone());
        }
        if !req.prompt.is_empty() {
            form = form.text("prompt", req.prompt.clone());
        }
        if req.word_timestamps {
            form = form.text("timestamp_granularities[]", "word");
        }
        let resp = self
            .client
            .post(url)
            .timeout(self.timeout)
            .multipart(form)
            .send()
            .await
            .map_err(|err| MediaError::bad_gateway("stt_upstream_unreachable", err.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(MediaError::bad_gateway(
                "stt_upstream_error",
                format!("STT upstream returned {status}: {txt}"),
            ));
        }
        let body: Value = resp
            .json()
            .await
            .map_err(|err| MediaError::bad_gateway("stt_invalid_json", err.to_string()))?;
        Ok(TranscriptResult::from_comfy_value(&body))
    }
}
