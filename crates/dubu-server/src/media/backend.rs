//! Pluggable media backend trait, routing mode, and registry.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, PoisonError, RwLock};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::media::audio::{MusicRequest, SttRequest, TranscriptResult, TtsRequest};
use crate::media::errors::MediaError;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, MediaError>> + Send + 'a>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Image,
    Video,
    Tts,
    Stt,
    Music,
    ThreeD,
}

/// Routing policy configured by `media.backend`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendMode {
    /// Prefer a ready registered backend; fall back to ComfyUI / upstream HTTP.
    #[default]
    Auto,
    /// Require a ready registered backend; never dispatch to ComfyUI.
    Native,
    /// Bypass registered backends and always route to ComfyUI / upstream HTTP.
    ComfyUi,
}

impl BackendMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "native" => Ok(Self::Native),
            "comfyui" => Ok(Self::ComfyUi),
            other => bail!("media.backend '{other}' must be one of: auto, native, comfyui"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Native => "native",
            Self::ComfyUi => "comfyui",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendInfo {
    pub id: String,
    pub kind: &'static str,
    pub modalities: Vec<Modality>,
    pub models: Vec<String>,
    pub ready: bool,
}

#[derive(Debug, Clone)]
pub struct Artifact {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime: String,
    pub metadata: Value,
}

impl Artifact {
    pub fn new(
        bytes: Vec<u8>,
        filename: impl Into<String>,
        mime: impl Into<String>,
        metadata: Value,
    ) -> Self {
        Self {
            bytes,
            filename: filename.into(),
            mime: mime.into(),
            metadata,
        }
    }
}

fn unsupported<'a, T: Send + 'a>(id: &str, label: &str, model: &str) -> BoxFuture<'a, T> {
    let msg = format!("Backend {id:?} does not support {label} model {model:?}");
    Box::pin(async move { Err(MediaError::bad_request("unsupported_modality", msg)) })
}

pub trait MediaBackend: Send + Sync {
    fn id(&self) -> &str;
    fn kind(&self) -> &'static str;
    fn supported_modalities(&self) -> &[Modality];
    fn supported_models(&self) -> Vec<String> {
        Vec::new()
    }
    fn supports(&self, modality: Modality, model_id: &str) -> bool;
    fn is_ready(&self) -> bool {
        true
    }

    fn info(&self) -> BackendInfo {
        BackendInfo {
            id: self.id().to_owned(),
            kind: self.kind(),
            modalities: self.supported_modalities().to_vec(),
            models: self.supported_models(),
            ready: self.is_ready(),
        }
    }

    fn generate_image<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> BoxFuture<'a, Artifact> {
        unsupported(self.id(), "image", model)
    }
    fn generate_video<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> BoxFuture<'a, Artifact> {
        unsupported(self.id(), "video", model)
    }
    fn synthesize_speech<'a>(&'a self, req: &'a TtsRequest) -> BoxFuture<'a, Artifact> {
        unsupported(self.id(), "TTS", &req.model)
    }
    fn transcribe_audio<'a>(&'a self, req: &'a SttRequest) -> BoxFuture<'a, TranscriptResult> {
        unsupported(self.id(), "STT", &req.model)
    }
    fn synthesize_music<'a>(&'a self, req: &'a MusicRequest) -> BoxFuture<'a, Artifact> {
        unsupported(self.id(), "music", &req.model)
    }
    fn generate_3d<'a>(&'a self, model: &'a str, _payload: &'a Value) -> BoxFuture<'a, Artifact> {
        unsupported(self.id(), "3D", model)
    }
}

#[derive(Default)]
pub struct BackendRegistry {
    backends: RwLock<Vec<Arc<dyn MediaBackend>>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, backend: Arc<dyn MediaBackend>) {
        let mut guard = self
            .backends
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = guard.iter_mut().find(|b| b.id() == backend.id()) {
            *slot = backend;
        } else {
            guard.push(backend);
        }
    }

    pub fn unregister(&self, id: &str) -> bool {
        let mut guard = self
            .backends
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let before = guard.len();
        guard.retain(|b| b.id() != id);
        guard.len() != before
    }

    pub fn resolve(&self, modality: Modality, model_id: &str) -> Option<Arc<dyn MediaBackend>> {
        let guard = self.backends.read().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .find(|b| b.is_ready() && b.supports(modality, model_id))
            .cloned()
    }

    pub fn list(&self) -> Vec<BackendInfo> {
        let guard = self.backends.read().unwrap_or_else(PoisonError::into_inner);
        guard.iter().map(|b| b.info()).collect()
    }

    pub fn any_ready(&self) -> bool {
        let guard = self.backends.read().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|b| b.is_ready())
    }
}
