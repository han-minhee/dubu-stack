//! Pluggable media backend trait, routing mode, and registry for hybrid native/ComfyUI serving.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, PoisonError, RwLock};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::media::audio::{MusicRequest, SttRequest, TranscriptResult, TtsRequest};
use crate::media::errors::MediaError;

/// Boxed async result returned by [`MediaBackend`] operations.
pub type MediaFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, MediaError>> + Send + 'a>>;

/// Supported generative media and audio modalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaModality {
    Image,
    Video,
    Tts,
    Stt,
    Music,
    ThreeD,
}

/// Backend routing policy configured by `media.backend`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaBackendMode {
    /// Prefer a ready registered backend (native or plugin); fall back to ComfyUI/upstream HTTP.
    #[default]
    Auto,
    /// Require a ready registered backend; never dispatch to ComfyUI.
    Native,
    /// Bypass registered backends and always route to ComfyUI/upstream HTTP.
    ComfyUi,
}

impl MediaBackendMode {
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

/// Public descriptor returned by `/v1/media/health` for each registered backend.
#[derive(Debug, Clone, Serialize)]
pub struct MediaBackendInfo {
    pub id: String,
    pub kind: &'static str,
    pub modalities: Vec<MediaModality>,
    pub models: Vec<String>,
    pub ready: bool,
}

/// Raw media output returned by a [`MediaBackend`].
#[derive(Debug, Clone)]
pub struct MediaArtifact {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime: String,
    pub metadata: Value,
}

impl MediaArtifact {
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

/// Pluggable inference backend for image, video, speech, music, and 3D generation.
pub trait MediaBackend: Send + Sync {
    /// Stable unique identifier (e.g. `"native"`, `"dubu-3d"`, `"custom-onnx"`).
    fn id(&self) -> &str;

    /// Backend category (e.g. `"native"`, `"comfyui"`, `"plugin"`).
    fn kind(&self) -> &'static str;

    /// Modalities this backend can handle.
    fn supported_modalities(&self) -> &[MediaModality];

    /// Optional explicit list of model IDs served by this backend.
    fn supported_models(&self) -> Vec<String> {
        Vec::new()
    }

    /// Return `true` when this backend handles `(modality, model_id)`.
    fn supports(&self, modality: MediaModality, model_id: &str) -> bool;

    /// Return `true` when this backend has live resources ready to serve requests.
    fn is_ready(&self) -> bool {
        true
    }

    /// Serialized descriptor for health and diagnostics.
    fn info(&self) -> MediaBackendInfo {
        MediaBackendInfo {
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
    ) -> MediaFuture<'a, MediaArtifact> {
        Box::pin(async move {
            Err(MediaError::bad_request(
                "unsupported_modality",
                format!(
                    "Backend {:?} does not support image model {model:?}",
                    self.id()
                ),
            ))
        })
    }

    fn generate_video<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> MediaFuture<'a, MediaArtifact> {
        Box::pin(async move {
            Err(MediaError::bad_request(
                "unsupported_modality",
                format!(
                    "Backend {:?} does not support video model {model:?}",
                    self.id()
                ),
            ))
        })
    }

    fn synthesize_speech<'a>(&'a self, req: &'a TtsRequest) -> MediaFuture<'a, MediaArtifact> {
        Box::pin(async move {
            Err(MediaError::bad_request(
                "unsupported_modality",
                format!(
                    "Backend {:?} does not support TTS model {:?}",
                    self.id(),
                    req.model
                ),
            ))
        })
    }

    fn transcribe_audio<'a>(&'a self, req: &'a SttRequest) -> MediaFuture<'a, TranscriptResult> {
        Box::pin(async move {
            Err(MediaError::bad_request(
                "unsupported_modality",
                format!(
                    "Backend {:?} does not support STT model {:?}",
                    self.id(),
                    req.model
                ),
            ))
        })
    }

    fn synthesize_music<'a>(&'a self, req: &'a MusicRequest) -> MediaFuture<'a, MediaArtifact> {
        Box::pin(async move {
            Err(MediaError::bad_request(
                "unsupported_modality",
                format!(
                    "Backend {:?} does not support music model {:?}",
                    self.id(),
                    req.model
                ),
            ))
        })
    }

    fn generate_3d<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> MediaFuture<'a, MediaArtifact> {
        Box::pin(async move {
            Err(MediaError::bad_request(
                "unsupported_modality",
                format!(
                    "Backend {:?} does not support 3D model {model:?}",
                    self.id()
                ),
            ))
        })
    }
}

/// Thread-safe registry of pluggable [`MediaBackend`] implementations.
#[derive(Default)]
pub struct MediaBackendRegistry {
    backends: RwLock<Vec<Arc<dyn MediaBackend>>>,
}

impl MediaBackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a backend matching `backend.id()`.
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

    /// Remove a registered backend by ID, returning `true` if one was removed.
    pub fn unregister(&self, id: &str) -> bool {
        let mut guard = self
            .backends
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let before = guard.len();
        guard.retain(|b| b.id() != id);
        guard.len() != before
    }

    /// Resolve the first ready backend supporting `(modality, model_id)`.
    pub fn resolve(
        &self,
        modality: MediaModality,
        model_id: &str,
    ) -> Option<Arc<dyn MediaBackend>> {
        let guard = self.backends.read().unwrap_or_else(PoisonError::into_inner);
        guard
            .iter()
            .find(|b| b.is_ready() && b.supports(modality, model_id))
            .cloned()
    }

    /// Snapshot descriptors for all registered backends.
    pub fn list(&self) -> Vec<MediaBackendInfo> {
        let guard = self.backends.read().unwrap_or_else(PoisonError::into_inner);
        guard.iter().map(|b| b.info()).collect()
    }

    /// Return `true` if at least one registered backend reports ready.
    pub fn any_ready(&self) -> bool {
        let guard = self.backends.read().unwrap_or_else(PoisonError::into_inner);
        guard.iter().any(|b| b.is_ready())
    }
}
