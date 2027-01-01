//! Native `dubu-models` media backend adapter and compiled-model discovery.

use std::collections::BTreeMap;
use std::sync::{Arc, PoisonError, RwLock};

use serde::Serialize;
use serde_json::Value;

use crate::media::audio::{MusicRequest, SttRequest, TranscriptResult, TtsRequest};
use crate::media::backend::{MediaArtifact, MediaBackend, MediaFuture, MediaModality};
use crate::media::errors::MediaError;

/// Descriptor for a native diffusion or audio engine compiled into this binary.
#[derive(Debug, Clone, Serialize)]
pub struct NativeCompiledModel {
    pub id: &'static str,
    pub modality: MediaModality,
    pub feature: &'static str,
}

/// Return all native media/audio model IDs enabled via Cargo features in this build.
pub fn compiled_native_models() -> Vec<NativeCompiledModel> {
    #[allow(unused_mut)]
    let mut models = Vec::new();
    #[cfg(feature = "model-flux3")]
    models.push(NativeCompiledModel {
        id: "flux-3-image-klein",
        modality: MediaModality::Image,
        feature: "model-flux3",
    });
    #[cfg(feature = "model-krea2")]
    models.push(NativeCompiledModel {
        id: "krea-2-turbo-bf16",
        modality: MediaModality::Image,
        feature: "model-krea2",
    });
    #[cfg(feature = "model-dreamlite2")]
    {
        models.push(NativeCompiledModel {
            id: "dreamlite2-base",
            modality: MediaModality::Image,
            feature: "model-dreamlite2",
        });
        models.push(NativeCompiledModel {
            id: "dreamlite2-mobile",
            modality: MediaModality::Image,
            feature: "model-dreamlite2",
        });
    }
    #[cfg(feature = "model-minimax-h3")]
    {
        models.push(NativeCompiledModel {
            id: "minimax-h3-image",
            modality: MediaModality::Image,
            feature: "model-minimax-h3",
        });
        models.push(NativeCompiledModel {
            id: "minimax-h3-video",
            modality: MediaModality::Video,
            feature: "model-minimax-h3",
        });
    }
    #[cfg(feature = "model-magi2")]
    models.push(NativeCompiledModel {
        id: "magi-2",
        modality: MediaModality::Video,
        feature: "model-magi2",
    });
    #[cfg(feature = "model-tinyasr")]
    {
        models.push(NativeCompiledModel {
            id: "tinyasr",
            modality: MediaModality::Stt,
            feature: "model-tinyasr",
        });
        models.push(NativeCompiledModel {
            id: "tinyasr-en-ru-uk",
            modality: MediaModality::Stt,
            feature: "model-tinyasr",
        });
    }
    #[cfg(feature = "model-groova-music")]
    models.push(NativeCompiledModel {
        id: "groova-music",
        modality: MediaModality::Music,
        feature: "model-groova-music",
    });
    #[cfg(feature = "model-drama3")]
    models.push(NativeCompiledModel {
        id: "drama-3",
        modality: MediaModality::Tts,
        feature: "model-drama3",
    });
    #[cfg(feature = "model-llada3-live")]
    models.push(NativeCompiledModel {
        id: "llada3-live",
        modality: MediaModality::Tts,
        feature: "model-llada3-live",
    });
    models
}

const ALL_MODALITIES: &[MediaModality] = &[
    MediaModality::Image,
    MediaModality::Video,
    MediaModality::Tts,
    MediaModality::Stt,
    MediaModality::Music,
    MediaModality::ThreeD,
];

/// Native media backend hosting loaded in-process `dubu-models` handlers.
///
/// When no live handlers are attached, [`MediaBackend::is_ready`] returns `false`
/// so `MediaBackendMode::Auto` falls back transparently to ComfyUI/upstream HTTP.
#[derive(Default)]
pub struct NativeMediaBackend {
    handlers: RwLock<BTreeMap<(String, String), Arc<dyn MediaBackend>>>,
}

impl NativeMediaBackend {
    pub const BACKEND_ID: &'static str = "native";

    pub fn new() -> Self {
        Self::default()
    }

    fn key(modality: MediaModality, model_id: &str) -> (String, String) {
        (format!("{modality:?}"), model_id.to_owned())
    }

    /// Attach a loaded native handler for `(modality, model_id)`.
    pub fn attach_handler(
        &self,
        modality: MediaModality,
        model_id: impl Into<String>,
        handler: Arc<dyn MediaBackend>,
    ) {
        let model = model_id.into();
        let mut guard = self
            .handlers
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        guard.insert(Self::key(modality, &model), handler);
    }

    /// Detach a previously attached native handler.
    pub fn detach_handler(&self, modality: MediaModality, model_id: &str) -> bool {
        let mut guard = self
            .handlers
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        guard.remove(&Self::key(modality, model_id)).is_some()
    }

    fn lookup(&self, modality: MediaModality, model_id: &str) -> Option<Arc<dyn MediaBackend>> {
        let guard = self.handlers.read().unwrap_or_else(PoisonError::into_inner);
        guard
            .get(&Self::key(modality, model_id))
            .filter(|h| h.is_ready())
            .cloned()
    }

    fn missing_handler(modality: MediaModality, model_id: &str) -> MediaError {
        MediaError::unavailable(
            "native_model_not_loaded",
            format!("Native {modality:?} handler for model {model_id:?} is not loaded"),
        )
    }
}

impl MediaBackend for NativeMediaBackend {
    fn id(&self) -> &str {
        Self::BACKEND_ID
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn supported_modalities(&self) -> &[MediaModality] {
        ALL_MODALITIES
    }

    fn supported_models(&self) -> Vec<String> {
        let guard = self.handlers.read().unwrap_or_else(PoisonError::into_inner);
        let mut ids: Vec<String> = guard.keys().map(|(_, m)| m.clone()).collect();
        ids.sort();
        ids.dedup();
        ids
    }

    fn supports(&self, modality: MediaModality, model_id: &str) -> bool {
        self.lookup(modality, model_id).is_some()
    }

    fn is_ready(&self) -> bool {
        let guard = self.handlers.read().unwrap_or_else(PoisonError::into_inner);
        guard.values().any(|h| h.is_ready())
    }

    fn generate_image<'a>(
        &'a self,
        model: &'a str,
        payload: &'a Value,
    ) -> MediaFuture<'a, MediaArtifact> {
        let handler = self.lookup(MediaModality::Image, model);
        Box::pin(async move {
            let h = handler.ok_or_else(|| Self::missing_handler(MediaModality::Image, model))?;
            h.generate_image(model, payload).await
        })
    }

    fn generate_video<'a>(
        &'a self,
        model: &'a str,
        payload: &'a Value,
    ) -> MediaFuture<'a, MediaArtifact> {
        let handler = self.lookup(MediaModality::Video, model);
        Box::pin(async move {
            let h = handler.ok_or_else(|| Self::missing_handler(MediaModality::Video, model))?;
            h.generate_video(model, payload).await
        })
    }

    fn synthesize_speech<'a>(&'a self, req: &'a TtsRequest) -> MediaFuture<'a, MediaArtifact> {
        let handler = self.lookup(MediaModality::Tts, &req.model);
        Box::pin(async move {
            let h = handler.ok_or_else(|| Self::missing_handler(MediaModality::Tts, &req.model))?;
            h.synthesize_speech(req).await
        })
    }

    fn transcribe_audio<'a>(&'a self, req: &'a SttRequest) -> MediaFuture<'a, TranscriptResult> {
        let handler = self.lookup(MediaModality::Stt, &req.model);
        Box::pin(async move {
            let h = handler.ok_or_else(|| Self::missing_handler(MediaModality::Stt, &req.model))?;
            h.transcribe_audio(req).await
        })
    }

    fn synthesize_music<'a>(&'a self, req: &'a MusicRequest) -> MediaFuture<'a, MediaArtifact> {
        let handler = self.lookup(MediaModality::Music, &req.model);
        Box::pin(async move {
            let h =
                handler.ok_or_else(|| Self::missing_handler(MediaModality::Music, &req.model))?;
            h.synthesize_music(req).await
        })
    }

    fn generate_3d<'a>(
        &'a self,
        model: &'a str,
        payload: &'a Value,
    ) -> MediaFuture<'a, MediaArtifact> {
        let handler = self.lookup(MediaModality::ThreeD, model);
        Box::pin(async move {
            let h = handler.ok_or_else(|| Self::missing_handler(MediaModality::ThreeD, model))?;
            h.generate_3d(model, payload).await
        })
    }
}
