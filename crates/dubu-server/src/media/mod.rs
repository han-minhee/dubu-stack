//! Hybrid native and ComfyUI media gateway, workflow templating, and locked model verification.

pub mod audio;
pub mod backend;
pub mod comfyui;
pub mod errors;
pub mod jobs;
pub mod models;
pub mod native;
pub mod native_engines;
pub mod router;
pub mod service;
pub mod speed;
pub mod video;
pub mod workflows;

pub use audio::{
    AudioFormat, DEFAULT_STT_MODEL, DEFAULT_TTS_MODEL, MusicRequest, OpenAiAudioClient, SttRequest,
    SttResponseFormat, TranscriptResult, TranscriptSegment, TranscriptWord, TtsRequest,
    format_stt_response, parse_wav_header, pcm16_to_wav, voices_catalog,
};
pub use backend::{
    MediaArtifact, MediaBackend, MediaBackendInfo, MediaBackendMode, MediaBackendRegistry,
    MediaFuture, MediaModality,
};
pub use comfyui::{ComfyClient, RenderedMedia};
pub use errors::MediaError;
pub use jobs::{
    JobStatus, JobStore, MediaJob, Priority, PublicMediaJob, StoreError, validate_job_id,
};
pub use models::{
    DEFAULT_LOCK_PATH, LockedArtifact, ModelLock, VerifyReport, iter_locked_artifacts, load_lock,
    verify_model_root,
};
pub use native::{NativeCompiledModel, NativeMediaBackend, compiled_native_models};
#[cfg(feature = "model-drama3")]
pub use native_engines::Drama3NativeBackend;
#[cfg(feature = "model-dreamlite2")]
pub use native_engines::DreamLite2NativeBackend;
#[cfg(feature = "model-groova-music")]
pub use native_engines::GroovaMusicNativeBackend;
#[cfg(feature = "model-tinyasr")]
pub use native_engines::TinyAsrNativeBackend;
pub use router::{build_router, handle_with_state};
pub use service::{AdmissionHook, MediaConfig, MediaService, YieldHook, is_hex64};
pub use speed::{
    AppliedSpeedSummary, CfgParallelPlan, ComfyLaunchSpec, ComfyRuntimePreset,
    DEFAULT_SPEED_QUANTS_PATH, FastStepSchedule, GraphSpeedOptions, SpeedQuantArtifact,
    SpeedQuantModelEntry, SpeedQuantOverlay, TeaCacheConfig, TextEncoderCacheStats,
    TextEncoderPinCache, WorkerPoolRouter, apply_speed_graph_optimizations, ltx25_distilled_sigmas,
};
pub use video::{TranscodeReport, VCN_CODEC_ORDER, build_ffmpeg_args, transcode_to_mp4_atomic};
pub use workflows::{
    DEFAULT_WORKFLOWS_DIR, allowed_dit_image_size, allowed_ltx25_size,
    allowed_minimax_h3_video_size, build_dreamlite2_workflow, build_flux3_klein_workflow,
    build_groova_music_workflow, build_krea2_workflow, build_ltx25_workflow,
    build_minimax_h3_multi_ref_workflow, build_minimax_h3_video_workflow,
    build_minimax_h3_workflow, build_moss_image_workflow, build_qwen_image_2_1_workflow,
    build_stt_workflow, build_tts_workflow, build_wan22_ti2v_workflow, canonical_digest,
    krea2_workflow_sha256,
};
