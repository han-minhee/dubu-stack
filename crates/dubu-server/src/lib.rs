//! OpenAI-compatible HTTP, SSE, realtime, and admin control server for DUBU.

pub use crate::serving::{
    AdmissionDecision, DubuConfig, MemoryBudget, NpuCapability, NpuMode, NpuOffloadConfig,
    ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
};

mod anthropic;
pub mod auth;
mod compact;
mod control;
mod cors;
pub mod error;
#[cfg(feature = "gateway")]
pub mod gateway;
mod handlers;
mod idle;
mod metrics;
mod ollama;
mod openapi;
mod parsing;
#[cfg(feature = "realtime")]
mod realtime;
mod responses;
mod serving;
mod state;
pub mod supervisor;
#[cfg(test)]
mod tests;
mod tool_parsers;
mod utility;

pub use control::{build_router, serve};
pub use state::{
    CatalogModel, ModelLoadState, ModelRole, ServerDefaults, ServerMetricsSnapshot, ServerState,
};
pub use supervisor::{
    AdmissionHook, MediaUpstream, compose_args_for_transport, native_model,
    pingap_config_with_timeout, redacted_config_json, run_appliance, run_compose,
};

pub(crate) use compact::{ReceiverStream, epoch_secs};
#[cfg(feature = "realtime")]
pub(crate) use parsing::SseStreamParser;
#[cfg(test)]
pub(crate) use parsing::{apply_stop_strings, parse_minimax_output};
#[cfg(test)]
pub(crate) use state::validate_sampling_params;

#[cfg(feature = "media")]
pub mod media;

/// Build an Axum router sharing an already loaded model.
pub fn router(model: &dubu::Model, id: impl Into<String>) -> axum::Router {
    let (engine, path) = crate::serving::share(model);
    let state = ServerState::with_loaded_engine_config(
        engine.dev.clone(),
        id,
        path,
        engine,
        DubuConfig::default(),
        crate::serving::probe_npu(),
    );
    control::routes(std::sync::Arc::new(state), false)
}
