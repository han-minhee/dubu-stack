//! OpenAI/Anthropic-compatible HTTP, SSE, realtime, and admin control server for DUBU.

pub use dubu::serving::{
    AdmissionDecision, DubuConfig, MemoryBudget, NpuCapability, NpuMode, NpuOffloadConfig,
    ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
};

pub mod auth;
mod compact;
mod control;
pub mod error;
pub mod gateway;
mod handlers;
mod messages;
mod parsing;
mod realtime;
mod responses;
mod state;
pub mod supervisor;
#[cfg(test)]
mod tests;

pub use control::{build_router, serve};
pub use state::{
    CatalogModel, ModelLoadState, ModelRole, ServerDefaults, ServerMetricsSnapshot, ServerState,
};
pub use supervisor::{
    AdmissionHook, MediaUpstream, compose_args_for_transport, native_model,
    pingap_config_with_timeout, redacted_config_json, run_appliance, run_compose,
};

pub(crate) use compact::{ReceiverStream, epoch_secs};
pub(crate) use parsing::{
    SseStreamParser, StopParam, apply_stop_strings, parse_minimax_output, validate_stops,
};
pub(crate) use state::{
    GenerationCallError, run_text_generation_with_timeout, timeout_error_response,
    validate_sampling_params,
};

pub mod media;

/// Build an Axum router sharing an already loaded model.
pub fn router(model: &dubu::Model, id: impl Into<String>) -> axum::Router {
    let (engine, path) = dubu::serving::share(model);
    let state = ServerState::with_loaded_engine_config(
        engine.dev.clone(),
        id,
        path,
        engine,
        DubuConfig::default(),
        dubu::serving::probe_npu(),
    );
    control::routes(std::sync::Arc::new(state), false)
}
