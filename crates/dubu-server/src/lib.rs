//! OpenAI/Anthropic-compatible HTTP, SSE, realtime, and admin control server for DUBU.

pub use dubu_core::{
    AdmissionDecision, DubuConfig, MemoryBudget, NpuCapability, NpuMode, NpuOffloadConfig,
    ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
};

pub mod auth;
mod compact;
mod control;
pub mod error;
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
