pub use dubu_core::{
    NpuCapability, NpuMode, NpuOffloadConfig, ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
    StackConfig, UmaMemoryBudget,
};

mod compact;
mod control;
mod handlers;
mod parsing;
mod realtime;
mod responses;
mod state;
#[cfg(test)]
mod tests;

pub use control::{build_router, serve};
pub use state::{
    CatalogModel, ModelLoadState, ModelRole, ServerDefaults, ServerMetricsSnapshot, ServerState,
};

pub(crate) use compact::{ReceiverStream, epoch_secs};
pub(crate) use parsing::{
    SseStreamParser, StopParam, apply_stop_strings, parse_minimax_output, validate_stops,
};
pub(crate) use state::{
    GenerationCallError, run_text_generation_with_timeout, timeout_error_response,
    validate_sampling_params,
};
