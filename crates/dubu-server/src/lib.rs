use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::StatusCode;
use axum::http::header::RETRY_AFTER;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
pub use dubu_core::{
    NpuCapability, NpuMode, NpuOffloadConfig, ServerStackConfig, SsdOffloadConfig, SsdOffloadMode,
    StackConfig, UmaMemoryBudget,
};
use dubu_engine::{
    ContinuousBatcher, Engine, EngineConfig, GenerateParams, GenerationStats, KvCompactionMode,
    KvCompactionParams, LoraDtype, LoraExecMode, TokenEvent,
};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;
use dubu_models::LoadOptions;
use dubu_tokenizer::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc};

mod realtime;
mod responses;
mod state;
#[cfg(test)]
mod tests;
pub(crate) use state::is_fatal_device_error;
mod compact;
mod control;
mod handlers;
mod parsing;

pub(crate) use compact::ReceiverStream;
pub(crate) use compact::epoch_secs;
pub use control::build_router;
pub use control::serve;
pub(crate) use parsing::ParsedMinimaxOutput;
pub(crate) use parsing::SseStreamParser;
pub(crate) use parsing::StopParam;
pub(crate) use parsing::apply_stop_strings;
pub(crate) use parsing::parse_minimax_output;
pub(crate) use parsing::validate_stops;
pub use state::CatalogModel;
pub(crate) use state::GenerationCallError;
pub(crate) use state::InFlightGuard;
pub use state::ModelLoadState;
pub use state::ModelRole;
pub use state::ServerDefaults;
pub(crate) use state::ServerMetrics;
pub use state::ServerMetricsSnapshot;
pub use state::ServerState;
pub(crate) use state::run_text_generation;
pub(crate) use state::run_text_generation_with_timeout;
pub(crate) use state::timeout_error_response;
pub(crate) use state::validate_sampling_params;
