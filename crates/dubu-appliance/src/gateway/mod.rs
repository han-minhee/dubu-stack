use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use axum::Router;
use dubu_media::MediaService;
use tokio::sync::Semaphore;

use crate::admission::{AdmissionDecision, MemorySnapshot};
use crate::backend::Backend;
use crate::catalog::Kind;

mod media;
mod pingap;
mod residency;
mod routes;

pub use pingap::{pingap_config, pingap_config_with_timeout};
use residency::Generation;

const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(115);

pub type Models = BTreeMap<String, Kind>;
pub type AdmissionHook = Arc<dyn Fn() -> AdmissionDecision + Send + Sync>;
pub type TelemetryHook = Arc<dyn Fn() -> Option<MemorySnapshot> + Send + Sync>;

#[derive(Clone, Debug)]
pub struct MediaUpstream {
    pub origin: String,
    pub bearer: Option<String>,
}

#[derive(Clone, Default)]
pub struct GatewayOptions {
    pub generation_timeouts: BTreeMap<String, Duration>,
    pub admission: Option<AdmissionHook>,
    pub coordination_file: Option<PathBuf>,
    pub telemetry: Option<TelemetryHook>,
    pub media_service: Option<Arc<MediaService>>,
    pub media_upstream: Option<MediaUpstream>,
    pub active_model_watch: Option<Arc<Mutex<Option<String>>>>,
    pub live_model: Option<String>,
}

struct Gateway {
    models: Models,
    default: String,
    live_model: Option<String>,
    bearer: Vec<u8>,
    upstream: Backend,
    media_service: Option<Arc<MediaService>>,
    media_upstream: Option<MediaUpstream>,
    generation_timeouts: BTreeMap<String, Duration>,
    admission: Option<AdmissionHook>,
    active: Arc<Semaphore>,
    generation: Arc<Generation>,
}

pub fn router(models: Models, default: String, key: &str, upstream: Backend) -> Result<Router> {
    router_with_options(models, default, key, upstream, GatewayOptions::default())
}

pub fn router_with_profile_timeouts(
    models: Models,
    default: String,
    key: &str,
    upstream: Backend,
    generation_timeouts: BTreeMap<String, Duration>,
) -> Result<Router> {
    router_with_options(
        models,
        default,
        key,
        upstream,
        GatewayOptions {
            generation_timeouts,
            ..GatewayOptions::default()
        },
    )
}

pub fn router_with_options(
    models: Models,
    default: String,
    key: &str,
    upstream: Backend,
    options: GatewayOptions,
) -> Result<Router> {
    ensure!(
        (32..=256).contains(&key.len())
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')),
        "API key file must contain 32–256 URL-safe characters"
    );
    ensure!(
        models.get(&default) == Some(&Kind::Generation),
        "invalid default model"
    );
    let generation = Arc::new(Generation::new(
        default.clone(),
        options.coordination_file,
        options.telemetry,
        options.active_model_watch,
    ));
    generation.publish_coordination(0, Some(default.clone()));
    let state = Arc::new(Gateway {
        models,
        default,
        live_model: options.live_model,
        bearer: format!("Bearer {key}").into_bytes(),
        upstream,
        media_service: options.media_service,
        media_upstream: options.media_upstream,
        generation_timeouts: options.generation_timeouts,
        admission: options.admission,
        active: Arc::new(Semaphore::new(128)),
        generation,
    });
    Ok(Router::new().fallback(routes::handle).with_state(state))
}
