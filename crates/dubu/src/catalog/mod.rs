//! Model and profile catalog verification, Hugging Face Hub pulls, and hardware fit checks.

pub mod fit;
pub mod gguf_geometry;
pub mod hub;
pub mod profile;
pub mod setup;
#[cfg(target_os = "linux")]
pub mod stage;
pub mod verification;

pub use fit::{
    FitVerdict, HardwareSnapshot, LiveModelRef, ModelAssessment, assess_catalog, assess_model,
    infer_size_tier,
};
pub use hub::{
    CatalogFileSpec, CatalogModelEntry, CatalogSnapshot, DEFAULT_HF_ENDPOINT, DEFAULT_HF_REPO,
    DEFAULT_HF_REVISION, DEFAULT_STARTER_MODEL, HubConfig, InstalledFile, InstalledModel,
    ModelRegistry, ModelSpec, Paths, PullOptions, PullOutcome, format_bytes, load_catalog_entries,
    load_embedded_catalog_entries, load_selected_catalog_local, pull_model, refresh_remote_catalog,
    resolve_selected_hub,
};
pub use profile::{
    Artifact, Cache, DEFAULT_EMBEDDING, GIB, Kind, KvLayer, MAX_MANIFEST, Manifest, Model,
    ModelDoc, ModelVariant, Placement, ProfileModelRef, generation_budget, inspect_model,
    load_embedded_model_docs, load_model_docs,
};
pub use setup::{
    ApplianceInitOptions, ApplianceInitReport, DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT,
    HardwareSummary, LocalInitOptions, LocalInitReport, ModelRecommendation, SetupMode,
    init_appliance, init_local, recommend_model,
};
pub use verification::{CatalogReport, verify_catalog};
