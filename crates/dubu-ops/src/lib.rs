pub mod catalog;
pub mod heretic;
pub mod hub;
pub mod release;
pub mod setup;

pub use catalog::{CatalogReport, verify_catalog};
pub use heretic::{
    HereticStudyReceipt, OR_BENCH_REVISION, parse_or_bench_csv, prepare_heretic_study,
};
pub use hub::{
    CatalogFileSpec, CatalogModelEntry, DEFAULT_HF_ENDPOINT, DEFAULT_HF_REPO, DEFAULT_HF_REVISION,
    DEFAULT_STARTER_MODEL, DubuPaths, HubConfig, InstalledFile, InstalledModel, ModelRegistry,
    ModelSpec, PullOptions, PullOutcome, format_bytes, load_catalog_entries, pull_model,
};
pub use release::{ReleaseCheckReport, check_release_readiness};
pub use setup::{
    ApplianceInitOptions, ApplianceInitReport, DEFAULT_SERVER_HOST, DEFAULT_SERVER_PORT,
    HardwareSummary, LocalInitOptions, LocalInitReport, ModelRecommendation, SetupMode, SetupState,
    init_appliance, init_local, recommend_model,
};
