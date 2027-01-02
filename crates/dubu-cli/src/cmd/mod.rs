//! Top-level CLI subcommand modules.

pub(crate) mod admin;
#[cfg(all(feature = "bench", feature = "diffusion"))]
pub(crate) mod bench_media;
#[cfg(feature = "cluster")]
pub(crate) mod cluster;
pub(crate) mod deps;
#[cfg(feature = "bench")]
pub(crate) mod eval;
pub(crate) mod info;
pub(crate) mod models_matrix;
pub(crate) mod run;
#[cfg(feature = "serve")]
pub(crate) mod serve;
pub(crate) mod setup;
