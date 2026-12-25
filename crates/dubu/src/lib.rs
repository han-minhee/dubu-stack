//! Local inference for GGUF and native Dubu models.
//!
//! Use [Model] for text generation and enable the research feature for inspection.

use engine::EngineConfig;
pub use engine::{GenerateParams, GenerationStats, TokenEvent};
pub use kernels::BackendPreference;
use kernels::Device;

/// A loaded model with a reusable inference session.
pub struct Model(
    std::sync::Arc<engine::Engine>,
    #[cfg(feature = "_server")] std::path::PathBuf,
);

impl Model {
    /// Load with automatic device selection and default inference settings.
    pub fn load(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let device = Device::init(BackendPreference::Auto)?;
        let path = path.as_ref().to_owned();
        Ok(Self(
            std::sync::Arc::new(engine::Engine::load(
                device,
                &path,
                EngineConfig::default(),
            )?),
            #[cfg(feature = "_server")]
            path,
        ))
    }

    /// Generate a completion for a prompt.
    pub fn generate(&self, prompt: &str, params: &GenerateParams) -> anyhow::Result<String> {
        Ok(self.0.generate_text(prompt, params)?.0)
    }

    /// Stream generated tokens into an unbounded channel.
    pub fn stream(
        &self,
        prompt: &str,
        params: &GenerateParams,
        tx: tokio::sync::mpsc::UnboundedSender<TokenEvent>,
    ) -> anyhow::Result<GenerationStats> {
        let tokens = self
            .0
            .tokenizer
            .encode(prompt, self.0.tokenizer.add_bos_token);
        Ok(self.0.generate_tokens(&tokens, params, Some(tx))?.1)
    }

    /// Access tensor, activation and adapter operations.
    #[cfg(feature = "research")]
    pub fn research(&self) -> &engine::Engine {
        &self.0
    }
}

// Keep implementation modules private even when Cargo unifies features.
#[cfg(any(feature = "_tooling", feature = "research"))]
macro_rules! expose_modules {
    ($($name:ident),* $(,)?) => {
        $(pub mod $name { pub use crate::$name::*; })*
    };
}

#[cfg(feature = "research")]
pub mod research {
    expose_modules!(dist, engine, gguf, kernels, kv, models, tokenizer);
}

#[cfg(feature = "_tooling")]
#[doc(hidden)]
pub mod tooling {
    expose_modules!(
        bench, catalog, core, dist, engine, gguf, hal, kernels, kv, ledger, models, npu, objects,
        plan, quant, residency, sched, sim, tokenizer, topo
    );
}

#[cfg(feature = "_server")]
#[doc(hidden)]
pub mod serving;

// The CLI exercises the full module tree. Smaller consumers leave internal
// helpers and re-exports unused. Workspace linting enables _tooling.
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod bench;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod catalog;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod core;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod dist;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod engine;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod gguf;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
pub(crate) mod grammar;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod hal;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod kernels;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod kv;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod ledger;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod models;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod npu;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod objects;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod plan;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod quant;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod residency;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod sched;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod sim;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
pub(crate) mod spec;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod tokenizer;
#[cfg_attr(not(feature = "_tooling"), allow(dead_code, unused_imports))]
mod topo;
