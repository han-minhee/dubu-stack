//! Local inference SDK for GGUF and native `.dubu` models.
//!
//! Use [`Model::load`] for default settings, [`Model::builder`] for explicit backend, context,
//! KV cache, execution recipe, NPU offload, or SSD offload configuration, and enable the
//! `research` feature for low-level tensor, activation, adapter, and distributed access.
//!
//! # Quick Start
//!
//! ```no_run
//! use dubu::{BackendPreference, ChatMessage, GenerateParams, KvDType, Model};
//!
//! # fn main() -> anyhow::Result<()> {
//! let model = Model::builder("path/to/model.gguf")
//!     .backend(BackendPreference::Auto)
//!     .max_context_len(8192)
//!     .kv_dtype(KvDType::Q8)
//!     .load()?;
//!
//! let reply = model.chat(
//!     &[ChatMessage {
//!         role: "user".to_owned(),
//!         content: "Summarize Rust ownership in one sentence.".to_owned(),
//!     }],
//!     &GenerateParams::default(),
//! )?;
//! println!("{reply}");
//! # Ok(())
//! # }
//! ```

use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use dubu_core::core::{KvDType, NpuMode, SsdOffloadConfig};
use dubu_engine::engine::{Engine, EngineConfig};
pub use dubu_engine::engine::{GenerateParams, GenerationStats, TokenEvent};
pub use dubu_kernels::kernels::BackendPreference;
use dubu_kernels::kernels::Device;
pub use dubu_tokenizer::tokenizer::ChatMessage;

/// A loaded model with a reusable inference session.
pub struct Model {
    engine: Arc<Engine>,
    path: PathBuf,
}

/// Fluent builder for configuring and loading a [`Model`].
pub struct ModelBuilder {
    path: PathBuf,
    backend: BackendPreference,
    config: EngineConfig,
}

impl ModelBuilder {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            backend: BackendPreference::Auto,
            config: EngineConfig::default(),
        }
    }

    /// Select the compute backend (`Auto`, `Wgpu`, `Vulkan`, `Metal`, `MetalNative`, `Hip`, `Cuda`, `Cpu`).
    pub fn backend(mut self, backend: BackendPreference) -> Self {
        self.backend = backend;
        self
    }

    /// Override maximum context length in tokens.
    pub fn max_context_len(mut self, max_context_len: usize) -> Self {
        self.config.max_context_len = max_context_len;
        self
    }

    /// Override KV cache dtype (`f16`, `q8`, `q4`, `k4v3`, `k4v2`).
    pub fn kv_dtype(mut self, kv_dtype: KvDType) -> Self {
        self.config.kv_dtype = kv_dtype;
        self.config.kv_dtype_explicit = true;
        self
    }

    /// Override maximum prefill/batch scratch size in tokens.
    pub fn max_batch(mut self, max_batch: usize) -> Self {
        self.config.max_batch = max_batch;
        self
    }

    /// Select an execution recipe (e.g. `"auto"`, `"uma"`, `"discrete"`).
    pub fn recipe(mut self, recipe: impl Into<String>) -> Self {
        self.config.recipe = recipe.into();
        self
    }

    /// Configure the NPU offload mode (e.g. `NpuMode::Off`, `NpuMode::Auto`).
    pub fn npu_mode(mut self, mode: NpuMode) -> Self {
        self.config.npu_offload.mode = mode;
        self
    }

    /// Configure SSD weight/KV offload settings for large models.
    pub fn ssd_offload(mut self, ssd_offload: SsdOffloadConfig) -> Self {
        self.config.load_options.ssd_offload = ssd_offload;
        self
    }

    /// Load the model with the configured settings.
    pub fn load(self) -> anyhow::Result<Model> {
        dubu_npu::npu::register_topo_probe();
        let device = Device::init(self.backend)?;
        let engine = Arc::new(Engine::load(device, &self.path, self.config)?);
        Ok(Model {
            engine,
            path: self.path,
        })
    }
}

impl Model {
    /// Create a fluent [`ModelBuilder`] for `path`.
    pub fn builder(path: impl AsRef<Path>) -> ModelBuilder {
        ModelBuilder::new(path.as_ref().to_owned())
    }

    /// Load with automatic device selection and default inference settings.
    pub fn load(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        Self::builder(path).load()
    }

    /// Generate a completion for a raw prompt.
    pub fn generate(&self, prompt: &str, params: &GenerateParams) -> anyhow::Result<String> {
        Ok(self.engine.generate_text(prompt, params)?.0)
    }

    /// Format a conversation with the model's chat template and generate a reply.
    pub fn chat(
        &self,
        messages: &[ChatMessage],
        params: &GenerateParams,
    ) -> anyhow::Result<String> {
        let prompt = self.engine.format_chat(messages);
        self.generate(&prompt, params)
    }

    /// Format a conversation with explicit reasoning toggle and generate a reply.
    pub fn chat_with_reasoning(
        &self,
        messages: &[ChatMessage],
        reasoning: bool,
        params: &GenerateParams,
    ) -> anyhow::Result<String> {
        let prompt = self.engine.format_chat_with_reasoning(messages, reasoning);
        self.generate(&prompt, params)
    }

    /// Stream generated tokens into an unbounded channel.
    pub fn stream(
        &self,
        prompt: &str,
        params: &GenerateParams,
        tx: tokio::sync::mpsc::UnboundedSender<TokenEvent>,
    ) -> anyhow::Result<GenerationStats> {
        let tokens = self
            .engine
            .tokenizer
            .encode(prompt, self.engine.tokenizer.add_bos_token);
        Ok(self.engine.generate_tokens(&tokens, params, Some(tx))?.1)
    }

    /// Return the underlying [`Engine`] handle (used by `dubu-server` and embedding hosts).
    pub fn engine_arc(&self) -> Arc<Engine> {
        Arc::clone(&self.engine)
    }

    /// Return the model path used to load this session.
    pub fn model_path(&self) -> &Path {
        &self.path
    }

    /// Access tensor, activation, and adapter operations (requires the `research` feature).
    #[cfg(feature = "research")]
    pub fn research(&self) -> &Engine {
        &self.engine
    }
}

/// Low-level research APIs exposed under the `research` Cargo feature (consumed by `dubu-jjigae`).
#[cfg(feature = "research")]
pub mod research {
    pub use dubu_core::gguf;
    pub use dubu_dist::dist;
    pub use dubu_engine::engine;
    pub use dubu_kernels::kernels;
    pub use dubu_kv::kv;
    pub use dubu_models::models;
    pub use dubu_tokenizer::tokenizer;
}
