//! Model hyperparameters, extracted from GGUF metadata by `gguf::read_metadata`.

#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    /// GGUF `general.architecture` (e.g. "qwen2", "llama").
    pub arch: String,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub hidden_size: usize,
    pub ffn_hidden: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f64,
    pub vocab_size: usize,
    /// Neox-style (rotate-half) RoPE vs. GPT-J interleaved. qwen2/llama GGUFs
    /// use neox-style in candle's quantized implementations.
    pub rope_neox: bool,
    /// Attention has QKV biases (true for qwen2, false for llama).
    pub qkv_bias: bool,
    /// `output.weight` absent -> LM head shares the token-embedding matrix.
    pub tied_embeddings: bool,
}

impl ModelConfig {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}
