use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use dubu_core::DubuShardFile;
use dubu_engine::{Engine, GenerateParams};
use dubu_tokenizer::ChatMessage;
use http::{Method, Request, Uri};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::schema::{MemoryFootprint, RunProvenance, SloConfig, finite_or_zero};
use crate::stats::{LatencySummary, sha256_bytes, sha256_file};

#[derive(Debug, Clone)]
pub struct BenchGenRequest {
    pub messages: Option<Vec<ChatMessage>>,
    pub raw_prompt: Option<String>,
    pub token_ids: Option<Vec<u32>>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
}

impl Default for BenchGenRequest {
    fn default() -> Self {
        Self {
            messages: None,
            raw_prompt: None,
            token_ids: None,
            max_tokens: 128,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            stop_tokens: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchGenResponse {
    pub text: String,
    pub token_ids: Option<Vec<u32>>,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub itl_ms: Vec<f64>,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub effective_bandwidth_gbs: Option<f64>,
    pub peak_bandwidth_pct: Option<f64>,
    pub kernel_launches: Option<u64>,
    pub comm_ms: Option<f64>,
    pub allreduce_calls: Option<u64>,
    pub wall_ms: f64,
    pub hit_max_tokens: bool,
    pub met_slo: bool,
}

impl BenchGenResponse {
    pub fn evaluate_slo(&mut self, slo: &SloConfig) {
        let itl_summary = LatencySummary::from_samples(&self.itl_ms);
        let itl_ok = self.itl_ms.is_empty() || itl_summary.p95 <= slo.itl_p95_ms;
        let tpot_ok = self.tpot_ms <= 0.0 || self.tpot_ms <= slo.tpot_ms;
        self.met_slo = self.ttft_ms <= slo.ttft_ms && itl_ok && tpot_ok;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HttpEndpointKind {
    OpenAi,
    LlamaCpp,
}

impl HttpEndpointKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "openai" | "oai" => Ok(Self::OpenAi),
            "llama" | "llama-cpp" | "llamacpp" => Ok(Self::LlamaCpp),
            other => bail!("unknown endpoint-kind '{other}' (expected openai or llama-cpp)"),
        }
    }
}

pub struct NativeEngineTarget {
    pub engine: Arc<Engine>,
    pub label: String,
    pub model_path: PathBuf,
    pub model_sha256: Option<String>,
    pub model_file_bytes: u64,
    pub quant_recipe: Option<String>,
    pub repack_soa: bool,
    pub dist_mode: String,
    pub world_size: usize,
    pub transport: Option<String>,
    pub speculative_ngram: bool,
    pub speculative_mtp: bool,
    pub speculative_self_draft: bool,
    pub speculative_draft_k: usize,
    pub moe_spec_expert_budget: Option<usize>,
}

impl NativeEngineTarget {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: Arc<Engine>,
        label: impl Into<String>,
        model_path: PathBuf,
        repack_soa: bool,
        dist_mode: impl Into<String>,
        world_size: usize,
        transport: Option<String>,
        hash_model_file: bool,
    ) -> Result<Self> {
        let resolved = resolve_model_artifact_path(&model_path);
        let model_file_bytes = std::fs::metadata(&resolved).map(|m| m.len()).unwrap_or(0);
        let model_sha256 = if hash_model_file && resolved.is_file() {
            Some(sha256_file(&resolved)?)
        } else {
            None
        };
        let quant_recipe = if resolved.is_file() && DubuShardFile::is_dubu_shard(&resolved) {
            DubuShardFile::open(&resolved)
                .ok()
                .map(|s| s.header.recipe.clone())
        } else {
            None
        };
        Ok(Self {
            engine,
            label: label.into(),
            model_path: resolved,
            model_sha256,
            model_file_bytes,
            quant_recipe,
            repack_soa,
            dist_mode: dist_mode.into(),
            world_size,
            transport,
            speculative_ngram: false,
            speculative_mtp: false,
            speculative_self_draft: false,
            speculative_draft_k: 0,
            moe_spec_expert_budget: None,
        })
    }

    pub fn with_speculative(
        mut self,
        ngram: bool,
        mtp: bool,
        self_draft: bool,
        draft_k: usize,
        moe_spec_expert_budget: Option<usize>,
    ) -> Self {
        self.speculative_ngram = ngram;
        self.speculative_mtp = mtp;
        self.speculative_self_draft = self_draft;
        self.speculative_draft_k = draft_k;
        self.moe_spec_expert_budget = moe_spec_expert_budget;
        self
    }

    pub fn tokenizer_sha256(&self) -> String {
        let mut buf = Vec::new();
        for tok in &self.engine.tokenizer.tokens {
            buf.extend_from_slice(tok.as_bytes());
            buf.push(0);
        }
        buf.extend_from_slice(&self.engine.tokenizer.eos_token_id.to_le_bytes());
        if let Some(bos) = self.engine.tokenizer.bos_token_id {
            buf.extend_from_slice(&bos.to_le_bytes());
        }
        sha256_bytes(&buf)
    }

    pub fn chat_template_sha256(&self) -> Option<String> {
        self.engine
            .tokenizer
            .chat_template
            .as_ref()
            .map(|t| sha256_bytes(t.as_bytes()))
    }

    pub fn memory_footprint(&self) -> MemoryFootprint {
        let gpu_weight_bytes = self.engine.model.weights.total_gpu_bytes;
        let kv_cache_bytes = self.engine.kv_cache_bytes();
        let scratch_bytes = self.engine.scratch_bytes();
        let bytes_per_decode_token = self.engine.model.bytes_per_decode_token();
        let total_params_est = estimate_model_params(&self.engine.model.config);
        let estimated_bpw = if total_params_est > 0 && gpu_weight_bytes > 0 {
            Some(finite_or_zero(
                (gpu_weight_bytes as f64 * 8.0) / (total_params_est as f64),
            ))
        } else {
            None
        };
        MemoryFootprint {
            model_file_bytes: self.model_file_bytes,
            gpu_weight_bytes,
            kv_cache_bytes,
            scratch_bytes,
            total_resident_bytes: gpu_weight_bytes + kv_cache_bytes + scratch_bytes,
            bytes_per_decode_token,
            estimated_bpw,
        }
    }

    pub fn provenance(&self, corpus_sha256: BTreeMap<String, String>) -> RunProvenance {
        let mem = self.memory_footprint();
        let p = self.engine.profile();
        RunProvenance {
            engine_kind: "dubu-engine-native".to_owned(),
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            model_id: self
                .model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&self.label)
                .to_owned(),
            model_path: Some(self.model_path.display().to_string()),
            model_sha256: self.model_sha256.clone(),
            model_file_bytes: Some(self.model_file_bytes),
            arch: Some(format!("{:?}", self.engine.model.config.arch)),
            quant_recipe: self.quant_recipe.clone(),
            effective_bpw: mem.estimated_bpw,
            kv_dtype: Some(format!("{:?}", self.engine.kv_dtype())),
            max_context_len: Some(self.engine.max_context_len()),
            repack_soa: Some(self.repack_soa),
            tokenizer_sha256: Some(self.tokenizer_sha256()),
            vocab_size: Some(self.engine.tokenizer.vocab_size()),
            chat_template_sha256: self.chat_template_sha256(),
            backend: p.backend_name.clone(),
            device_name: p.name.clone(),
            device_fingerprint: Some(self.engine.dev.fingerprint.clone()),
            peak_bandwidth_gbs: Some(p.estimated_bandwidth_gbs),
            dist_mode: self.dist_mode.clone(),
            world_size: self.world_size,
            transport: self.transport.clone(),
            corpus_sha256,
        }
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        self.engine.format_chat(messages)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.engine
            .tokenizer
            .encode(text, self.engine.tokenizer.add_bos_token)
    }

    pub fn generate(&self, req: &BenchGenRequest, slo: &SloConfig) -> Result<BenchGenResponse> {
        let params = GenerateParams {
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            seed: req.seed,
            stop_tokens: req.stop_tokens.clone(),
            speculative_ngram: self.speculative_ngram,
            speculative_mtp: self.speculative_mtp,
            speculative_self_draft: self.speculative_self_draft,
            speculative_draft_k: self.speculative_draft_k,
            moe_spec_expert_budget: self.moe_spec_expert_budget,
            ..GenerateParams::default()
        };
        let t0 = Instant::now();
        let (token_ids, text, stats) = if let Some(ids) = &req.token_ids {
            let (out_ids, st) = self.engine.generate_tokens_isolated(ids, &params, None)?;
            let decoded = self.engine.tokenizer.decode(&out_ids, true);
            (out_ids, decoded, st)
        } else if let Some(msgs) = &req.messages {
            let formatted = self.engine.format_chat(msgs);
            let ids = self
                .engine
                .tokenizer
                .encode(&formatted, self.engine.tokenizer.add_bos_token);
            let (out_ids, st) = self.engine.generate_tokens_isolated(&ids, &params, None)?;
            let decoded = self.engine.tokenizer.decode(&out_ids, true);
            (out_ids, decoded, st)
        } else {
            let prompt = req.raw_prompt.as_deref().unwrap_or("");
            let ids = self
                .engine
                .tokenizer
                .encode(prompt, self.engine.tokenizer.add_bos_token);
            let (out_ids, st) = self.engine.generate_tokens_isolated(&ids, &params, None)?;
            let decoded = self.engine.tokenizer.decode(&out_ids, true);
            (out_ids, decoded, st)
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let hit_max_tokens = stats.generated_tokens >= req.max_tokens
            && token_ids
                .last()
                .is_none_or(|t| !self.engine.tokenizer.is_stop_token(*t));
        let mut resp = BenchGenResponse {
            text,
            token_ids: Some(token_ids),
            prompt_tokens: stats.prompt_tokens,
            output_tokens: stats.generated_tokens,
            ttft_ms: finite_or_zero(stats.ttft_ms),
            tpot_ms: finite_or_zero(stats.tpot_ms),
            itl_ms: stats.itl_ms,
            prefill_tok_s: finite_or_zero(stats.prefill_tok_s),
            decode_tok_s: finite_or_zero(stats.decode_tok_s),
            effective_bandwidth_gbs: Some(finite_or_zero(stats.effective_bandwidth_gbs)),
            peak_bandwidth_pct: Some(finite_or_zero(stats.peak_bandwidth_pct)),
            kernel_launches: Some(stats.kernel_launches),
            comm_ms: Some(finite_or_zero(stats.comm_ms)),
            allreduce_calls: Some(stats.allreduce_calls),
            wall_ms: finite_or_zero(wall_ms),
            hit_max_tokens,
            met_slo: false,
        };
        resp.evaluate_slo(slo);
        Ok(resp)
    }
}

#[derive(Debug, Clone)]
pub struct HttpOpenAiTarget {
    pub base_url: String,
    pub model_id: String,
    pub label: String,
    pub api_key: Option<String>,
    pub kind: HttpEndpointKind,
    pub timeout_secs: u64,
    pub max_context_len: usize,
    pub kv_dtype: Option<String>,
}

impl HttpOpenAiTarget {
    pub fn new(
        base_url: impl Into<String>,
        model_id: impl Into<String>,
        label: impl Into<String>,
        api_key: Option<String>,
        kind: HttpEndpointKind,
        max_context_len: usize,
        kv_dtype: Option<String>,
    ) -> Result<Self> {
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        let uri: Uri = base_url
            .parse()
            .with_context(|| format!("invalid endpoint URL '{base_url}'"))?;
        match uri.scheme_str() {
            Some("http") => {}
            Some("https") => {
                bail!(
                    "HTTPS endpoints are not supported by the dependency-free HTTP/1.1 client ({base_url}); point to a local http:// tunnel or loopback server"
                );
            }
            other => bail!("unsupported URL scheme {:?} in '{base_url}'", other),
        }
        if uri.host().is_none() {
            bail!("endpoint URL '{base_url}' is missing a host");
        }
        Ok(Self {
            base_url,
            model_id: model_id.into(),
            label: label.into(),
            api_key,
            kind,
            timeout_secs: 180,
            max_context_len,
            kv_dtype,
        })
    }

    pub fn provenance(&self, corpus_sha256: BTreeMap<String, String>) -> RunProvenance {
        let engine_kind = match self.kind {
            HttpEndpointKind::OpenAi => "http-openai".to_owned(),
            HttpEndpointKind::LlamaCpp => "http-llama".to_owned(),
        };
        RunProvenance {
            engine_kind,
            engine_version: "external-http".to_owned(),
            model_id: self.model_id.clone(),
            model_path: Some(self.base_url.clone()),
            model_sha256: None,
            model_file_bytes: None,
            arch: None,
            quant_recipe: None,
            effective_bpw: None,
            kv_dtype: self.kv_dtype.clone(),
            max_context_len: Some(self.max_context_len),
            repack_soa: None,
            tokenizer_sha256: None,
            vocab_size: None,
            chat_template_sha256: None,
            backend: "http".to_owned(),
            device_name: self.base_url.clone(),
            device_fingerprint: None,
            peak_bandwidth_gbs: None,
            dist_mode: "http".to_owned(),
            world_size: 1,
            transport: Some("http1".to_owned()),
            corpus_sha256,
        }
    }

    fn parse_host_port_prefix(&self) -> Result<(String, String, String)> {
        let uri: Uri = self.base_url.parse()?;
        let host = uri.host().context("missing host")?.to_owned();
        let port = uri.port_u16().unwrap_or(80);
        let addr = format!("{host}:{port}");
        let host_hdr = if uri.port_u16().is_some() {
            format!("{host}:{port}")
        } else {
            host
        };
        let prefix = uri.path().trim_end_matches('/').to_owned();
        Ok((addr, host_hdr, prefix))
    }

    pub async fn generate_stream_async(
        &self,
        req: &BenchGenRequest,
        slo: &SloConfig,
    ) -> Result<BenchGenResponse> {
        let (addr, host_hdr, prefix) = self.parse_host_port_prefix()?;
        let (path, payload) = if let Some(msgs) = &req.messages {
            let messages_json: Vec<Value> = msgs
                .iter()
                .map(|m| json!({"role": m.role, "content": m.content}))
                .collect();
            (
                format!("{prefix}/v1/chat/completions"),
                json!({
                    "model": self.model_id,
                    "messages": messages_json,
                    "max_tokens": req.max_tokens,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }),
            )
        } else {
            let prompt = req.raw_prompt.clone().unwrap_or_else(|| {
                req.token_ids
                    .as_ref()
                    .map(|ids| {
                        ids.iter()
                            .map(|id| format!("t{}", id % 997))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default()
            });
            (
                format!("{prefix}/v1/completions"),
                json!({
                    "model": self.model_id,
                    "prompt": prompt,
                    "max_tokens": req.max_tokens,
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "seed": req.seed,
                    "stream": true,
                }),
            )
        };

        let body_bytes = serde_json::to_vec(&payload)?;
        let timeout = Duration::from_secs(self.timeout_secs.max(5));

        tokio::time::timeout(timeout, async {
            let t0 = Instant::now();
            let stream = TcpStream::connect(&addr)
                .await
                .with_context(|| format!("failed to connect to {addr}"))?;
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await?;
            tokio::spawn(async move {
                let _ = conn.await;
            });

            let mut builder = Request::builder()
                .method(Method::POST)
                .uri(path)
                .header("Host", &host_hdr)
                .header("Content-Type", "application/json")
                .header("Accept", "text/event-stream");
            if let Some(key) = &self.api_key {
                builder = builder.header("Authorization", format!("Bearer {key}"));
            }
            let http_req = builder.body(Full::new(Bytes::from(body_bytes)))?;
            let mut http_resp = sender.send_request(http_req).await?;
            let status = http_resp.status();
            if !status.is_success() {
                let err_bytes = http_resp.into_body().collect().await?.to_bytes();
                let snippet = String::from_utf8_lossy(&err_bytes);
                bail!("HTTP {} from {}: {}", status, self.base_url, snippet);
            }

            let mut text = String::new();
            let mut line_buf = String::new();
            let mut first_token_at: Option<Instant> = None;
            let mut last_token_at: Option<Instant> = None;
            let mut itl_ms = Vec::new();
            let mut chunk_tokens = 0usize;
            let mut usage_prompt: Option<usize> = None;
            let mut usage_completion: Option<usize> = None;
            let mut finish_reason: Option<String> = None;

            while let Some(frame_res) = http_resp.frame().await {
                let frame = frame_res?;
                if let Some(data) = frame.data_ref() {
                    line_buf.push_str(&String::from_utf8_lossy(data));
                    while let Some(nl) = line_buf.find('\n') {
                        let line = line_buf[..nl].trim_end_matches('\r').to_owned();
                        line_buf.drain(..=nl);
                        process_sse_line(
                            &line,
                            &t0,
                            &mut first_token_at,
                            &mut last_token_at,
                            &mut itl_ms,
                            &mut chunk_tokens,
                            &mut text,
                            &mut usage_prompt,
                            &mut usage_completion,
                            &mut finish_reason,
                        );
                    }
                }
            }
            if !line_buf.trim().is_empty() {
                process_sse_line(
                    line_buf.trim(),
                    &t0,
                    &mut first_token_at,
                    &mut last_token_at,
                    &mut itl_ms,
                    &mut chunk_tokens,
                    &mut text,
                    &mut usage_prompt,
                    &mut usage_completion,
                    &mut finish_reason,
                );
            }

            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ttft_ms = first_token_at
                .map(|ft| ft.duration_since(t0).as_secs_f64() * 1000.0)
                .unwrap_or(wall_ms);
            let output_tokens =
                usage_completion.unwrap_or(chunk_tokens.max(usize::from(!text.is_empty())));
            let prompt_tokens = usage_prompt.unwrap_or(0);
            let decode_ms = match (first_token_at, last_token_at) {
                (Some(ft), Some(lt)) if lt > ft => lt.duration_since(ft).as_secs_f64() * 1000.0,
                _ => (wall_ms - ttft_ms).max(0.0),
            };
            let decode_count = output_tokens.saturating_sub(1);
            let tpot_ms = if decode_count > 0 && decode_ms > 0.0 {
                decode_ms / decode_count as f64
            } else if !itl_ms.is_empty() {
                itl_ms.iter().sum::<f64>() / itl_ms.len() as f64
            } else {
                0.0
            };
            let decode_tok_s = if decode_count > 0 && decode_ms > 0.0 {
                (decode_count as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };
            let prefill_tok_s = if prompt_tokens > 0 && ttft_ms > 0.0 {
                (prompt_tokens as f64) / (ttft_ms / 1000.0)
            } else {
                0.0
            };
            let hit_max_tokens =
                finish_reason.as_deref() == Some("length") || output_tokens >= req.max_tokens;

            let mut resp = BenchGenResponse {
                text,
                token_ids: None,
                prompt_tokens,
                output_tokens,
                ttft_ms: finite_or_zero(ttft_ms),
                tpot_ms: finite_or_zero(tpot_ms),
                itl_ms,
                prefill_tok_s: finite_or_zero(prefill_tok_s),
                decode_tok_s: finite_or_zero(decode_tok_s),
                effective_bandwidth_gbs: None,
                peak_bandwidth_pct: None,
                kernel_launches: None,
                comm_ms: None,
                allreduce_calls: None,
                wall_ms: finite_or_zero(wall_ms),
                hit_max_tokens,
                met_slo: false,
            };
            resp.evaluate_slo(slo);
            Ok(resp)
        })
        .await
        .context("HTTP generation timed out")?
    }

    /// Optional `/completion` call with `return_tokens: true` for exact greedy token ID parity
    /// against `llama-server` or `dubu-server`.
    pub async fn generate_llama_tokens_async(
        &self,
        prompt: &str,
        max_tokens: usize,
        seed: u64,
    ) -> Result<(String, Option<Vec<u32>>)> {
        let (addr, host_hdr, prefix) = self.parse_host_port_prefix()?;
        let payload = serde_json::to_vec(&json!({
            "model": self.model_id,
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "seed": seed,
            "return_tokens": true,
        }))?;
        let timeout = Duration::from_secs(self.timeout_secs.max(5));
        tokio::time::timeout(timeout, async {
            let stream = TcpStream::connect(&addr).await?;
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await?;
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let mut builder = Request::builder()
                .method(Method::POST)
                .uri(format!("{prefix}/completion"))
                .header("Host", &host_hdr)
                .header("Content-Type", "application/json");
            if let Some(key) = &self.api_key {
                builder = builder.header("Authorization", format!("Bearer {key}"));
            }
            let http_req = builder.body(Full::new(Bytes::from(payload)))?;
            let resp = sender.send_request(http_req).await?;
            let status = resp.status();
            let bytes = resp.into_body().collect().await?.to_bytes();
            if !status.is_success() {
                bail!(
                    "HTTP {} on /completion: {}",
                    status,
                    String::from_utf8_lossy(&bytes)
                );
            }
            let val: Value = serde_json::from_slice(&bytes)?;
            let text = val
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let token_ids = val.get("tokens").and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as u32))
                    .collect()
            });
            Ok((text, token_ids))
        })
        .await
        .context("HTTP /completion timed out")?
    }

    pub async fn run_concurrent_batch_async(
        &self,
        requests: &[BenchGenRequest],
        concurrency: usize,
        slo: &SloConfig,
    ) -> Result<(Vec<BenchGenResponse>, f64)> {
        let sem = Arc::new(Semaphore::new(concurrency.max(1)));
        let t_wall = Instant::now();
        let mut set = JoinSet::new();
        for (idx, req) in requests.iter().enumerate() {
            let permit = sem.clone().acquire_owned().await?;
            let target = self.clone();
            let req_cloned = req.clone();
            let slo_cloned = slo.clone();
            set.spawn(async move {
                let _p = permit;
                let res = target.generate_stream_async(&req_cloned, &slo_cloned).await;
                res.map(|r| (idx, r))
            });
        }
        let mut out: Vec<Option<BenchGenResponse>> = vec![None; requests.len()];
        while let Some(joined) = set.join_next().await {
            let (idx, resp) = joined??;
            out[idx] = Some(resp);
        }
        let wall_secs = t_wall.elapsed().as_secs_f64();
        let ordered = out
            .into_iter()
            .map(|r| r.context("missing concurrent response"))
            .collect::<Result<Vec<_>>>()?;
        Ok((ordered, wall_secs))
    }
}

#[allow(clippy::too_many_arguments)]
fn process_sse_line(
    line: &str,
    _t0: &Instant,
    first_token_at: &mut Option<Instant>,
    last_token_at: &mut Option<Instant>,
    itl_ms: &mut Vec<f64>,
    chunk_tokens: &mut usize,
    text: &mut String,
    usage_prompt: &mut Option<usize>,
    usage_completion: &mut Option<usize>,
    finish_reason: &mut Option<String>,
) {
    let Some(data) = line.strip_prefix("data:") else {
        return;
    };
    let payload = data.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return;
    }
    let Ok(val) = serde_json::from_str::<Value>(payload) else {
        return;
    };
    if let Some(usage) = val.get("usage") {
        if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            *usage_prompt = Some(pt as usize);
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            *usage_completion = Some(ct as usize);
        }
    }
    if let Some(choice) = val
        .get("choices")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
    {
        if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
            *finish_reason = Some(fr.to_owned());
        }
        let piece = choice
            .get("delta")
            .and_then(|d| d.get("content"))
            .and_then(|c| c.as_str())
            .or_else(|| choice.get("text").and_then(|t| t.as_str()));
        if let Some(p) = piece
            && !p.is_empty()
        {
            let now = Instant::now();
            if let Some(prev) = *last_token_at {
                itl_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
            } else {
                *first_token_at = Some(now);
            }
            *last_token_at = Some(now);
            *chunk_tokens += 1;
            text.push_str(p);
        }
    }
}

pub fn resolve_model_artifact_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        let rank0 = path.join("rank0.dubu-shard");
        if rank0.is_file() {
            return rank0;
        }
    }
    path.to_path_buf()
}

fn estimate_model_params(cfg: &dubu_models::ModelConfig) -> u64 {
    let h = cfg.hidden_size as u64;
    let vocab = cfg.vocab_size as u64;
    let emb = h * vocab * 2;
    let n_layers = cfg.n_layers as u64;
    let attn = n_layers * (h * (cfg.q_dim() as u64) * 2 + h * (cfg.kv_dim() as u64) * 2);
    let ffn_unit = if cfg.n_experts > 0 {
        (cfg.n_experts as u64) * (cfg.expert_intermediate_size as u64) * h * 3
    } else {
        (cfg.intermediate_size as u64) * h * 3
    };
    emb + attn + n_layers * ffn_unit
}

pub enum BenchTarget<'a> {
    Native(&'a NativeEngineTarget),
    Http(&'a HttpOpenAiTarget),
}

impl<'a> BenchTarget<'a> {
    pub fn label(&self) -> &str {
        match self {
            Self::Native(t) => &t.label,
            Self::Http(t) => &t.label,
        }
    }

    pub fn max_context_len(&self) -> usize {
        match self {
            Self::Native(t) => t.engine.max_context_len(),
            Self::Http(t) => t.max_context_len,
        }
    }

    pub fn format_chat_text(&self, messages: &[ChatMessage]) -> String {
        match self {
            Self::Native(t) => t.format_chat(messages),
            Self::Http(_) => messages
                .iter()
                .map(|m| format!("{}: {}", m.role.to_ascii_uppercase(), m.content))
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    pub fn estimate_tokens(&self, text: &str) -> usize {
        match self {
            Self::Native(t) => t.encode(text).len(),
            Self::Http(_) => text.len().div_ceil(4),
        }
    }

    pub async fn generate_async(
        &self,
        req: &BenchGenRequest,
        slo: &SloConfig,
    ) -> Result<BenchGenResponse> {
        match self {
            Self::Native(t) => {
                let engine = t.engine.clone();
                let label = t.label.clone();
                let model_path = t.model_path.clone();
                let model_sha256 = t.model_sha256.clone();
                let model_file_bytes = t.model_file_bytes;
                let quant_recipe = t.quant_recipe.clone();
                let repack_soa = t.repack_soa;
                let dist_mode = t.dist_mode.clone();
                let world_size = t.world_size;
                let transport = t.transport.clone();
                let speculative_ngram = t.speculative_ngram;
                let speculative_mtp = t.speculative_mtp;
                let speculative_self_draft = t.speculative_self_draft;
                let speculative_draft_k = t.speculative_draft_k;
                let moe_spec_expert_budget = t.moe_spec_expert_budget;
                let req_owned = req.clone();
                let slo_owned = slo.clone();
                tokio::task::spawn_blocking(move || {
                    let wrapper = NativeEngineTarget {
                        engine,
                        label,
                        model_path,
                        model_sha256,
                        model_file_bytes,
                        quant_recipe,
                        repack_soa,
                        dist_mode,
                        world_size,
                        transport,
                        speculative_ngram,
                        speculative_mtp,
                        speculative_self_draft,
                        speculative_draft_k,
                        moe_spec_expert_budget,
                    };
                    wrapper.generate(&req_owned, &slo_owned)
                })
                .await?
            }
            Self::Http(t) => t.generate_stream_async(req, slo).await,
        }
    }
}
