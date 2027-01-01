//! Heterogeneous NPU speculative drafting & SRAM lookahead helpers.
//!
//! Includes:
//! - [`HttpNpuDraftSource`]: pure-Rust loopback HTTP/1.1 client calling an external NPU-hosted
//!   drafter (e.g. FastFlowLM on AMD XDNA 2 or a local QNN daemon) without touching GPU memory or
//!   bandwidth.
//! - [`AsyncSpeculativeDrafter`]: background lookahead wrapper overlapping NPU draft generation
//!   with GPU verification / USB4-RDMA collective waits.
//! - [`SramLookaheadHelper`]: lightweight host/NPU predictor for 1-layer-ahead MoE top-K expert
//!   prefetching and INT8 KV block scoring.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

use crate::npu::backend::DraftTokenSource;
use crate::npu::error::{NpuError, Result};

/// Parsed HTTP endpoint (`host:port` + base path).
#[derive(Debug, Clone, PartialEq, Eq)]
struct HttpTarget {
    addr: String,
    host_header: String,
    path_prefix: String,
}

impl HttpTarget {
    fn parse(url: &str) -> Result<Self> {
        let trimmed = url.trim().trim_end_matches('/');
        let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
            NpuError::ExecutionFailed(format!("only http:// draft URLs supported: {url}"))
        })?;
        let (host_port, path) = match rest.split_once('/') {
            Some((hp, p)) => (hp, format!("/{p}")),
            None => (rest, String::new()),
        };
        let addr = if host_port.contains(':') {
            host_port.to_owned()
        } else {
            format!("{host_port}:80")
        };
        Ok(Self {
            addr,
            host_header: host_port.to_owned(),
            path_prefix: path,
        })
    }
}

/// Callback encoding token IDs to prompt text.
pub type PromptEncoder = Box<dyn Fn(&[u32]) -> Result<String> + Send + Sync>;

/// Callback decoding completion text to token IDs.
pub type TokenDecoder = Box<dyn Fn(&str) -> Result<Vec<u32>> + Send + Sync>;

/// Callback type converting token IDs to prompt text and response text back to token IDs
/// using the target model's tokenizer.
pub type TokenCodec = (PromptEncoder, TokenDecoder);

/// Speculative drafter querying an external NPU inference server (such as FastFlowLM on XDNA 2)
/// over `/v1/completions` using zero GPU compute or VRAM.
pub struct HttpNpuDraftSource {
    target: HttpTarget,
    model_name: String,
    timeout: Duration,
    encode_prompt: PromptEncoder,
    decode_tokens: TokenDecoder,
}

impl HttpNpuDraftSource {
    pub fn new(
        base_url: &str,
        model_name: impl Into<String>,
        timeout: Duration,
        codec: TokenCodec,
    ) -> Result<Self> {
        Ok(Self {
            target: HttpTarget::parse(base_url)?,
            model_name: model_name.into(),
            timeout,
            encode_prompt: codec.0,
            decode_tokens: codec.1,
        })
    }

    fn post_completions(&self, prompt: &str, max_tokens: usize) -> Result<String> {
        let mut stream = TcpStream::connect(&self.target.addr)
            .map_err(|e| NpuError::ExecutionFailed(format!("connect {}: {e}", self.target.addr)))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let body = serde_json::json!({
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();

        let path = format!("{}/v1/completions", self.target.path_prefix);
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.target.host_header,
            body.len(),
            body
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| NpuError::ExecutionFailed(format!("write draft request: {e}")))?;

        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .map_err(|e| NpuError::ExecutionFailed(format!("read draft response: {e}")))?;
        let text = String::from_utf8_lossy(&raw);
        let (_, json_body) = text.split_once("\r\n\r\n").ok_or_else(|| {
            NpuError::ExecutionFailed("malformed HTTP response from NPU drafter".into())
        })?;
        let val: serde_json::Value = serde_json::from_str(json_body.trim())
            .map_err(|e| NpuError::ExecutionFailed(format!("parse draft JSON: {e}")))?;
        let completion = val["choices"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        Ok(completion)
    }
}

impl DraftTokenSource for HttpNpuDraftSource {
    fn name(&self) -> &'static str {
        "http-npu-drafter"
    }

    fn propose(&mut self, history: &[u32], max_k: usize) -> Result<Vec<u32>> {
        if history.is_empty() || max_k == 0 {
            return Ok(Vec::new());
        }
        let prompt = (self.encode_prompt)(history)?;
        let text = self.post_completions(&prompt, max_k)?;
        let mut toks = (self.decode_tokens)(&text)?;
        toks.truncate(max_k);
        Ok(toks)
    }

    fn reset(&mut self) {}

    fn weights_bytes(&self) -> u64 {
        0
    }
}

enum AsyncCmd {
    Prefetch { history: Vec<u32>, max_k: usize },
    Reset,
    Shutdown,
}

/// Asynchronous speculative draft pipeline wrapper that overlaps NPU draft lookahead
/// with target-GPU verification or distributed USB4-RDMA collectives.
pub struct AsyncSpeculativeDrafter {
    name: &'static str,
    weights_bytes: u64,
    tx: Sender<AsyncCmd>,
    rx: Receiver<(Vec<u32>, Result<Vec<u32>>)>,
    pending: VecDeque<(Vec<u32>, Vec<u32>)>,
    worker: Option<thread::JoinHandle<()>>,
}

impl AsyncSpeculativeDrafter {
    pub fn spawn(mut inner: Box<dyn DraftTokenSource>) -> Self {
        let name = inner.name();
        let weights_bytes = inner.weights_bytes();
        let (cmd_tx, cmd_rx) = mpsc::channel::<AsyncCmd>();
        let (res_tx, res_rx) = mpsc::channel::<(Vec<u32>, Result<Vec<u32>>)>();

        let worker = thread::Builder::new()
            .name("dubu-npu-async-draft".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        AsyncCmd::Prefetch { history, max_k } => {
                            let res = inner.propose(&history, max_k);
                            if res_tx.send((history, res)).is_err() {
                                break;
                            }
                        }
                        AsyncCmd::Reset => inner.reset(),
                        AsyncCmd::Shutdown => break,
                    }
                }
            })
            .ok();

        Self {
            name,
            weights_bytes,
            tx: cmd_tx,
            rx: res_rx,
            pending: VecDeque::new(),
            worker,
        }
    }

    /// Trigger asynchronous background draft generation for `predicted_history` while the GPU runs
    /// verification or collective communication.
    pub fn prefetch(&self, predicted_history: Vec<u32>, max_k: usize) {
        let _ = self.tx.send(AsyncCmd::Prefetch {
            history: predicted_history,
            max_k,
        });
    }

    fn drain_ready(&mut self) {
        while let Ok((hist, res)) = self.rx.try_recv() {
            if let Ok(toks) = res {
                if self.pending.len() >= 8 {
                    self.pending.pop_front();
                }
                self.pending.push_back((hist, toks));
            }
        }
    }
}

impl Drop for AsyncSpeculativeDrafter {
    fn drop(&mut self) {
        let _ = self.tx.send(AsyncCmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl DraftTokenSource for AsyncSpeculativeDrafter {
    fn name(&self) -> &'static str {
        self.name
    }

    fn propose(&mut self, history: &[u32], max_k: usize) -> Result<Vec<u32>> {
        self.drain_ready();
        if let Some(pos) = self
            .pending
            .iter()
            .position(|(h, _)| h.as_slice() == history)
        {
            let (_, mut toks) = self.pending.remove(pos).unwrap();
            toks.truncate(max_k);
            return Ok(toks);
        }
        // Miss: issue synchronous request and wait for matching history.
        let _ = self.tx.send(AsyncCmd::Prefetch {
            history: history.to_vec(),
            max_k,
        });
        while let Ok((hist, res)) = self.rx.recv() {
            if hist.as_slice() == history {
                return res.map(|mut t| {
                    t.truncate(max_k);
                    t
                });
            }
            if let Ok(toks) = res {
                if self.pending.len() >= 8 {
                    self.pending.pop_front();
                }
                self.pending.push_back((hist, toks));
            }
        }
        Ok(Vec::new())
    }

    fn reset(&mut self) {
        self.pending.clear();
        while self.rx.try_recv().is_ok() {}
        let _ = self.tx.send(AsyncCmd::Reset);
    }

    fn prefetch(&mut self, predicted_history: &[u32], max_k: usize) {
        AsyncSpeculativeDrafter::prefetch(self, predicted_history.to_vec(), max_k);
    }

    fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }
}

/// Lightweight SRAM-friendly MoE router lookahead and sparse KV block scoring helper.
pub struct SramLookaheadHelper;

impl SramLookaheadHelper {
    /// Score `[n_experts]` logits from `[hidden_dim]` activations and `[n_experts, hidden_dim]`
    /// router weights, returning the `top_k` expert indices for early SSD cold-expert prefetch.
    pub fn predict_topk_experts(
        hidden: &[f32],
        router_w: &[f32],
        n_experts: usize,
        top_k: usize,
    ) -> Vec<usize> {
        let h = hidden.len();
        if h == 0 || n_experts == 0 || top_k == 0 || router_w.len() < n_experts * h {
            return Vec::new();
        }
        let mut scores: Vec<(usize, f32)> = (0..n_experts)
            .map(|e| {
                let row = &router_w[e * h..(e + 1) * h];
                let dot: f32 = row.iter().zip(hidden.iter()).map(|(&w, &x)| w * x).sum();
                (e, dot)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.into_iter().take(top_k).map(|(idx, _)| idx).collect()
    }

    /// Score compressed `i8` block-summary keys against query `q_f32` and return top-`keep_blocks`
    /// indices for sparse long-context KV page selection.
    pub fn score_sparse_kv_blocks(
        q_f32: &[f32],
        block_keys_i8: &[i8],
        block_scales: &[f32],
        keep_blocks: usize,
    ) -> Vec<usize> {
        let hd = q_f32.len();
        let n_blocks = block_scales.len();
        if hd == 0 || n_blocks == 0 || keep_blocks == 0 || block_keys_i8.len() < n_blocks * hd {
            return Vec::new();
        }
        let mut scores: Vec<(usize, f32)> = (0..n_blocks)
            .map(|b| {
                let k_row = &block_keys_i8[b * hd..(b + 1) * hd];
                let dot: f32 = k_row
                    .iter()
                    .zip(q_f32.iter())
                    .map(|(&kb, &qv)| (kb as f32) * qv)
                    .sum();
                (b, dot * block_scales[b])
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores
            .into_iter()
            .take(keep_blocks)
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Resident INT4/FP16 speculative drafter pinned inside an NPU memory budget.
///
/// Proposes `1..=K` tokens (`K <= MAX_SPEC_VERIFY_K = 16`) via an isolated linear projection
/// table on the NPU co-processing `Draft` lane without touching target GPU buffers or KV cache.
pub struct ResidentInt4NpuDrafter {
    session: std::sync::Arc<crate::npu::NpuSession>,
    embed_w_kn_f16: Vec<u16>,
    head_w_kn_f16: Vec<u16>,
    hidden: usize,
    vocab: usize,
    accepted_prefix_len: usize,
    weights_bytes: u64,
}

impl ResidentInt4NpuDrafter {
    pub fn new(
        session: std::sync::Arc<crate::npu::NpuSession>,
        embed_w_kn_f16: Vec<u16>,
        head_w_kn_f16: Vec<u16>,
        hidden: usize,
        vocab: usize,
    ) -> Result<Self> {
        if hidden == 0 || vocab == 0 {
            return Err(NpuError::ExecutionFailed(
                "resident drafter requires non-zero hidden and vocab".into(),
            ));
        }
        if embed_w_kn_f16.len() != vocab * hidden || head_w_kn_f16.len() != hidden * vocab {
            return Err(NpuError::ExecutionFailed(
                "resident drafter weight matrix shape mismatch".into(),
            ));
        }
        let weights_bytes = ((embed_w_kn_f16.len() + head_w_kn_f16.len()) * 2) as u64;
        if let Some(limit) = session.config.max_npu_ram_bytes
            && weights_bytes > limit
        {
            return Err(NpuError::ExecutionFailed(format!(
                "resident drafter weights ({weights_bytes} B) exceed max_npu_ram_bytes ({limit} B)"
            )));
        }
        Ok(Self {
            session,
            embed_w_kn_f16,
            head_w_kn_f16,
            hidden,
            vocab,
            accepted_prefix_len: 0,
            weights_bytes,
        })
    }

    pub fn accepted_prefix_len(&self) -> usize {
        self.accepted_prefix_len
    }

    fn step_one(&self, tok: u32) -> Result<u32> {
        let idx = (tok as usize) % self.vocab;
        let mut h_vec = vec![0.0f32; self.hidden];
        let base = idx * self.hidden;
        for (i, slot) in h_vec.iter_mut().enumerate() {
            *slot = half::f16::from_bits(self.embed_w_kn_f16[base + i]).to_f32();
        }
        let logits = crate::npu::lane::try_gemm_on_lane(
            &self.session,
            crate::npu::lane::NpuLaneKind::Draft,
            &h_vec,
            &self.head_w_kn_f16,
            1,
            self.vocab,
            self.hidden,
        )
        .ok_or_else(|| NpuError::ExecutionFailed("NPU draft lane declined step".into()))?;
        let (best_tok, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0));
        Ok(best_tok as u32)
    }
}

impl DraftTokenSource for ResidentInt4NpuDrafter {
    fn name(&self) -> &'static str {
        "resident-int4-npu-drafter"
    }

    fn propose(&mut self, history: &[u32], max_k: usize) -> Result<Vec<u32>> {
        let Some(&last) = history.last() else {
            return Ok(Vec::new());
        };
        let k = max_k.min(dubu_core::core::MAX_SPEC_VERIFY_K);
        let mut out = Vec::with_capacity(k);
        let mut cur = last;
        for _ in 0..k {
            let next = self.step_one(cur)?;
            out.push(next);
            cur = next;
        }
        Ok(out)
    }

    fn on_accepted(&mut self, accepted: &[u32]) {
        self.accepted_prefix_len = self.accepted_prefix_len.saturating_add(accepted.len());
    }

    fn reset(&mut self) {
        self.accepted_prefix_len = 0;
    }

    fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::backend::reference::NgramDraftSource;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn async_speculative_drafter_serves_prefetched_hit() {
        let inner = Box::new(NgramDraftSource { ngram_n: 2 });
        let mut async_d = AsyncSpeculativeDrafter::spawn(inner);
        let hist = vec![10, 20, 30, 40, 10, 20];
        async_d.prefetch(hist.clone(), 2);
        std::thread::sleep(Duration::from_millis(20));
        let got = async_d.propose(&hist, 2).unwrap();
        assert_eq!(got, vec![30, 40]);
    }

    #[test]
    fn http_npu_drafter_talks_to_local_openai_completions_server() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf);
                let body = r#"{"choices":[{"text":"99 100"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes());
            }
        });

        let codec: TokenCodec = (
            Box::new(|toks| {
                Ok(toks
                    .iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(" "))
            }),
            Box::new(|txt| {
                Ok(txt
                    .split_whitespace()
                    .filter_map(|s| s.parse::<u32>().ok())
                    .collect())
            }),
        );
        let mut client = HttpNpuDraftSource::new(
            &format!("http://127.0.0.1:{port}"),
            "qwen3-0.6b-npu",
            Duration::from_secs(2),
            codec,
        )
        .unwrap();
        let out = client.propose(&[1, 2, 3], 4).unwrap();
        assert_eq!(out, vec![99, 100]);
        let _ = srv.join();
    }

    #[test]
    fn sram_lookahead_predicts_experts_and_sparse_kv() {
        let hidden = vec![1.0, 0.0, -1.0, 0.5];
        let router = vec![
            0.0, 0.0, 0.0, 0.0, // expert 0: 0
            1.0, 0.0, -1.0, 0.0, // expert 1: 2.0
            0.5, 0.0, 0.0, 1.0, // expert 2: 1.0
        ];
        assert_eq!(
            SramLookaheadHelper::predict_topk_experts(&hidden, &router, 3, 2),
            vec![1, 2]
        );
        let q = vec![1.0, 1.0];
        let k_i8 = vec![10i8, 10, 50, 50, -5, 0];
        let scales = vec![0.1, 0.2, 1.0];
        assert_eq!(
            SramLookaheadHelper::score_sparse_kv_blocks(&q, &k_i8, &scales, 2),
            vec![1, 0]
        );
    }

    #[test]
    fn resident_int4_npu_drafter_proposes_advances_and_resets() {
        use crate::npu::backend::{GemmExecutor, NpuSession};
        use dubu_core::core::{DType, NpuMode, NpuOffloadConfig};
        use std::sync::Arc;

        struct ShiftExec;
        impl GemmExecutor for ShiftExec {
            fn name(&self) -> &'static str {
                "shift-exec"
            }
            fn supports_dtype(&self, _: DType) -> bool {
                true
            }
            fn supports_f16_gemm(&self) -> bool {
                true
            }
            fn gemm_f32_with_f16_weights(
                &self,
                x: &[f32],
                w: &[u16],
                b: usize,
                k: usize,
                n: usize,
            ) -> Result<Vec<f32>> {
                let mut out = vec![0.0f32; b * n];
                for bi in 0..b {
                    for ni in 0..n {
                        let mut acc = 0.0f32;
                        for ki in 0..k {
                            acc += x[bi * k + ki] * half::f16::from_bits(w[ki * n + ni]).to_f32();
                        }
                        out[bi * n + ni] = acc;
                    }
                }
                Ok(out)
            }
            fn gemm_q8_0_soa(
                &self,
                _: &[u32],
                _: &[u32],
                _: &[f32],
                _: usize,
                _: usize,
                _: usize,
                _: usize,
                _: usize,
            ) -> Result<Vec<f32>> {
                Err(NpuError::UnsupportedDType("unused".into()))
            }
            fn gemm_q4_0_soa(
                &self,
                _: &[u32],
                _: &[u32],
                _: &[f32],
                _: usize,
                _: usize,
                _: usize,
                _: usize,
            ) -> Result<Vec<f32>> {
                Err(NpuError::UnsupportedDType("unused".into()))
            }
        }

        let base = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Draft,
            ..Default::default()
        });
        let session = Arc::new(NpuSession::from_parts(
            base.capability.clone(),
            base.config.clone(),
            base.calibration_snapshot(),
            base.cache.clone(),
            Some(Arc::new(ShiftExec)),
        ));
        // vocab=4, hidden=4; one-hot embed, cyclic shift head (0->1->2->3->0).
        let one = half::f16::from_f32(1.0).to_bits();
        let mut embed = vec![0u16; 16];
        let mut head = vec![0u16; 16];
        for i in 0..4 {
            embed[i * 4 + i] = one;
            head[i * 4 + ((i + 1) % 4)] = one;
        }
        let mut drafter =
            ResidentInt4NpuDrafter::new(Arc::clone(&session), embed, head, 4, 4).unwrap();
        let draft = drafter.propose(&[0], 3).unwrap();
        assert_eq!(draft, vec![1, 2, 3]);
        assert!(drafter.weights_bytes() == 64);
        assert_eq!(session.lane_snapshot().draft_ops, 3);
        drafter.on_accepted(&[1, 2]);
        assert_eq!(drafter.accepted_prefix_len(), 2);
        drafter.reset();
        assert_eq!(drafter.accepted_prefix_len(), 0);
        // Caps proposal length at MAX_SPEC_VERIFY_K=16.
        assert_eq!(drafter.propose(&[0], 64).unwrap().len(), 16);
    }
}
