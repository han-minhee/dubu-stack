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
}
