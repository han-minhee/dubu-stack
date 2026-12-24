use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::tokenizer::ChatMessage;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::bench::stats::sha256_bytes;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCorpus {
    pub domain: String,
    pub source: String,
    pub sha256: String,
    pub text: String,
    pub chat_templated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GreedyPromptSpec {
    pub id: String,
    pub domain: String,
    pub prompt: String,
    pub messages: Vec<ChatMessage>,
}

/// Load external `<domain>=<path>` corpus files, or fall back to built-in calibration-free multi-domain corpora.
pub fn resolve_corpora(specs: &[(String, PathBuf)]) -> Result<Vec<EvalCorpus>> {
    if specs.is_empty() {
        return Ok(builtin_corpora());
    }
    let mut out = Vec::with_capacity(specs.len());
    for (domain, path) in specs {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read corpus {} ({})", domain, path.display()))?;
        let sha256 = sha256_bytes(text.as_bytes());
        out.push(EvalCorpus {
            domain: domain.clone(),
            source: path.display().to_string(),
            sha256,
            chat_templated: domain.eq_ignore_ascii_case("chat"),
            text,
        });
    }
    Ok(out)
}

pub fn corpus_hash_map(corpora: &[EvalCorpus]) -> BTreeMap<String, String> {
    corpora
        .iter()
        .map(|c| (c.domain.clone(), c.sha256.clone()))
        .collect()
}

pub fn builtin_corpora() -> Vec<EvalCorpus> {
    let defs: &[(&str, &str, bool)] = &[
        ("prose", BUILTIN_PROSE, false),
        ("code", BUILTIN_CODE, false),
        ("reasoning", BUILTIN_REASONING, false),
        ("chat", BUILTIN_CHAT, true),
        ("multilingual", BUILTIN_MULTILINGUAL, false),
    ];
    defs.iter()
        .map(|&(domain, text, chat_templated)| EvalCorpus {
            domain: domain.to_owned(),
            source: format!("builtin:{domain}-v1"),
            sha256: sha256_bytes(text.as_bytes()),
            text: text.to_owned(),
            chat_templated,
        })
        .collect()
}

/// Diverse unseen prompts used for Unsloth-style 32-token greedy trajectory agreement.
pub fn default_greedy_prompts() -> Vec<GreedyPromptSpec> {
    let raw: &[(&str, &str, &str)] = &[
        (
            "greedy-prose-uma",
            "prose",
            "Explain in two concise sentences why memory bandwidth limits autoregressive token decoding on unified memory processors.",
        ),
        (
            "greedy-rust-ring",
            "code",
            "Write a short Rust function `fn moving_average(xs: &[f64], window: usize) -> Vec<f64>` without external crates.",
        ),
        (
            "greedy-python-parse",
            "code",
            "Write a Python helper `parse_kv(line: str) -> dict[str, int]` that parses comma-separated key=value pairs.",
        ),
        (
            "greedy-json-strict",
            "chat",
            "Return only a valid JSON object with keys `service` (string), `port` (integer 8080), and `tls` (boolean false).",
        ),
        (
            "greedy-math-rate",
            "reasoning",
            "A memory bus transfers 256 GB/s at 50% efficiency. If each decoded token reads 8 GB, how many tokens per second is that? Show the steps briefly.",
        ),
        (
            "greedy-ko-summary",
            "multilingual",
            "통합 메모리(UMA) 환경에서 양자화된 가중치의 캐시 라인 정렬이 왜 중요한지 한국어로 한 문장으로 설명하세요.",
        ),
        (
            "greedy-logic-order",
            "reasoning",
            "Four jobs A, B, C, and D run sequentially. B runs immediately after D, C runs before A, and D runs after A. What is the exact order from first to last?",
        ),
        (
            "greedy-sql-query",
            "code",
            "Write a single SQL query selecting `model_id` and `AVG(ttft_ms)` from table `bench_runs` grouped by `model_id` where `passed = 1`.",
        ),
    ];
    raw.iter()
        .map(|&(id, domain, prompt)| GreedyPromptSpec {
            id: id.to_owned(),
            domain: domain.to_owned(),
            prompt: prompt.to_owned(),
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: prompt.to_owned(),
            }],
        })
        .collect()
}

/// Build chat-formatted evaluation text when `corpus.chat_templated` is true, or return raw text.
pub fn prepare_corpus_text<F>(corpus: &EvalCorpus, mut format_chat: F) -> String
where
    F: FnMut(&[ChatMessage]) -> String,
{
    if !corpus.chat_templated {
        return corpus.text.clone();
    }
    let mut rendered = String::new();
    for block in corpus.text.split("\n---\n") {
        let mut msgs = Vec::new();
        for line in block.lines() {
            if let Some(content) = line.strip_prefix("USER: ") {
                msgs.push(ChatMessage {
                    role: "user".to_owned(),
                    content: content.trim().to_owned(),
                });
            } else if let Some(content) = line.strip_prefix("ASSISTANT: ") {
                msgs.push(ChatMessage {
                    role: "assistant".to_owned(),
                    content: content.trim().to_owned(),
                });
            }
        }
        if !msgs.is_empty() {
            rendered.push_str(&format_chat(&msgs));
            rendered.push('\n');
        }
    }
    if rendered.is_empty() {
        corpus.text.clone()
    } else {
        rendered
    }
}

const BUILTIN_PROSE: &str = "\
Unified memory architectures combine CPU and GPU compute units over a single physical pool of high-speed LPDDR5x or HBM-adjacent memory. Unlike discrete accelerators connected across PCI Express, a unified memory processor avoids redundant host-to-device staging copies, provided that compute kernels respect cache-line alignment, subgroup uniformity, and bank conflict avoidance.\n\n\
During large language model inference, the computational profile shifts dramatically between prefill and decode. Prompt ingestion processes dozens or thousands of tokens concurrently, allowing tiled matrix multiplication kernels to amortize weight reads across shared memory tiles and achieve high arithmetic intensity. By contrast, single-stream autoregressive generation evaluates one token at a time, turning matrix-vector multiplication into a pure memory-bandwidth bound operation.\n\n\
Quantization directly expands the effective bandwidth ceiling of unified memory decoding by reducing the byte footprint of each weight block. However, naive block layouts designed for scalar CPU SIMD instructions often force unaligned memory fetches and multi-cycle bit extraction inside GPU shader lanes. Structure-of-arrays repacking separates quantized nibbles from precomputed scales so every 64-wide wavefront executes coalesced 128-bit loads.\n\n\
Evaluating a quantized model requires more than a single perplexity scalar on encyclopedic text. Distribution-level metrics such as forward Kullback-Leibler divergence, tail percentiles across rare tokens, top-one decision flip rates, and multi-turn instruction adherence reveal failure modes—including repetition loops, schema drift, and long-context needle misses—long before aggregate token cross-entropy moves noticeably.\n\n\
Reproducible systems benchmarking treats hardware telemetry and model quality as coupled invariants. Recording exact input SHA-256 digests, tokenizer snapshots, KV cache precision, and per-token inter-token latency distributions ensures that every throughput speedup is anchored against verified output fidelity.\n";

const BUILTIN_CODE: &str = "\
```rust
pub struct RingBuffer<T> {
    data: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T> RingBuffer<T> {
    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(1);
        let mut data = Vec::with_capacity(cap);
        data.resize_with(cap, || None);
        Self { data, head: 0, len: 0 }
    }

    pub fn push(&mut self, value: T) -> Option<T> {
        let cap = self.data.len();
        let tail = (self.head + self.len) % cap;
        if self.len == cap {
            let evicted = self.data[self.head].replace(value);
            self.head = (self.head + 1) % cap;
            evicted
        } else {
            self.data[tail] = Some(value);
            self.len += 1;
            None
        }
    }
}
```

```python
def reservoir_percentile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    pos = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac
```

```sql
SELECT
    recipe,
    COUNT(*) AS runs,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY itl_ms) AS itl_p95
FROM inference_telemetry
WHERE slo_met = TRUE
GROUP BY recipe
ORDER BY itl_p95 ASC;
```
";

const BUILTIN_REASONING: &str = "\
Problem 1: A mixture-of-experts transformer has 32 layers. Each layer activates 2 experts out of 64, where each expert contains three projections of shape 4096 by 1536 quantized at 4.25 bits per weight. Compute the weight bytes streamed per decoded token for the active experts alone.\n\
Step 1: One expert projection has 4096 * 1536 = 6,291,456 weights. Three projections equal 18,874,368 weights per expert.\n\
Step 2: Two active experts per layer across 32 layers total 64 active expert evaluations, or 64 * 18,874,368 = 1,207,959,552 weights.\n\
Step 3: At 4.25 bits per weight (0.53125 bytes per weight), the streamed data volume is 641,728,512 bytes, or roughly 612.0 MiB per token.\n\
Answer: 612.0 MiB.\n\n\
Problem 2: If a serving endpoint handles 4 concurrent streams with a 500 ms TTFT budget and a 50 ms P95 ITL budget, explain why batching 32 prefill prompts onto a single monolithic queue violates goodput even when raw tokens per second rises.\n\
Step 1: Queuing 32 prompts behind long prefills increases queue wait time before the first token emits, pushing TTFT above 500 ms.\n\
Step 2: Interleaving unchunked prefills stalls active decode batches, creating multi-hundred-millisecond gaps in ITL and collapsing P95 ITL compliance.\n\
Step 3: Therefore, chunked prefill and admission control maximize SLO-compliant goodput rather than raw batch throughput.\n";

const BUILTIN_CHAT: &str = "\
USER: Summarize the difference between TTFT and ITL in one clear paragraph.\n\
ASSISTANT: Time to First Token (TTFT) measures the delay from sending a request until the first generated token arrives, capturing queue wait and prompt prefill work. Inter-Token Latency (ITL) measures the elapsed time between each consecutive output token during streaming decode; tracking P95 and P99 ITL exposes jitter and scheduling stalls that average TPOT hides.\n\
---\n\
USER: Convert this configuration into strict JSON: host localhost, port 8080, kv_dtype q8_0, repack true.\n\
ASSISTANT: {\"host\":\"localhost\",\"port\":8080,\"kv_dtype\":\"q8_0\",\"repack\":true}\n\
---\n\
USER: Why does Hadamard rotation improve 4-bit weight quantization?\n\
ASSISTANT: An orthogonal Walsh-Hadamard transform distributes rare large outlier coordinates evenly across each 32-element block before quantization, compressing the block dynamic range without changing matrix-vector dot products.\n";

const BUILTIN_MULTILINGUAL: &str = "\
통합 메모리 아키텍처(UMA)에서 추론 성능을 극대화하려면 대역폭 효율성과 출력 품질을 동시에 검증해야 합니다. 단순히 짧은 영어 문장의 퍼플렉서티(Perplexity)만 측정하면 한국어 토크나이저 분절이나 장문 문맥 검색에서 발생하는 양자화 손실을 놓치기 쉽습니다.\n\n\
したがって、多言語コーパス、構造化JSON出力、および長文コンテキストの検索精度を同一のプロトコルで継続的に測定することが不可欠です。基準モデルと量子化モデルの確率分布をKLダイバージェンスで比較し、Top-1トークンの反転率を追跡することで、モデルの劣化を早期に検出できます。\n\n\
Cross-lingual evaluation verifies that sub-byte quantization recipes preserve rare non-ASCII subword probabilities alongside English code and reasoning tokens. When multi-byte UTF-8 sequences experience higher bit-packing error, Korean and Japanese particles frequently suffer disproportionate probability mass drift.\n";

/// One slice of the stratified calibration corpus for second-order BlockLDLQ / E2E-QP.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedCorpusSlice {
    pub bucket: String,
    pub target_fraction: f64,
    pub corpus: EvalCorpus,
}

/// Build the production 5-bucket stratified calibration corpus mix:
/// - 25% executable code & JSON schemas (`code_json`)
/// - 25% instruction-following & multi-turn tool calls (`tools_ifeval`)
/// - 25% step-by-step math/coding reasoning (`reasoning`)
/// - 15% general multilingual prose (`multilingual_prose`)
/// - 10% long-context needle retrieval (`long_needle`)
pub fn stratified_calibration_corpus() -> Vec<StratifiedCorpusSlice> {
    let defs: &[(&str, f64, &str, &str, bool)] = &[
        ("code_json", 0.25, "code", BUILTIN_CODE_JSON_CALIB, false),
        (
            "tools_ifeval",
            0.25,
            "chat",
            BUILTIN_TOOLS_IFEVAL_CALIB,
            true,
        ),
        ("reasoning", 0.25, "reasoning", BUILTIN_REASONING, false),
        (
            "multilingual_prose",
            0.15,
            "multilingual",
            BUILTIN_MULTILINGUAL,
            false,
        ),
        (
            "long_needle",
            0.10,
            "long_context",
            BUILTIN_LONG_NEEDLE_CALIB,
            false,
        ),
    ];
    defs.iter()
        .map(
            |&(bucket, target_fraction, domain, text, chat_templated)| StratifiedCorpusSlice {
                bucket: bucket.to_owned(),
                target_fraction,
                corpus: EvalCorpus {
                    domain: domain.to_owned(),
                    source: format!("builtin:calib-{bucket}-v1"),
                    sha256: sha256_bytes(text.as_bytes()),
                    text: text.to_owned(),
                    chat_templated,
                },
            },
        )
        .collect()
}

const BUILTIN_CODE_JSON_CALIB: &str = "\
```json
{\"$schema\":\"https://json-schema.org/draft/2020-12/schema\",\"type\":\"object\",\"required\":[\"model\",\"dtype\",\"budget_gib\"],\"properties\":{\"model\":{\"type\":\"string\"},\"dtype\":{\"enum\":[\"u_prog24\",\"u3_sliced\",\"u_prog45\",\"u8_h\"]},\"budget_gib\":{\"type\":\"number\",\"minimum\":16}}}
```\n\n\
```rust
pub fn dot_offset_binary(u: &[u8], qx: &[i8], half_offset: f32, sum_qx: i32) -> f32 {
    let acc: i32 = u.iter().zip(qx).map(|(&a, &b)| (a as i32) * (b as i32)).sum();
    (acc as f32) - half_offset * (sum_qx as f32)
}
```\n";

const BUILTIN_TOOLS_IFEVAL_CALIB: &str = "\
USER: Call `deploy_shard` with host `node-1`, profile `100gb`, and return strict JSON only.\n\
ASSISTANT: {\"tool_call\":{\"name\":\"deploy_shard\",\"arguments\":{\"host\":\"node-1\",\"profile\":\"100gb\"}}}\n\
---\n\
USER: List exactly three bullet points explaining why 4 KiB alignment matters for NVMe O_DIRECT. Do not include an intro.\n\
ASSISTANT: - Matches physical NVMe logical block boundaries to prevent read-modify-write amplification.\n- Satisfies Linux STATX_DIOALIGN offset and length requirements for zero-copy io_uring DMA.\n- Keeps cold MoE expert clusters self-contained within a single coalesced I/O request.\n";

const BUILTIN_LONG_NEEDLE_CALIB: &str = "\
System telemetry log segment 001: baseline UMA STREAM Read bandwidth measured at 238.1 GB/s on Strix Halo.\n\
System telemetry log segment 002: KV_Q4_H 16-split Flash-Decoding achieved 1.648 ms at ctx=8192.\n\
System telemetry log segment 003: NEEDLE-KEY-7429 = \"use BlockLDLQ with token-damped MoE Hessians and UE5M3 per-32\".\n\
System telemetry log segment 004: MoE-Spec caps unique active experts per layer at B_exp=4 for K=2 routing.\n";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stratified_calibration_corpus_mix_sums_to_one() {
        let slices = stratified_calibration_corpus();
        assert_eq!(slices.len(), 5);
        let sum: f64 = slices.iter().map(|s| s.target_fraction).sum();
        assert!((sum - 1.0).abs() < 1e-9, "mix sum={sum}");
        assert!(slices.iter().all(|s| !s.corpus.text.is_empty()));
        assert_eq!(slices[0].bucket, "code_json");
        assert!((slices[0].target_fraction - 0.25).abs() < 1e-9);
        assert_eq!(slices[4].bucket, "long_needle");
        assert!((slices[4].target_fraction - 0.10).abs() < 1e-9);
    }
}
