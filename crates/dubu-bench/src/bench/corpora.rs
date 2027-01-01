use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use dubu_tokenizer::tokenizer::ChatMessage;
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

/// Diverse unseen prompts used for 32-token greedy trajectory agreement.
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
        (
            "greedy-think-math",
            "reasoning",
            "Think step by step inside <think>...</think> tags, then write only the final integer after </think>: A cluster has 3 nodes, each with 4 GPUs, and each GPU holds 18 GiB of quantized weights. How many GiB of weights are held across the cluster?",
        ),
        (
            "greedy-think-logic",
            "reasoning",
            "Think step by step inside <think>...</think> tags, then write only the single final word after </think>: Three shards Alpha, Beta, and Gamma are loaded in order. Gamma loads before Alpha. Beta loads after Alpha. Which shard loads first?",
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

/// Load external `<domain>=<path>` calibration corpora, or fall back to [`calibration_corpora()`].
pub fn resolve_calibration_corpora(specs: &[(String, PathBuf)]) -> Result<Vec<EvalCorpus>> {
    if specs.is_empty() {
        return Ok(calibration_corpora());
    }
    let mut out = Vec::with_capacity(specs.len());
    for (domain, path) in specs {
        let text = std::fs::read_to_string(path).with_context(|| {
            format!(
                "failed to read calibration corpus {} ({})",
                domain,
                path.display()
            )
        })?;
        let sha256 = sha256_bytes(text.as_bytes());
        let chat_templated = domain.eq_ignore_ascii_case("chat")
            || (text.contains("USER: ") && text.contains("ASSISTANT: "));
        out.push(EvalCorpus {
            domain: domain.clone(),
            source: path.display().to_string(),
            sha256,
            text,
            chat_templated,
        });
    }
    Ok(out)
}

/// Built-in calibration corpora strictly disjoint from [`builtin_corpora()`] and
/// [`default_greedy_prompts()`].
///
/// Covers six balanced domains (three chat-templated, three raw non-chat expository) so
/// calibration reflects both assistant/tool traffic and natural prose/multilingual perplexity:
/// 1. `agentic_code` — multi-turn debugging, diff patching, and test verification traces.
/// 2. `reasoning_think` — `<think>...</think>` math/logic/systems reasoning chains.
/// 3. `json_tool_schema` — strict JSON Schema and multi-step tool-calling traces.
/// 4. `long_context_synthesis` — multi-document numeric reconciliation and citation synthesis.
/// 5. `prose_encyclopedic` — natural non-chat expository prose across science, history, and economics.
/// 6. `multilingual_10plus` — 11-language natural expository prose (EN, KO, JA, ZH, DE, FR, ES, PT, RU, AR, HI).
pub fn calibration_corpora() -> Vec<EvalCorpus> {
    let defs: &[(&str, &str, bool)] = &[
        ("agentic_code", CALIB_AGENTIC_CODE, true),
        ("reasoning_think", CALIB_REASONING_THINK, true),
        ("json_tool_schema", CALIB_JSON_TOOL_SCHEMA, true),
        (
            "long_context_synthesis",
            CALIB_LONG_CONTEXT_SYNTHESIS,
            false,
        ),
        ("prose_encyclopedic", CALIB_PROSE_ENCYCLOPEDIC, false),
        ("multilingual_10plus", CALIB_MULTILINGUAL_10PLUS, false),
    ];
    defs.iter()
        .map(|&(domain, text, chat_templated)| EvalCorpus {
            domain: domain.to_owned(),
            source: format!("builtin:calib-{domain}-v1"),
            sha256: sha256_bytes(text.as_bytes()),
            text: text.to_owned(),
            chat_templated,
        })
        .collect()
}

const CALIB_AGENTIC_CODE: &str = "\
USER: Our Rust async scheduler deadlocks when two workers call `acquire_slot` after a timeout cancels the outer future. Inspect this snippet and propose a minimal patch: `let guard = self.slots.lock().await; self.notify.notified().await; drop(guard);`\n\
ASSISTANT: Holding the `MutexGuard` across `.notified().await` prevents any producer from locking `self.slots` to push a freed slot, causing an immediate deadlock, and dropping the future mid-await leaves the waiter queue inconsistent. Register the `Notified` future before releasing the lock or use a bounded `tokio::sync::Semaphore::acquire_owned()`:\n```rust\npub async fn acquire_slot(&self) -> Result<OwnedSemaphorePermit, AcquireError> {\n    Arc::clone(&self.sem).acquire_owned().await\n}\n```\nThis is cancellation-safe: if the outer timeout drops the future before a permit is granted, Tokio cleanly removes the waiter without leaking permits.\n\
---\n\
USER: In our GPU WGSL tile loader, threadgroup memory bank conflicts spike when `stride = 32` for `f16` matrices on a 32-bank shared memory architecture. How do we diagnose and patch the indexing without exceeding 16 KiB shared memory?\n\
ASSISTANT: With `stride = 32` half-precision elements (`64` bytes), consecutive rows land on identical 4-byte bank pairs (`(row * 32) % 32 == 0`), causing 16-way conflicts during column-major fragment loads. Padding the inner stride to `LDK = 36` or `40` halfs shifts each row by 2 or 4 banks while adding only `64 * 8 * 2 = 1024` bytes per 64-row tile:\n```rust\nconst TILE_M: usize = 64;\nconst TILE_K: usize = 32;\nconst LDK: usize = TILE_K + 8;\nlet shared_bytes = TILE_M * LDK * std::mem::size_of::<u16>(); // 5120 bytes\n```\nRe-run the kernel parity test and verify bank conflict stalls drop while total shared allocation stays strictly under 16384 bytes.\n\
---\n\
USER: A Python ETL worker leaks file descriptors when `gzip.open` fails halfway through streaming JSON lines. Write a defensive helper and a pytest regression test.\n\
ASSISTANT: Use nested context managers and atomic temporary-file replacement so partial writes never leave stale handles or corrupt destinations:\n```python\nfrom pathlib import Path\nimport gzip, json\n\ndef iter_ndjson_gz(path: Path):\n    with gzip.open(path, mode='rt', encoding='utf-8') as fh:\n        for lineno, line in enumerate(fh, start=1):\n            stripped = line.strip()\n            if not stripped:\n                continue\n            try:\n                yield json.loads(stripped)\n            except json.JSONDecodeError as exc:\n                raise ValueError(f'{path}:{lineno}: malformed JSON') from exc\n```\n";

const CALIB_REASONING_THINK: &str = "\
USER: A distributed transformer splits a 12,288-column projection across 4 tensor-parallel ranks. Each block of 32 weights stores 16 bytes of 4-bit nibbles and 2 bytes of scale metadata. How many bytes does one rank store for a 4,096-row matrix?\n\
ASSISTANT: <think>\nEach rank holds 12,288 / 4 = 3,072 columns (row-parallel) or 4,096 / 4 = 1,024 rows (column-parallel); either way the local element count is 4,096 * 3,072 = 12,582,912 weights.\nEach 32-element block consumes 16 + 2 = 18 bytes.\nNumber of blocks per rank = 12,582,912 / 32 = 393,216 blocks.\nTotal bytes per rank = 393,216 * 18 = 7,077,888 bytes.\nCheck: 393,216 * 16 = 6,291,456; 393,216 * 2 = 786,432; sum = 7,077,888 bytes (6.75 MiB).\n</think>\n7,077,888 bytes (6.75 MiB).\n\
---\n\
USER: Five calibration shards S1, S2, S3, S4, and S5 have distinct latencies. S3 is faster than S1. S5 is slower than S2 but faster than S4. S1 is faster than S2. Which shard is the median (3rd fastest)?\n\
ASSISTANT: <think>\nList the strict ordering constraints from fastest to slowest:\n1. S3 < S1\n2. S1 < S2\n3. S2 < S5\n4. S5 < S4\nChaining all four inequalities yields a unique total order:\nS3 < S1 < S2 < S5 < S4.\nPositions: 1st = S3, 2nd = S1, 3rd (median) = S2, 4th = S5, 5th = S4.\n</think>\nS2\n\
---\n\
USER: Compute the exact remainder when 2^20 + 3^10 is divided by 7.\n\
ASSISTANT: <think>\nBy Fermat's Little Theorem, for base coprime to 7, a^6 == 1 (mod 7).\nFor 2^20: 20 = 6 * 3 + 2, so 2^20 == 2^2 = 4 (mod 7). Check: 2^3 = 8 == 1 (mod 7), 20 = 3*6 + 2 -> 4.\nFor 3^10: 10 = 6 * 1 + 4, so 3^10 == 3^4 = 81 (mod 7). Since 7 * 11 = 77, 81 - 77 = 4 (mod 7).\nSum: 4 + 4 = 8 == 1 (mod 7).\n</think>\n1\n\
---\n\
USER: A unified memory accelerator has 240 GB/s sustained read bandwidth. A 30-billion-parameter dense model has 60% of its weights quantized at 4.25 bits per weight, 30% at 5.25 bits per weight, and 10% at 8.50 bits per weight. Ignoring KV cache traffic, what is the theoretical ceiling in tokens per second for batch-1 autoregressive decode?\n\
ASSISTANT: <think>\nCompute the weighted average bits per weight (bpw):\n0.60 * 4.25 = 2.55 bpw\n0.30 * 5.25 = 1.575 bpw\n0.10 * 8.50 = 0.85 bpw\nTotal average bpw = 2.55 + 1.575 + 0.85 = 4.975 bits per weight.\nConvert to bytes per weight: 4.975 / 8 = 0.621875 bytes/weight.\nTotal bytes read per decoded token for 30 * 10^9 weights:\n30e9 * 0.621875 = 18.65625 GB per token.\nTheoretical decode ceiling = 240 GB/s / 18.65625 GB/tok = 12.8643 tok/s.\nCheck: 12.8643 * 18.65625 = 240.00 GB/s.\n</think>\n12.86 tok/s.\n\
---\n\
USER: A binary search tree stores distinct positive integers. Its preorder traversal is [18, 9, 4, 13, 11, 27, 22, 35]. What is its postorder traversal?\n\
ASSISTANT: <think>\nRoot is 18.\nLeft subtree elements (< 18): [9, 4, 13, 11].\n  Subroot 9 -> left [4], right [13, 11] (13 has left child 11).\n  Postorder(left): [4, 11, 13, 9].\nRight subtree elements (> 18): [27, 22, 35].\n  Subroot 27 -> left [22], right [35].\n  Postorder(right): [22, 35, 27].\nCombine left + right + root: [4, 11, 13, 9, 22, 35, 27, 18].\n</think>\n[4, 11, 13, 9, 22, 35, 27, 18]\n";

const CALIB_JSON_TOOL_SCHEMA: &str = "\
USER: You have tool `inspect_checkpoint(path: string, check_nan: boolean, sample_rows: integer)`. Validate `/data/models/qwen-32b.gguf` with NaN checking enabled and 64 sampled rows. Output ONLY valid JSON.\n\
ASSISTANT: {\"tool_calls\":[{\"id\":\"call_01\",\"type\":\"function\",\"function\":{\"name\":\"inspect_checkpoint\",\"arguments\":{\"path\":\"/data/models/qwen-32b.gguf\",\"check_nan\":true,\"sample_rows\":64}}}]}\n\
---\n\
USER: Emit a strict JSON Schema (draft 2020-12) for a calibration manifest requiring `schema_version` (integer >= 1), `domains` (non-empty array of strings), and `max_kld_budget` (number > 0). Output raw JSON only.\n\
ASSISTANT: {\"$schema\":\"https://json-schema.org/draft/2020-12/schema\",\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"schema_version\",\"domains\",\"max_kld_budget\"],\"properties\":{\"schema_version\":{\"type\":\"integer\",\"minimum\":1},\"domains\":{\"type\":\"array\",\"minItems\":1,\"items\":{\"type\":\"string\",\"minLength\":1}},\"max_kld_budget\":{\"type\":\"number\",\"exclusiveMinimum\":0}}}\n\
---\n\
USER: Tool `run_calibration` returned error `ERR_OOM_SCRATCH` on device `gpu-0` with requested 18.4 GiB and available 15.2 GiB. Call `retry_calibration` reducing `chunk_size` to 256 and setting `kv_dtype` to `q4`. Raw JSON only.\n\
ASSISTANT: {\"tool_calls\":[{\"id\":\"call_02\",\"type\":\"function\",\"function\":{\"name\":\"retry_calibration\",\"arguments\":{\"device\":\"gpu-0\",\"chunk_size\":256,\"kv_dtype\":\"q4\",\"reason\":\"ERR_OOM_SCRATCH\"}}}]}\n";

const CALIB_LONG_CONTEXT_SYNTHESIS: &str = "\
=== Document A: Cluster Telemetry Audit (2026-Q3) ===\n\
Cluster north-star operates 6 unified-memory compute blades (NS-01 through NS-06). Each blade pairs 128 GiB LPDDR5x-8533 memory with an integrated 40-CU GPU sustaining 244.0 GB/s STREAM Read bandwidth under steady 120 W thermal envelopes. During Q3 load testing, blade NS-04 recorded an anomalous 14.2 ms tail latency spike traced to unaligned 48-byte quantized row headers crossing 64-byte L2 cache line boundaries. Aligning weight blocks to 128-bit vector boundaries reduced P99 inter-token latency from 41.8 ms to 27.3 ms.\n\n\
=== Document B: Post-Training Quantization Incident Log ===\n\
Incident INC-8841 occurred when compressing a 30B dense reasoning checkpoint from BF16 to 3.75 average bits per weight. Although aggregate WikiText perplexity rose by only +0.42%, single-token Max-KLD surged to 9.84 nats on mathematical proof steps and JSON closing braces. Layer-by-layer perturbation profiling isolated the collapse to three super-weight channels in `blk.1.ffn_down.weight`, `blk.2.ffn_down.weight`, and `blk.39.attn_output.weight` whose activation-weighted kurtosis exceeded 24.7. Promoting those twelve critical projections from 3-bit to 6-bit reduced Max-KLD from 9.84 to 1.62 nats while adding only 0.08 bits per weight overall.\n\n\
=== Document C: Storage & Checkpointing Architecture ===\n\
Cold MoE expert weights reside on a dual-drive NVMe RAID-0 stripe delivering 11.4 GB/s sequential O_DIRECT reads. Shard index version 3 records per-tensor SHA-256 checksums, exact row byte strides, and optional `DUBUHES1` block-32 rotated Hessian sidecars. Cold-start load time for a 20 GiB `.dubu` archive measured 1.92 seconds after pre-allocating contiguous pinned staging arenas.\n\n\
=== Document D: Cross-Document Synthesis Summary ===\n\
Reconciling Documents A, B, and C establishes three quantitative invariants for production deployment: (1) sustained decode bandwidth ceiling is 244.0 GB/s per blade on north-star, (2) protecting super-weight projections identified in INC-8841 (`blk.1.ffn_down`, `blk.2.ffn_down`, `blk.39.attn_output`) lowers Max-KLD by 6.07x for +0.08 bpw, and (3) aligned `.dubu` v3 shards load 20 GiB in 1.92 seconds over the 11.4 GB/s NVMe stripe.\n";

const CALIB_PROSE_ENCYCLOPEDIC: &str = "\
Along the western rim of the North Atlantic, the continental shelf slopes gently for nearly a hundred kilometers before dropping abruptly into the abyssal plain. Submarine canyons carved during Pleistocene glacial lowstands funnel cold, sediment-laden turbidity currents down these escarpments, transporting terrestrial organic carbon and coarse quartz sands thousands of meters below the photic zone. Benthic communities anchored around canyon walls rely on this periodic pulse of detrital nutrients, supporting dense gardens of deep-water gorgonians, glass sponges, and slow-growing crustaceans that may live for several centuries.\n\n\
In nineteenth-century urban engineering, the transition from cast iron to rolled Bessemer steel transformed long-span bridge design. Cast iron performed reliably under steady axial compression yet fractured abruptly under tensile shocks or uneven thermal contraction. By contrast, low-carbon mild steel offered high ductility and predictable yield strength, enabling suspension cables and riveted box girders to absorb aerodynamic flutter and asymmetric locomotive loads without brittle cleavage. Early metallurgists refined these alloys largely through empirical fracture inspection until optical metallography linked pearlite grain refinement directly to controlled cooling rates.\n\n\
Botanical surveys across montane cloud forests reveal striking convergence in leaf architecture among unrelated angiosperm families. Persistent mist and low vapor pressure deficits suppress transpiration, slowing mineral transport from weathered acidic soils into the upper canopy. Many understory shrubs compensate with thickened cuticles, elongated drip tips that shed standing water films before epiphyllous lichens can shade the epidermis, and symbiotic mycorrhizal networks that trade fixed carbohydrates for scarce phosphorus ions.\n\n\
Monetary historians studying late medieval Mediterranean trade emphasize how bills of exchange lowered transaction friction across politically fragmented ports. Rather than shipping heavy silver bullion across pirate-prone sea lanes, merchant houses in Genoa, Florence, and Barcelona maintained correspondent ledgers denominated in standardized units of account. Seasonal clearing fairs reconciled bilateral imbalances through offsetting drafts, embedding implicit interest within fluctuating foreign-exchange spreads while expanding commercial credit well beyond local mint capacity.\n\n\
Modern atmospheric spectroscopy relies on high-resolution infrared absorption bands to separate overlapping radiative contributions from water vapor, carbon dioxide, methane, and nitrous oxide. Because rotational-vibrational lines broaden under tropospheric pressure through molecular collisions, satellite limb sounders scan multiple altitude strata simultaneously to reconstruct vertical temperature and humidity profiles. Calibrating these inverse retrievals against radiosonde balloons and ground-based Fourier transform spectrometers keeps multi-decadal climate records coherent across successive orbital instrument generations.\n\n\
In comparative literary criticism, nineteenth-century realist novels are frequently examined for their disciplined use of free indirect discourse. By blending a narrator's third-person syntax with the idiomatic vocabulary, hesitations, and private rationalizations of a single character, authors allow readers to inhabit a protagonist's moral blind spots while retaining ironic distance. When carefully paced across chapters, this narrative technique turns ordinary domestic negotiations, inheritance disputes, and provincial gossip into sharp portraits of social mobility and self-deception.\n\n\
Glaciologists drilling ice cores across the East Antarctic Plateau recover continuous atmospheric archives spanning more than eight hundred thousand years. As annual snowfall compacts gradually into porous firn and then impermeable glacial ice, microscopic bubbles trap ancient air samples whose isotopic ratios of deuterium and oxygen-18 track regional surface temperatures at the time of deposition. Volcanic ash horizons and spikes in beryllium-10 produced by cosmic-ray modulation provide precise stratigraphic tie points that synchronize southern hemisphere ice sheets with marine sediment cores drilled in the equatorial Pacific.\n\n\
Acoustic ecology in temperate estuaries demonstrates how biological choruses organize themselves across distinct frequency bands to avoid masking by wind-driven surf and snapping shrimp colonies. Nocturnal fishes rely on swim-bladder musculature to emit low-frequency pulsed calls near two hundred hertz, while bottlenose dolphins transmit broadband echolocation clicks spanning tens of kilohertz to resolve prey suspended in turbid tidal plumes. Long-term hydrophone arrays show that chronic shipping noise compresses the effective communication radius of both guilds, prompting behavioral shifts in vocal amplitude and calling tempo.\n\n\
Early printed cartography depended on copperplate engraving to achieve hairline coastlines and dense place-name typography that woodblock relief carving could rarely match. Publishers in Antwerp and Amsterdam updated plates repeatedly as Dutch and Portuguese voyages returned new compass bearings, burnishing obsolete shoals out of the soft metal and hammering the reverse face flat before re-etching corrected longitudes. Because a single engraved plate could survive thousands of impressions when wiped carefully with warm linseed ink, composite atlases bound maps from different decades side by side, leaving historians a layered record of geographic revision.\n";

const CALIB_MULTILINGUAL_10PLUS: &str = "\
The acoustics of historic concert halls depend on a delicate equilibrium between early lateral reflections and smooth late reverberation decay. Timber paneling, coffered ceilings, and tiered balconies scatter high-frequency transients so that orchestral strings retain warmth without sacrificing contrapuntal clarity in the rear gallery.\n\n\
한국의 전통 목조 건축은 못을 사용하지 않고 부재끼리 정교하게 맞물리는 결구 기법을 발전시켜 왔다. 지붕의 막대한 하중을 기둥과 공포가 분산하여 지반으로 전달하므로 지진이나 강풍이 발생해도 구조 전체가 유연하게 흔들리며 에너지를 흡수한다. 특히 처마의 깊이와 곡선은 여름철 강한 직사광선을 차단하고 겨울철 낮은 고도의 햇빛을 실내 깊숙이 끌어들이도록 계절별 일조 각도에 맞추어 설계되었다. 또한 온돌과 마루가 공존하는 평면 배치는 혹독한 겨울 추위와 무더운 여름 습도를 동시에 견디는 지역 기후 적응의 대표적인 사례로 평가받는다.\n\n\
日本の沿岸海域では、暖流の黒潮と寒流の親潮が三陸沖で交差することにより、世界有数の豊かな漁場が形成される。表層と深層の間で栄養塩が活発に循環するため、植物プランクトンが大量に繁殖し、それを起点とする多様な食物網が季節ごとに移動する回遊魚を支えている。近年の海洋観測網は海面水温のわずかな変動と魚群分布の相関を高精度で記録しており、持続可能な水産資源管理と気象予測の高度化に大きく貢献している。\n\n\
丝绸之路沿线的绿洲城市依托雪山融水与地下坎儿井灌溉系统，在干旱盆地边缘维系了延续千年的农业与商贸网络。商队往来不仅交换丝织品、瓷器、香料与玻璃器皿，也促使天文学历法、造纸工艺与多语种文献在欧亚大陆腹地不断融合与演变。考古发掘出土的木简、契约文书与壁画颜料进一步揭示了驿站制度如何保障长途贸易的信用与安全。\n\n\
In der mittelalterlichen Buchmalerei wurden mineralische Pigmente wie Lapislazuli, Malachit und Zinnober sorgfältig mit Eiweiß oder Gummi arabicum angerieben, um auf Pergament dauerhafte Leuchtkraft zu erzielen. Werkstätten hüteten ihre Rezepturen streng, da bereits geringe Verunreinigungen den Farbton über Jahrzehnte hinweg veränderten und Blattgold nur auf präzise geschliffenem Kreidegrund gleichmäßig haftete.\n\n\
L'horlogerie maritime du dix-huitième siècle a résolu le problème de la longitude en combinant des balanciers compensés thermiquement et des ressorts moteurs à force constante. Grâce à ces chronomètres embarqués, les navigateurs pouvaient comparer l'heure solaire locale au méridien de référence avec une précision suffisante pour cartographier les archipels lointains et réduire drastiquement les naufrages en haute mer.\n\n\
Los ecosistemas de páramo en los Andes tropicales actúan como esponjas hidrológicas que regulan el caudal de los ríos durante todo el año. Sus suelos volcánicos ricos en materia orgánica y las rosetas cubiertas de vellosidades capturan la humedad de la neblina nocturna, liberándola gradualmente hacia los valles agrícolas situados aguas abajo incluso durante las estaciones secas prolongadas.\n\n\
A cartografia hidrológica da bacia amazônica combina altimetria por radar de satélite com estações fluviométricas instaladas em tributários remotos. Durante a cheia sazonal, florestas alagadas armazenam bilhões de metros cúbicos de água doce, amortecendo o pico das inundações e sustentando a dispersão de sementes por peixes frugívoros ao longo de extensas planícies de várzea.\n\n\
Изучение вечной мерзлоты в субарктических регионах требует многолетнего мониторинга температурного профиля грунта на глубине до нескольких десятков метров. Даже незначительное повышение среднегодовой температуры воздуха изменяет сезонную глубину протаивания, что влияет на устойчивость инженерных сооружений, миграцию грунтовых вод и углеродный баланс тундры.\n\n\
اعتمدت شبكات الري التقليدية في الواحات العربية على قنوات جوفية مائلة تنقل المياه الجوفية لمسافات طويلة بالجاذبية وحدها دون الحاجة إلى مضخات ميكانيكية. وقد أتاح هذا التصميم الحد من التبخر تحت حرارة الصحراء وتوزيع الحصص المائية بعدالة بين البساتين وفق ساعات شمسية ومائية دقيقة توارثتها الأجيال.\n\n\
भारत में मानसूनी वर्षा का वितरण हिमालय की पर्वत श्रृंखला और हिंद महासागर के तापीय अंतर से गहराई से प्रभावित होता है। समय पर आने वाली वर्षा न केवल खरीफ की फसलों की उत्पादकता तय करती है, बल्कि जलाशयों और भूजल स्तर को पुनः भरकर पूरे वर्ष की पेयजल, सिंचाई और जलविद्युत ऊर्जा सुरक्षा को सुदृढ़ आधार प्रदान करती है।\n";

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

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

    #[test]
    fn calibration_corpora_are_disjoint_and_multilingual() {
        let calib = calibration_corpora();
        let eval = builtin_corpora();
        let greedy = default_greedy_prompts();

        assert_eq!(calib.len(), 6);
        let domains: Vec<&str> = calib.iter().map(|c| c.domain.as_str()).collect();
        assert_eq!(
            domains,
            vec![
                "agentic_code",
                "reasoning_think",
                "json_tool_schema",
                "long_context_synthesis",
                "prose_encyclopedic",
                "multilingual_10plus",
            ]
        );
        // Balanced 50/50 split: 3 chat-templated domains, 3 raw non-chat expository domains.
        assert!(calib[0].chat_templated);
        assert!(calib[1].chat_templated);
        assert!(calib[2].chat_templated);
        assert!(!calib[3].chat_templated);
        assert!(!calib[4].chat_templated);
        assert!(!calib[5].chat_templated);

        // Strictly disjoint hashes and text from builtin_corpora() and default_greedy_prompts().
        let eval_hashes: HashSet<&str> = eval.iter().map(|c| c.sha256.as_str()).collect();
        for c in &calib {
            assert!(!c.text.is_empty());
            assert!(
                !eval_hashes.contains(c.sha256.as_str()),
                "calibration corpus {} shares hash with eval corpus",
                c.domain
            );
            for e in &eval {
                assert_ne!(c.text, e.text);
            }
            for g in &greedy {
                assert!(
                    !c.text.contains(&g.prompt),
                    "calibration corpus {} leaks greedy prompt {}",
                    c.domain,
                    g.id
                );
            }
        }

        // Verify <think>...</think> reasoning traces exist in reasoning_think.
        assert!(calib[1].text.contains("<think>"));
        assert!(calib[1].text.contains("</think>"));

        // Verify substantial non-chat encyclopedic prose coverage.
        assert!(calib[4].text.split_whitespace().count() >= 450);

        // Verify 10+ languages present in multilingual_10plus (EN, KO, JA, ZH, DE, FR, ES, PT, RU, AR, HI).
        let multi = &calib[5].text;
        for marker in [
            "concert halls", // EN
            "전통 목조",     // KO
            "黒潮",          // JA
            "丝绸之路",      // ZH
            "Buchmalerei",   // DE
            "horlogerie",    // FR
            "páramo",        // ES
            "amazônica",     // PT
            "мерзлоты",      // RU
            "الواحات",       // AR
            "मानसूनी",        // HI
        ] {
            assert!(
                multi.contains(marker),
                "multilingual calibration corpus missing language marker {marker}"
            );
        }

        // Verify dedicated <think> greedy prompts were added.
        assert!(greedy.iter().any(|p| p.id == "greedy-think-math"));
        assert!(greedy.iter().any(|p| p.id == "greedy-think-logic"));
    }
}
