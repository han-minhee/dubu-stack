# Performance, Quality & Quantization Benchmark Pipeline (`dubu-bench`)

`dubu-bench` (`dubu eval`) is `dubu-engine`'s unified 4-tier evaluation, quantization-fidelity, behavioral, and promotion-gate pipeline. It compares both **quantization recipes** (`.dubu`, `GGUF`, `q4` / `q8` / `f16` KV) and **inference engines** (`dubu-engine` native vs `dubu-server` vs `llama-server` / `dubu-llm`) under a single reproducible schema (`schema_version = 1`).

---

## Recording results

Use [Linear Benchmarks](https://linear.app/minhee-dev/document/benchmarks-c8a29325ef28) for every run and [Linear Worklogs](https://linear.app/minhee-dev/document/worklogs-b9839a54b199) for engineering decisions and verification. Follow the [shared recording rules](https://github.com/han-minhee/agent-rules/blob/main/global.md#dubu-benchmarks-and-worklogs). Include the execution scope, backend, topology, quantization, KV format, context, and prompt and generation lengths. Link the measured comparison from the worklog. Keep reusable harnesses and evaluation instructions here.

## 4-Tier Pipeline Architecture

| Tier | What It Measures | Key Metrics & Methodology |
| --- | --- | --- |
| **Tier 1: Performance & SLO Goodput** | Prefill & decode latency distributions across context lengths (`512`, `2048`, `8192`, ...) and concurrency (`HTTP`) | **TTFT** (`P50`, `P95`, `P99`), **TPOT**, per-token **ITL** (`P50`, `P95`, `P99`, `P99 - P50` jitter), **Goodput** (`req/s`, `tok/s` meeting TTFT/ITL/TPOT SLOs), effective LPDDR5x bandwidth (`GB/s`, `% peak`), kernel launches |
| **Tier 2: Quantization Fidelity** | Exact output distribution drift + autoregressive stability vs a baseline checkpoint | Strided **PPL ± SE** across 5 calibration-free domains (`prose`, `code`, `reasoning`, `chat`, `multilingual`), **Forward & Reverse KLD** (`mean`, `P50`, `P95`, `P99`, `max`), **JSD**, **TVD**, **Top-1 Flip Rate**, **Top-5/Top-10 Recall**, target mass drift, and **32-token greedy trajectory agreement** |
| **Tier 3: Behavioral & Long-Context** | Instruction adherence, structured outputs, reasoning/code, and long-context retrieval | **RULER** (`S-NIAH`, `MK-NIAH`, 4-hop `VT`, `CWE`) length × depth heatmap, 20 deterministic chat-templated canaries (`json_schema`, `tool_call`, `ifeval`, `reasoning_code`), repetition/4-gram degeneracy detector, paired **McNemar exact p-value** & flip matrix |
| **Tier 4: Pareto & Promotion Gates** | Multi-objective frontier pruning, external harness ingestion, and CI/release gating | Multi-objective Pareto frontier (`size`, `decode tok/s`, `KLD / PPL`), provenance invariant validator, paired bootstrap 95% CI on chunk NLLs, external ingestion (`lm-eval`, `EvalPlus`, `LiveCodeBench`, `dubu-llm`) |

---

## Standard Workflows

### 1. Quantization Recipe Evaluation (`F16/BF16` Baseline vs `DQ4` / `DQ3X` / `Q4_K`)

Step 1 — Capture a portable `.dubu-log` v1 (`DUBULGT1`) reference snapshot from the baseline model:

```sh
cargo run --release -p dubu-cli -- eval snapshot-logits \
  -m /models/model-bf16.gguf \
  --ctx 8192 --kv-dtype f16 \
  --mode topk --topk 64 \
  -o runs/ref-bf16.dubu-log
```

Step 2 — Run the baseline and candidate models through the full 4-tier pipeline using the same snapshot and corpora:

```sh
cargo run --release -p dubu-cli -- eval run \
  -m /models/model-bf16.gguf \
  --label bf16-baseline \
  --ctx 8192 --kv-dtype f16 \
  --ref-logits runs/ref-bf16.dubu-log \
  -o runs/bf16.json --markdown runs/bf16.md

cargo run --release -p dubu-cli -- eval run \
  -m /models/model-dq4/model.dubu \
  --label dq4-maxctx \
  --ctx 8192 --kv-dtype f16 \
  --ref-logits runs/ref-bf16.dubu-log \
  -o runs/dq4.json --markdown runs/dq4.md
```

Step 3 — Compare against a promotion gate (`strict-quant`, `sub4bit-quant`, `kv-quant`, `engine-parity`, or custom `--gate-policy policy.json`):

```sh
cargo run --release -p dubu-cli -- eval compare \
  --baseline runs/bf16.json \
  --candidate runs/dq4.json \
  --preset strict-quant \
  -o runs/compare.json --markdown runs/compare.md
```

`eval compare` exits with code `2` if provenance checks fail (e.g. mismatched corpus SHA-256, tokenizer, chat template, context length, or unflagged KV dtype change) or if any gate threshold is violated.

Step 4 — Rank multiple candidates on the 3-objective Pareto frontier:

```sh
cargo run --release -p dubu-cli -- eval frontier \
  runs/bf16.json runs/q4k.json runs/dq4.json runs/dq3x.json \
  -o runs/frontier.json --markdown runs/frontier.md
```

---

### 2. Cross-Engine Apples-to-Apples Comparison (`dubu-server` vs `llama-server` / `dubu-llm`)

Target any OpenAI-compatible or `llama.cpp` HTTP endpoint (`http://...`) with identical prompts, SLO targets, concurrency levels, and behavioral/RULER suites:

```sh
cargo run --release -p dubu-cli -- eval run \
  --endpoint http://127.0.0.1:8080 \
  --endpoint-kind llama-cpp \
  --model-id qwen4-35b \
  --label llama-cpp-rocm \
  --concurrency 1,4 \
  --tiers perf,quant,behavioral \
  -o runs/llama.json

cargo run --release -p dubu-cli -- eval run \
  --endpoint http://127.0.0.1:13828 \
  --endpoint-kind llama-cpp \
  --model-id qwen4-35b \
  --label dubu-server-hip \
  --concurrency 1,4 \
  --tiers perf,quant,behavioral \
  -o runs/uma-http.json

cargo run --release -p dubu-cli -- eval compare \
  --baseline runs/llama.json \
  --candidate runs/uma-http.json \
  --preset engine-parity
```

---

### 3. Ingesting External Benchmarks (`lm-eval`, `EvalPlus`, `LiveCodeBench`, `dubu-llm`)

Attach external harness artifacts during `eval run` (`--ingest-lm-eval`, `--ingest-evalplus`, `--ingest-livecodebench`, `--ingest-dubu-llm`) or afterwards:

```sh
cargo run --release -p dubu-cli -- eval ingest \
  --run runs/dq4.json \
  --evalplus results/humaneval_eval_results.json \
  --lm-eval results/lm_eval.json \
  --dubu-llm results/qualification_dir/
```

When per-task outcomes are available (`EvalPlus`, `LiveCodeBench`, `dubu-llm` `humaneval.json`/`canaries.json`), `eval compare` computes exact paired McNemar statistics alongside overall score deltas.

---

### 4. Development Optimization Mode (Per-Layer & Partial-Model Scope)

Use `eval layers` (or `eval run --scope layer|partial|full`) during kernel and quantization development to isolate single layers, sub-model slices (`--layers 0..4`), fast partial weight loads (`--load-layers 4`), per-operator GPU timing breakdowns (`LayerOpBreakdown`), projected full-model extrapolation, and per-layer hidden-state drift (`.dubu-act`):

```sh
# 1. Benchmark isolated layers with synced per-operator breakdown (P50/P95, eff GB/s, launches)
cargo run --release -p dubu-cli -- eval layers \
  -m model.gguf --layers 0,15,31 --kv-positions 0,512,2048 -o runs/base-layers.json

# 2. Fast partial load (only load 4 layers instead of 64!) + partial slice extrapolation
cargo run --release -p dubu-cli -- eval layers \
  -m model.gguf --scope partial --load-layers 4 --layers 0..4 -o runs/partial-4l.json

# 3. Capture reference per-layer hidden activations (.dubu-act) and compare a quantized model
cargo run --release -p dubu-cli -- eval snapshot-acts \
  -m bf16.gguf --layers 0..4 --load-layers 4 -o ref.dubu-act
cargo run --release -p dubu-cli -- eval layers \
  -m q4.gguf --scope layer --load-layers 4 --layers 0..4 --ref-acts ref.dubu-act -o runs/q4-layers.json

# 4. Compare baseline vs candidate layer & operator speedups + drift gates
cargo run --release -p dubu-cli -- eval compare \
  --baseline runs/base-layers.json --candidate runs/q4-layers.json --preset strict-quant
```

---

## Binary Snapshot Formats

### `.dubu-log` v1 (`DUBULGT1`)

- Bytes `0..8`: Magic `DUBULGT1`
- Bytes `8..16`: Little-endian `u64` `header_offset`
- Bytes `16..header_offset`: Packed step records (`TopKTail { k }` storing top-`k` log-probabilities + tail probability mass + target log-prob, or `FullF16` storing `max_logit`, `lse`, `top1_token`, and shifted IEEE `f16` logits over the full vocabulary)
- Bytes `header_offset..EOF`: JSON `LogitSnapshotHeader` containing model/tokenizer/KV/corpus provenance and exact tokenized chunk metadata.

### `.dubu-act` v1 (`DUBUACT1`)

- Bytes `0..8`: Magic `DUBUACT1`
- Bytes `8..16`: Little-endian `u64` `header_offset`
- Bytes `16..header_offset`: Raw little-endian `f32` hidden-state tensors (`n_tokens * hidden_dim` floats per captured layer)
- Bytes `header_offset..EOF`: JSON `ActSnapshotHeader` recording `model_id`, `hidden_dim`, `prompt_tokens`, `layer_indices`, and per-record metadata.
