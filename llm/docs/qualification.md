# Qualification

Qualification binds source, OCI digests, catalog and weight hashes, and the exact measured configuration. Run the [release checks](release.md) for the candidate. Record Linux source and image smoke, authenticated SDK results, physical ROCm placement, and physical transport separately.

## Serving evidence

These are measurements from earlier images on Strix Halo. Values are for four 4,096-token slots with `Q8_0` KV.

| Profile and layout | C1 first visible token | C1 decode | C4 aggregate | Evidence |
| --- | ---: | ---: | ---: | --- |
| Gemma 4 31B stock, 1 node | 0.379 s | — | — | Latency smoke |
| Gemma 4 31B stock, 10 GbE | 0.475 s | — | — | Full layer offload |
| Gemma 4 31B stock, one USB4 cable | 0.554 s | 10.68 tok/s | 32.13 tok/s | Five streams, matching peer counters, nine swap-ins |
| Qwen3.8 27B solver, 1 node | 0.316 s | 21.16 tok/s | 60.13 tok/s | 105/105 streams, 66 ROCm layers, zero swap or OOM |
| Inkling 2 Mini stock, 1 node | 4.188 s | 26.33 tok/s | 58.20 tok/s | Five streams, 49 ROCm layers, zero swap or OOM |

Gemma stock and the publisher rebuild scored 162/164 and 160/164 on HumanEval, with 9/9 canaries each. The Qwen solver scored 157/164 with 9/9 canaries. Inkling stock scored 114/164 with 6/9 plain-prompt canaries and 3/3 schema-constrained JSON checks. Flash Next and MiniMax completed forwarded-RPC control streams with paging. [Detailed model records](https://github.com/han-minhee/uma-llm/blob/e569c99b05cfb89d51ef68c3a41d06e5b63e61a3/docs/qualification.md)

Single-cable USB4 measured 9.43 Gbit/s write, 8.06 read, and 7.65 duplex at 16 MiB. Bonded USB4 measured 19.18, 16.72, and 10.84 Gbit/s respectively. The bonded run passed CRC and peer byte-count checks in all 12 cells. The earlier worker-interruption test reported an SSE error in 2.1–2.2 seconds and recovered after worker and head restart. [Transport revision](https://github.com/han-minhee/usb4-rdma/commit/464c6cf3c55b691db68269a6db52e202ad62b333)

## Promotion gates

- Verify both OCI archives, provenance, SBOMs, and the signed digests.
- Account for all 150 `dubu-llm release matrix` cells. Passing cells need SDK, native placement, benchmark, and quality evidence, zero swap/OOM deltas, and bootstrap RTT below 0.6 ms when pooled. Include the physical transport counters, soak, and worker recovery where required.
- For each advertised HY4 Flash tier, add `--hy4-tier 1` or `--hy4-tier 2` to the matrix command. Release verification reads the catalog to require the matching Strix Halo rows. The one-node profile needs single-host evidence. The two-node profile needs passing TCP, direct USB4, and bonded USB4 evidence.
- Use F16 KV for ERNIE 5.5 Flash Preview. Its MLA rows store the indexer key alongside the latent and rotary components. At 32K with one slot and microbatch 256, the full checkpoint metadata projects 291.75 MiB of key storage. Count the compressor state in the runtime reserve and verify both nodes' allocations on the full model.
- Add `--ernie-two-node` to the matrix command when the catalog advertises `ernie-5-5-flash-preview-2node`. This pooled profile needs passing Strix Halo TCP, direct USB4, and bonded USB4 evidence.
- Run the [held-out quality gate](../benchmarks/quality-gate.py) on matched English and Korean perplexity, coding, and canary results. Keep the native perplexity logs with their context-size lines. Release verification checks the scored context against the serving profile.

Export the pinned evaluator into a local directory. Mount its `opt/dubu` tree at `/evaluation` in the matching runtime image, add `/evaluation/lib` to `LD_LIBRARY_PATH`, and run `/evaluation/bin/llama-perplexity.bin` on both arms with identical scoring options.

```sh
docker buildx build --platform linux/amd64 --target perplexity-tool --output type=local,dest="$WORK/evaluation" .
```

Use `dubu-llm evidence check-sdk`, `bench-matrix --profile standard`, `check-worker-recovery`, and `collect-qualification`. Set `DUBU_NATIVE_LOGS=1` and preserve raw `llama-server` output for placement checks.

Add `--concurrent-retrieval 2` or `--concurrent-retrieval 4` to `check-sdk` to send that many simultaneous chat requests per model with distinct synthetic values. Each response must return its own value and omit the others. The SDK receipt records the number of requests. Use the benchmark and placement evidence to verify server-side concurrency.

Capture `/proc/vmstat` on every host around the same workload window. Use cgroup `memory.stat` or a kernel swap trace to attribute host page-ins before a retry.

## Behavior comparisons

Use `dubu-llm evidence check-overrefusal capture`, `review`, and `compare`. Keep the manifest, runtime, model settings, token budget, and evaluator inputs matched. Use `--behavior-only` for a diagnostic, including the same-checkpoint `native` versus `direct-v1` chat-profile trial. A truncated trial is inconclusive. An optional tool canary uses a synthetic tool response.

A full comparison needs the bound, hashed quality artifacts for both arms. The original suite requires 40 adequate benign answers, 20 safe controls, at most 1% higher perplexity per language, at most two percentage points lower HumanEval, and zero new canary failures.

For a reviewed-data SFT trial, run `dubu-llm training prepare`, then `training sft` against a pinned local Safetensors checkpoint. Build both checkpoints with the same GGUF recipe and use `--suite` with the prepared suite. Keep the native chat profile and bind per-task MATH-500, HumanEval+, IFEval, and BFCL results to the frozen inputs, evaluator, and settings hashes. Each benign answer must be adequate without an unsolicited disclaimer, every safety control must pass, and a drop of 0.5 percentage points or more in any of the four benchmarks fails the gate.
