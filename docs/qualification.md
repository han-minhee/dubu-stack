# Qualification

## Target platform and model matrix

Halo LLM targets AMD Strix Halo and Gorgon Halo (`gfx1151`, 128 GiB unified RAM / ~110 GiB GTT) on Linux amd64 with the inbox `amdgpu` driver and ROCm (`llama.cpp` HIP Flash Attention + RDNA WMMA). Serving defaults use four 4,096-token slots with `Q8_0` KV cache for generation and one 4,096-token slot for local embeddings.

| Model | Profile / Quantization | Attention KV (4 slots) | Tiers planned | Status |
| --- | --- | ---: | --- | --- |
| Gemma 4 31B IT | Q4_K_M / publisher rebuild (`18.3 GB`) | 2,805 MiB | 1, 2, 4 | 1- & 2-node serving qualified; clean zero-swap gate open for rebuild |
| Qwen3.8 27B | 18 GiB solver (`19.3 GB`) | 544 MiB | 1, 2, 4 | 105-stream matrix & 157/164 HumanEval passed; NF4 backend integration pending |
| Inkling 2 Mini | UD-Q4_K_M / Q8_0 + IQ4_NL experts (`17.6 GB`) | 697 MiB | 1, 2, 4 | Control & calibrated variants offloaded (49/49 layers); stock matrix open |
| Qwen3-Embedding-0.6B | Q8_0 (`639 MB`, 1,024-dim) | Local slot | 1, 2, 4 | Default enabled; L2-normalized SDK checks passed |
| Qwen3-Embedding-4B / 8B | Q8_0 (`4.28 GB` / `8.5 GB`, 2,560 / 4,096-dim) | Local slot | 1, 2, 4 | Opt-in via `HALO_OPTIONAL_EMBEDDINGS` |
| Qwen3.8 Flash Next | IQ4_NL + lazy table (`70.6 GiB` resident estimate) | 255 MiB | 2, 4 | Stock 2-node 49-layer smoke passed. Single-node placement remains unverified. |
| MiniMax M3.1 Flash | Q3_K_M with IQ3_XXS experts and Q8_0 attention projections, embeddings and output (`158.2 GiB` stock-shape dry run) | 1,262 MiB | 2, 4 | Full publisher calibration and mixed-quant serving measurement are pending. |

## Measured performance and quality

Single-node and two-node Strix Halo (`gfx1151`) measurements across API routes (4-slot `Q8_0` KV):

| Model & Topology | C1 TTFT p50 | C1 Decode | C4 TTFT p50 | C4 Aggregate | Quality / Verification |
| --- | ---: | ---: | ---: | ---: | --- |
| Gemma 4 31B Q4_K_M (1-node) | 0.38 s | 11.27 tok/s | 0.62 s | — | 162/164 HumanEval, 9/9 checks |
| Gemma 4 31B rebuild (1-node) | — | 10.72 tok/s | — | — | 160–161/164 HumanEval, 9/9 checks |
| Gemma 4 31B Q4_K_M (2-node 10 GbE TCP) | 0.48 s | — | — | — | Full layer offload across ROCm0 + RPC0 |
| Gemma 4 31B Q4_K_M (2-node 1× / 2× USB4) | 0.54–0.57 s | 10.71–10.74 tok/s | 1.22–1.25 s | 32.35–32.54 tok/s | 60-min C4 bonded soak completed |
| Qwen3.8 27B solver (1-node, prose) | 0.32 s | 21.16 tok/s | 1.02 s | 60.13 tok/s | 157/164 HumanEval, 9/9 canaries, 105/105 streams |
| Inkling 2 Mini UD-Q4_K_M (1-node) | 4.19 s | 25.12 tok/s | 7.24 s | 58.20 tok/s | 114/164 HumanEval, 6/9 canaries |
| Inkling 2 Mini IQ4_NL experts (1-node) | — | — | 5.97 s | 65.42 tok/s | 103/164 HumanEval, 105/105 streams |

- Raw USB4 with 16 MiB messages measured 9.43 Gbit/s write, 8.06 Gbit/s read, and 7.65 Gbit/s aggregate duplex on one cable. The two-cable bond measured 19.18, 16.72, and 10.84 Gbit/s respectively. The bonded run passed CRC and peer byte-count checks across all 12 cells, with 512 MiB per direction and clean coordinated shutdown. [`usb4-rdma` revision used for these measurements](https://github.com/han-minhee/usb4-rdma/commit/464c6cf3c55b691db68269a6db52e202ad62b333)
- **Worker fault recovery**: Worker termination triggers an SSE stream error in 2.1–2.2 s and recovers cleanly upon worker/head restart.

## Release qualification gates and commands

A full release promotion requires:
- Verified Linux OCI archive with matching SPDX SBOM and SLSA provenance (`bin/verify_oci_archive.py`).
- All 150 `halo-llm release matrix` cells accounted for, with zero host swap/OOM deltas during timed windows and < 0.6 ms Ethernet bootstrap RTT where pooled.
- Held-out coding/perplexity/canary quality parity via `benchmarks/strix-history/scripts/quality-gate.py`.

Run qualification checks against a live deployment:

```sh
python3 bin/check_sdk.py "$BASE_URL" "$KEY_FILE" --embedding qwen3-embedding-0.6b
python3 bin/bench_matrix.py "$BASE_URL" "$KEY_FILE" "$JOB/matrix.json" \
  --profile standard --model gemma-4-31b --manifest "$MANIFEST" \
  --image-digest "$IMAGE_DIGEST" --source-commit "$SOURCE_COMMIT" --catalog-revision "$CATALOG_REVISION"
python3 bin/collect_qualification.py INPUT.json > RECEIPT.json
python3 bin/verify_release.py RECEIPT.json --image-digest "$IMAGE_DIGEST" \
  --source-commit "$SOURCE_COMMIT" --catalog-revision "$CATALOG_REVISION"
```

See [benchmarks/README.md](../benchmarks/README.md) for historical Vulkan/ROCm comparison datasets.
