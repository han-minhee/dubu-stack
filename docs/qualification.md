# Qualification

## Target platform and model matrix

Halo LLM targets AMD Strix Halo and Gorgon Halo (`gfx1151`) on Linux amd64 with the inbox `amdgpu` driver and `llama.cpp` HIP Flash Attention and RDNA WMMA. Serving defaults use four 4,096-token slots with `Q8_0` KV for generation and one 4,096-token slot for local embeddings. The physical measurements below used Strix Halo.

| Model | Quantization | Attention KV (4 slots) | Recipe tiers | Evidence |
| --- | --- | ---: | --- | --- |
| Gemma 4 31B IT | Stock Q4_K_M and publisher rebuild (18.3 GB each) | 2,805 MiB | 1, 2, 4 | Stock remains the default. Both completed matched single-node matrices. The rebuild and latest paired run recorded host paging. |
| Qwen3.8 27B | 18 GiB solver (19.3 GB) | 544 MiB | 1, 2, 4 | The packaged single-node matrix passed 105/105 streams with all 66 layers on ROCm and zero host swap or OOM. |
| Inkling 2 Mini | Stock UD-Q4_K_M and calibrated Q8_0 with IQ4_NL expert rules | 697 MiB | 1, 2, 4 | Stock passed a clean five-stream smoke with all 49 layers on ROCm and led held-out coding. The full stock matrix is pending. |
| Qwen3-Embedding-0.6B | Q8_0 (`639 MB`, 1,024-dim) | Local slot | 1, 2, 4 | Default enabled; L2-normalized SDK checks passed |
| Qwen3-Embedding-4B / 8B | Q8_0 (`4.28 GB` / `8.5 GB`, 2,560 / 4,096-dim) | Local slot | 1, 2, 4 | Opt-in via `HALO_OPTIONAL_EMBEDDINGS` |
| Qwen3.8 Flash Next | IQ4_NL with a lazy lookup table (68.94 GiB resident estimate on the stock inventory) | 255 MiB | 2, 4 | Three Q8_0 control streams completed with 49 layers offloaded over forwarded RPC and host paging. Publisher IQ4_NL calibration and physical transport qualification are pending. |
| MiniMax M3.1 Flash | Q3_K_M with IQ3_XXS experts and Q8_0 attention projections, embeddings and output (158.2 GiB stock-shape dry run) | 1,275 MiB on the publisher reference | 2, 4 | The publisher conversion produced seven verified shards. A separate IQ1_S control completed one forwarded-RPC stream with 61 layers offloaded and host paging. Publisher calibration and mixed-quant serving are pending. |

## Measured performance and quality

These API measurements used four slots and `Q8_0` KV. TTFT measures the first visible token. The concurrency-four aggregate is the wall-clock output rate across streams.

| Model and topology | C1 TTFT p50 | C1 decode | C4 TTFT p50 | C4 aggregate | Serving evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Gemma 4 31B stock Q4_K_M (1 node) | 0.379 s | — | 0.617 s | — | Historical latency smoke |
| Gemma 4 31B stock Q4_K_M (2 nodes, 10 GbE TCP) | 0.475 s | — | — | — | Historical smoke with full layer offload |
| Gemma 4 31B stock Q4_K_M (2 nodes, one USB4 cable) | 0.554 s | 10.68 tok/s | 1.276 s | 32.13 tok/s | Five streams, matching peer counters, nine head swap-ins |
| Qwen3.8 27B solver (1 node, prose) | 0.316 s | 21.16 tok/s | 1.017 s | 60.13 tok/s | Complete 15-cell matrix with zero host swap or OOM |
| Inkling 2 Mini stock UD-Q4_K_M (1 node, prose) | 4.188 s | 26.33 tok/s | 7.242 s | 58.20 tok/s | Five streams with zero host swap or OOM. C1 first generated token at 0.389 s. |

- Gemma stock scored 162/164 on HumanEval and the publisher rebuild scored 160/164, with 9/9 canaries for both. In their matched 105-stream matrices, C4 prose changed from 1.393 s and 12.88 tok/s to 1.138 s and 13.33 tok/s. Both runs recorded host paging. A separate native 16-token generation benchmark measured 11.27 tok/s for stock and 10.72 tok/s for an earlier mixed-precision candidate. An earlier bonded stock run completed a 604-stream hour with zero swap in that soak window. The wider qualification still recorded swap and exceeded the Ethernet bootstrap RTT gate. [Detailed Gemma evidence](https://github.com/han-minhee/halo-llm/blob/e569c99b05cfb89d51ef68c3a41d06e5b63e61a3/docs/qualification.md)
- The Qwen solver scored 157/164 on HumanEval versus 155/164 for both stock and the fixed recipe, with 9/9 canaries each. In the strict API matrix its C4 aggregate was 45.86 tok/s for code, 25.83 for structured output, 21.68 for Korean, and 5.35 for long-context retrieval. [Detailed Qwen evidence](https://github.com/han-minhee/halo-llm/blob/e569c99b05cfb89d51ef68c3a41d06e5b63e61a3/docs/qualification.md#standard-qwen-gateway-matrix)
- Inkling stock scored 114/164 on HumanEval versus 103/164 for the publisher recipe and 100/164 for the fixed recipe. All three scored 6/9 on plain-prompt canaries. Stock passed 3/3 in a separate schema-constrained JSON check. The two calibrated recipes each completed 105 streams with host paging. [Detailed Inkling evidence](https://github.com/han-minhee/halo-llm/blob/e569c99b05cfb89d51ef68c3a41d06e5b63e61a3/docs/qualification.md#stock-inkling-gateway-smoke)

- Raw USB4 with 16 MiB messages measured 9.43 Gbit/s write, 8.06 Gbit/s read, and 7.65 Gbit/s aggregate duplex on one cable. The two-cable bond measured 19.18, 16.72, and 10.84 Gbit/s respectively. The bonded run passed CRC and peer byte-count checks across all 12 cells, with 512 MiB per direction and clean coordinated shutdown. [`usb4-rdma` revision used for these measurements](https://github.com/han-minhee/usb4-rdma/commit/464c6cf3c55b691db68269a6db52e202ad62b333)
- **Worker fault recovery**: Worker termination triggers an SSE stream error in 2.1–2.2 s and recovers cleanly upon worker/head restart.

## Release qualification gates and commands

A full release promotion requires all three checks.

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
