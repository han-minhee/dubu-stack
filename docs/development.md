# Development

Build on Linux amd64 with Docker BuildKit. Allow workspace growth for the
ROCm compiler and runtime image. Keep the artifact commit and
image digest in the qualification receipt.

~~~sh
python3 -m unittest discover -s tests -p 'test_*.py' -v
shellcheck bin/*.sh appliance/*.sh
actionlint
HALO_IMAGE=halo-llm:check KFD_GID=109 RENDER_GID=109 \
  docker compose --profile head --profile worker config --quiet
docker buildx build --platform linux/amd64 --load --tag halo-llm:check .
~~~

The hosted runner uses AMD's signed ROCm 10.1.0 gfx1151 packages. The
multi-architecture full SDK image exceeded the hosted runner's disk budget.
To build against that image on a larger Linux builder, set `ROCM_BUILDER` to
`rocm/dev-ubuntu-24.04:10.1.0-full@sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe`.

The runtime uses Lemonade v2026.47.1, llama.cpp v1.1.0, and the pinned
usb4-rdma C API. Dockerfile pins the source SHA and OCI bases. The backend
uses HIP Flash Attention with the pinned upstream RDNA WMMA dispatch. It
does not use a standalone rocWMMA CMake flag. Inspect the code objects and
a native trace before attributing throughput to a kernel.

The backend build disables llama.cpp's embedded chat assets with
`LLAMA_BUILD_UI=OFF` and `LLAMA_USE_PREBUILT_UI=OFF`. The pinned asset target
generates an empty asset table without fetching a mutable UI release.

The daemon stage fetches Lemonade's dependency commits separately so BuildKit
can reuse each source layer. CMake configures against those local sources.
When updating the Lemonade pin, check the dependency commits against the
pinned upstream CMake declarations. The MbedTLS framework commit comes
from the pinned MbedTLS repository's gitlink.

The GGML socket adapter uses the pinned transactional USB4 RPC library
with bounded 1 MiB staging windows. Direct-mode TCP exchanges a version
marker and opaque endpoint handle and closes before the first GGML command.
Established workers wait for new commands while the peer remains connected.
HELLO and payload transfers retain their deadlines. Keep the RPC library
and daemon revision synchronized. Qualify Linux emulation separately from
physical cabling and native inference.

## Private releases

With GitHub Actions disabled, run the exact-image checks in the
[operator release runbook](release.md).

If enabled, the workflow tests changes on PRs and builds from main. Its explicit candidate
dispatch publishes a private OCI index with a BuildKit SBOM and provenance,
and signs it with the private release key from the protected
`private-candidate` environment. Configure `HALO_COSIGN_PRIVATE_KEY`,
`HALO_COSIGN_PASSWORD` before the dispatch. Keep the signing material in the
environment secret store. The workflow verifies the signature using the
[release verification key](../keys/cosign.pub).

Use the published OCI index digest and pinned catalog revision for physical
qualification. Save raw receipts in private task state. Keep the source
commit, even for an operator-run qualification.

When GitHub Actions is disabled, run the source, transport, and restricted
image checks on Linux under the host build reservation. Build an OCI archive
from the committed sources with the same image labels and attestations.

~~~sh
docker buildx build --platform linux/amd64 --provenance=mode=max --sbom=true \
  --label org.opencontainers.image.source=https://github.com/han-minhee/halo-llm \
  --label "org.opencontainers.image.revision=$SOURCE_COMMIT" \
  --output "type=oci,dest=$CANDIDATE_ARCHIVE" .
~~~

Verify the archive, runtime blobs, and SPDX and SLSA subjects before loading it.
When checking a retained archive, pass both recorded digests.

~~~sh
python3 bin/verify_oci_archive.py "$CANDIDATE_ARCHIVE" --source-commit "$SOURCE_COMMIT" \
  --archive-sha256 "$ARCHIVE_SHA256" --index-digest "$INDEX_DIGEST" > "$JOB/oci-verification.json"
~~~

Load the verified runtime and run `tests/image_smoke.sh` against it. Where the
private GHCR package and matching release key are available, copy the index
with all attestations and preserved digests, sign the uploaded index, and
check it with the existing promotion tool. Record operator-run, registry,
and physical qualification evidence independently.

The collection descriptor provides `image_digest`, `source_commit`, and
`catalog_revision`. Give each evidence file as a path relative to the
descriptor directory.

| Descriptor key | Inputs |
| --- | --- |
| `runs` | `single`, `tcp`, `direct_one`, and `bond` each have `c1` and `c4` benchmark JSON paths and `vmstat` before/after pairs. Single uses the `head` role. The other runs use `head` and `worker`. Each direct USB4 run also has `links` before/after pairs for both roles from the daemon's link monitor. |
| `soak` | `benchmark` points to the uninterrupted concurrency-four bonded soak JSON. `vmstat` has before/after pairs for both hosts. |
| `ethernet` | `head` and `worker` point to Linux `LC_ALL=C ping` output from each direction. |
| `sdk` | For bundles with embeddings, provide an object with `evidence` pointing to `bin/check_sdk.py` output from the single-host deployment and `embeddings` listing its exact active IDs. For generation-only catalogs, provide the SDK evidence path directly. |
| `catalog_manifest` | Optional object with `evidence` pointing to the relative tier JSON, its lowercase `sha256`, and the selected `generation_models` array. The collector checks the exact manifest and model list and retains the Completions SSE proof for every selected generation ID. |
| `catalog_matrix` | Object with `evidence` pointing to one completed standard matrix for the exact `catalog_manifest` and its selected generation IDs. Provide `vmstat` as an array of `before` and `after` path pairs in deployment order, starting with the head. For promotion, provide `placement_logs` mapping every selected generation ID to a relative loader log path. |
| `worker_interruption` | `failure` is output of `bin/check_worker_recovery.py`. `recovery` points to benchmark JSON from a separate request after restart. |

Use `bin/bench_api.py` to record elapsed time, observed concurrency, and
requests that completed a visible stream. Use at least four requests for
concurrency four. Capture `/proc/vmstat` for the whole host and use
`usb4-rdma-ctl monitor --links` before and after each direct run within
the same fabric session.
Use `--prompt-file` for matched fixtures and `--warmup 1` for warm runs.
Use `--activation-timeout` to include model switching in cold first-token
latency. Report the prompt hash, token counts, median and p95 first-token
latency, decode rate, and failed requests with each sample set.

The matrix and SDK checks allow 1,100 seconds for activation retries by
default. This covers the 120-second drain window and the 960-second
private load request. Native llama.cpp has up to 900 seconds to report
ready. The public streaming inactivity timeout stays at 120 seconds.

Use `bin/bench_matrix.py` to run the same labeled prompts across active
generation profiles. It records the initial activation request separately
from the warm cells and checkpoints the receipt after each cell. The
`quick` profile runs prose at concurrency one and four. The `standard`
profile runs three batches each at concurrency one, two, and four, across
prose, code, structured output, Korean and context retrieval. A failed
activation or warm stream sets a failing exit status.

~~~sh
python3 bin/bench_matrix.py "$BASE_URL" "$KEY_FILE" "$JOB/matrix.json" \
  --profile standard --max-tokens 384 \
  --model gemma-4-31b --model inkling-2-mini --reasoning-budget inkling-2-mini=96 \
  --manifest "$MANIFEST" --image-digest "$IMAGE_DIGEST" \
  --source-commit "$SOURCE_COMMIT" --catalog-revision "$CATALOG_REVISION"
~~~

The reasoning budget is a per-request native backend option. The receipt
records it alongside the visible first-token latency and the completion
rate, which includes reasoning tokens. Run held-out correctness checks
separately before promoting a weight.

Compare two saved matrices for quantization variants using the same runtime
image, node count, model order and serving settings. The comparator checks
for complete cells and identical request prompts. Its report includes both
receipt hashes, weight identities, and the latency and throughput observed
for each arm.

~~~sh
python3 bin/compare_matrix.py "$BASELINE/matrix.json" "$CANDIDATE/matrix.json" \
  > "$JOB/comparison.json"
~~~

Run the SDK check against the actual selection. Its default tests the
bundled `qwen3-embedding-0.6b` in addition to the generation and streaming
routes. Pass `--embedding qwen3-embedding-4b` or
`--embedding qwen3-embedding-8b` for each optional profile enabled on the
deployment. The SDK check requires native vector dimensions, finite
L2-normalized responses, matching single and batch responses in input order,
and rejection of unselected model IDs. For a generation-only manifest,
run the checker with `--generation-only`. Its evidence continues to record
the generation routes and JSON 404 for embeddings.
Repeat `--generation` to check each admitted generation ID and the switch
back to the first profile within one SDK receipt.
Use `--max-output-tokens` when a profile needs a longer budget to emit
visible content after reasoning.

The SDK checker verifies the served model IDs. Its raw `legacy_completions_sse`
entry records the finish reason, positive usage, and `[DONE]` for every tested
generation ID. Retain the raw SDK receipt with the other qualification inputs.

For a bundled default release the descriptor contains
`"sdk": {"evidence": "sdk.json", "embeddings": ["qwen3-embedding-0.6b"]}`.
Include the optional IDs only when enabled in the deployment under test.

For the interruption, pass an explicit stop command for the task-owned
worker. Restart the worker and head before recording the recovery benchmark.

~~~sh
python3 bin/check_worker_recovery.py "$BASE_URL" "$KEY_FILE" -- docker stop "$TEST_WORKER"
~~~

~~~sh
python3 bin/collect_qualification.py INPUT.json > RECEIPT.json
python3 bin/verify_release.py RECEIPT.json --image-digest "$IMAGE_DIGEST" \
  --source-commit "$SOURCE_COMMIT" --catalog-revision "$CATALOG_REVISION"
~~~

For complete catalog qualification, pass `--require-catalog-matrix` to the
verifier. The collector binds the matrix to the same image, source, and
catalog identities, verifies the exact serving profiles and weight hashes,
and checks all 105 standard streams per selected generation model.
The verifier requires zero swap and OOM deltas on every node during that
matrix.

To capture placement from the same isolated run, set `LEMONADE_CI_MODE=1`
on its head. Retain the lines from model loading through the end of weight
placement for each activation. The collector checks the catalog artifact
path, full layer offload, and a positive model buffer on each expected
device. Head-only profiles use ROCm0. Pooled profiles also use each RPC
rank in order. The receipt records the log hash and observed MiB per device.
Use `--require-native-placement` to check this promotion evidence locally.

The receipt contains the three identities, successful request counts for
each topology and concurrency, summed host swap/OOM deltas, link RTT and
packet counts, interruption and recovery results, soak results, and matched
USB4 payload counters. Verification requires zero host-wide swap and OOM
deltas, zero Ethernet loss, mean RTT below 0.6 ms in both directions, a
stream fault in less than 45 seconds followed by recovery, and at least
3,600 seconds of successful concurrency-four load. Each tested USB4 cable
must carry positive, peer-matched payload in both directions.

An operator authenticated to GitHub and GHCR can promote an eligible private
candidate with Bash, Python 3, GitHub CLI, Crane, Cosign, and jq. Serialize
operators who can write version tags across hosts.

~~~sh
bin/promote_candidate.sh v0.1.0 RECEIPT.json "$IMAGE_DIGEST" \
  "$SOURCE_COMMIT" "$CATALOG_REVISION"
~~~

The command requires a clean standard matrix and native placement for every
selected generation model. It checks package visibility, candidate tag
digest, Cosign signature, runtime source labels, and SPDX/SLSA subjects
before tagging the existing OCI index. A version tag pointing to a different
digest is refused. The command verifies the digest and private visibility
again after promotion.
