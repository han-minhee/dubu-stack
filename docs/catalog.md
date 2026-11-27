# Model catalog and calibration

The head selects `configs/<N>-node.json` by peer count plus one. `HF_REVISION`
pins the catalog commit. Each file entry pins a byte count and SHA-256, plus
a repo and commit for upstream weights. When the upstream filename differs
from the local GGUF name, set `source_path` alongside the immutable repo
and revision. The head fetches that path and stages the locked bytes using
the `.gguf` name from `path`. A catalog-owned file starts with
`weights/`. A schema 1 tier with multiple generation profiles supplies
`default_generation`. The head checks each alternative against the tier's
budget after reserving memory for active embeddings. Set `placement` to
`head` for a generation profile that runs locally on a tier with workers.
Set `reasoning` to `on`, `off`, or `auto` to qualify the profile's token
budget and output mode explicitly.
Use `lazy_table` and an exact `lazy_table_bytes` lock only with a backend
trace that verifies lazy placement of the supported lookup tensor.

The current [private candidate catalog](https://huggingface.co/han-minhee/halo-catalog/tree/69170ea9c8abb0f5f08019c83f240b67cadf7102/configs)
uses Gemma 4 31B Q4_K_M as the default. Its one-node manifest also pins the
publisher control and Qwen3.8 27B solver in their dedicated model repositories.
Candidate entries need explicit activation. Promotion requires matching
runtime and benchmark receipts. See the [qualification record](qualification.md)
for historical catalog revisions.
The [publisher checkpoint locks and quantization recipes](../catalog/README.md)
cover Inkling 2 Mini, Qwen3.8 27B, Gemma 4 31B, Qwen3.8 Flash Next, and MiniMax
M3.1 Flash. Source acquisition and recipe availability are tracked
independently from serving qualification.

Catalog revision `69170ea9c8abb0f5f08019c83f240b67cadf7102` includes the
[Inkling 2 Mini control profile](../configs/profiles/inkling-2-mini-control.json)
on all three tiers. It runs head-local and reserves 697 MiB for Q8_0
attention KV across four slots. On a separate test head, set that
revision as `HF_REVISION`, enable `HALO_ALLOW_CANDIDATE=1`, and select
`HALO_GENERATION_MODEL=inkling-2-mini`. Use a runtime built from
`ff58739` or later for the upstream filename alias. For offline staging,
put the verified artifact under its SHA-256 in the model cache.
[Upstream control files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support)

## Qwen3 embeddings

| API model ID | Output dimensions | Activation |
| --- | ---: | --- |
| `qwen3-embedding-0.6b` | 1,024 | Default |
| `qwen3-embedding-4b` | 2,560 | Opt in |
| `qwen3-embedding-8b` | 4,096 | Opt in |

The head serves embeddings locally with a 4,096-token context per profile.
To enable the larger variants, set
`HALO_OPTIONAL_EMBEDDINGS` to a comma-separated list of their IDs, then
restart the head. The list can contain either or both. The configured
variants appear in `GET /v1/models` and can be selected with the
`model` field of `POST /v1/embeddings`. Requests accept a string or an
array of strings.

~~~sh
export HALO_OPTIONAL_EMBEDDINGS=qwen3-embedding-4b,qwen3-embedding-8b
~~~

The head verifies the enabled model files before loading them. It reserves
head GTT for their weights and KV allocation before distributing generation
layers. An offline cache needs the SHA-256-named blobs for every enabled
profile.

## Calibrate and compare

1. Convert the license-appropriate BF16 or F16 source with the pinned
   llama.cpp converter. Checksum all input shards. Stage them on the verified
   model volume with enough room for conversion, calibration and quantization.
2. Prepare a reproducible calibration corpus with equal coverage of code,
   math, JSON tool calls, prose, and multilingual text. Keep a held-out
   evaluation set disjoint from it. Record source revisions, usage terms,
   sample selection, and corpus SHA-256. The starter corpus generator is
   `python3 catalog/generate_calibration.py CORPUS.txt`. The generation
   weights and converter pins are in `catalog/calibration-lock.json`.
3. Run `bin/calibrate.sh INPUT.gguf CORPUS.txt TARGET_GIB WORK_DIR` with the
   tools image's binaries on PATH in a task-owned job. Use
   `HALO_CALIBRATION_MODE=usb4` and the verified RPC endpoints and split for
   pooled calibration. The default uses 25 GPU layers and NVMe mmap. The
   script preserves the imatrix, solver state, and checksums.
4. Compare the candidate and locked reference on the same host, context,
   concurrency, and prompts. Reuse the [held-out evaluator](../benchmarks/strix-history/scripts/quality-gate.py)
   and the [methodology](../benchmarks/strix-history/docs/methodology.md).
   Record task pass counts, perplexity if available, TTFT, decode throughput,
   peak memory, and observed KV allocations. Promote only after the
   intended memory or performance improvement and a passing quality gate.
5. Use `bash bin/optimize_model.sh REFERENCE.gguf WORK_DIR MODEL_ID` to plan
   or run the native quantizer. Pass `--nodes 1,2,4` to cover all tiers. See the
   [automated tier recipe](../catalog/README.md#automated-tier-quantization)
   for required KV receipts, candidate manifests and execution flags.

## Validate and publish

Run a local validation before the Hub write. Place each model's locked GGUF
basenames under `<model-root>/<model-id>/`. For optimizer runs, pass
`--variant MODEL=MANIFEST` for each tier you want to include. The publisher
uses the files beside the manifest and keeps the stable API model ID.

~~~sh
bin/halo_publish.py --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
  --variant "inkling-2-mini=$INKLING_1NODE_MANIFEST" \
  --variant "inkling-2-mini=$INKLING_2NODE_MANIFEST"
~~~

Use one Hugging Face repository per model, with all its variants together.
For example, `han-minhee/Inkling-2-Mini-halo` contains the model card,
license, checksums, and root-level GGUFs such as
`Inkling-2-Mini-halo-2node-Q4_K_M.gguf`. Split GGUFs keep their
`-00001-of-00002` suffixes. The optimizer records the quantizer in new
filenames. For older artifacts, the publisher keeps the details present
in the source filename.
Existing optimizer jobs keep the basename recorded in their calibration
options lock. Use the same recipe and work directory to resume those jobs.

For files approved for redistribution, prepare a model card in `README.md`
with the pinned upstream checkpoint, changes, and tested settings. Include
the publisher's `LICENSE` and any required `NOTICE`. Pass one
`--model-repo` and one `--model-docs` for every model with local weights in
the selected manifests. A published catalog accepts pinned weight repositories
and upload destinations under the catalog owner's account. Record third-party
checkpoints and licenses in the model cards for provenance. Local validation
can still use upstream weights for comparisons.

~~~sh
CATALOG_COMMIT=$(
  bin/halo_publish.py --configs "$PINNED_CONFIG_DIR" \
    --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
    --variant "inkling-2-mini=$INKLING_1NODE_MANIFEST" \
    --variant "inkling-2-mini=$INKLING_2NODE_MANIFEST" \
    --model-repo "inkling-2-mini=han-minhee/Inkling-2-Mini-halo" \
    --model-docs "inkling-2-mini=$INKLING_DOCS" \
    --repo han-minhee/halo-catalog --expected-parent "$CATALOG_PARENT" \
    --token-file "$HF_WRITE_TOKEN_FILE" \
    --redistribution-approved
)
~~~

When extending a published catalog, set `CATALOG_PARENT` to its exact
commit and put its three tier manifests in `PINNED_CONFIG_DIR`. Keep the
published IDs in each tier and pass the variants you want to add or
replace. Use the checkout's `configs` as starting templates and replace any
third-party weight locks before publishing.

The publisher verifies size, SHA-256, GGUF structure and shard order, KV
geometry, and tier memory budgets. It stages the model repositories
privately and verifies each commit before uploading the tier manifests to
`halo-catalog`. Existing root-level GGUFs remain covered by `SHA256SUMS`
when publishing another tier. Use `HF_REPO=han-minhee/halo-catalog` and
`HF_REVISION="$CATALOG_COMMIT"` to deploy the result. Keep the read
token scoped to the catalog and any private model repositories it uses.

To stage on an existing catalog branch, supply `--revision` with the
branch and `--expected-parent` with its full commit. If the catalog upload
reports a successful commit followed by a readback failure, inspect that
commit and its manifest locks before retrying with the branch's new parent.
Identical model payloads reuse their verified model commits on retry.
