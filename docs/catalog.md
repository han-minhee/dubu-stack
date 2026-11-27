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

The checked-in candidate profiles use Gemma 4 31B Q4_K_M for generation.
All three tier manifests are published in the [private Qwen3 catalog revision](https://huggingface.co/han-minhee/halo-models/tree/e03d75c7aa88821c73772f1fb52651e4ed8e143f/configs).
Use that immutable commit as `HF_REVISION`. Candidate entries need explicit
activation. Promotion requires matching runtime and benchmark receipts.
The [publisher checkpoint locks and quantization recipes](../catalog/README.md)
cover Inkling 2 Mini, Qwen3.8 27B, Gemma 4 31B, Qwen3.8 Flash Next, and MiniMax
M3.1 Flash. Source acquisition and recipe availability are tracked
independently from serving qualification.

Catalog revision `8e8afc300cc791adaf63c3a738f945797e4c430a` includes the
[Inkling 2 Mini control profile](../configs/profiles/inkling-2-mini-control.json)
on all three tiers. It runs head-local and reserves 697 MiB for Q8_0
attention KV across four slots. On a separate test head, set that
revision as `HF_REVISION`, enable `HALO_ALLOW_CANDIDATE=1`, and select
`HALO_GENERATION_MODEL=inkling-2-mini`. Use a runtime built from
`ff58739` or later for the upstream filename alias. For offline staging,
put the verified artifact under its SHA-256 in the model cache.
[Published tier manifests](https://huggingface.co/han-minhee/halo-models/tree/8e8afc300cc791adaf63c3a738f945797e4c430a/configs)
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
   image's tool binaries on PATH in a task-owned job. Use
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

Stage weights using their locked basenames under `<model-root>/<model-id>/`.
Run the local check before publication.

~~~sh
bin/halo_publish.py --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG"
bin/halo_publish.py --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
  --repo han-minhee/halo-models --token-file "$HF_WRITE_TOKEN_FILE"
~~~

Pass `--variant MODEL=MANIFEST` for each selected optimizer output. The
publisher reads the tier from the manifest and finds the GGUFs alongside it.
It uses `MODEL` as the API ID and keeps the artifact paths from the variant.
Each affected tier retains its existing embeddings, reserves, and default
generation model. The resulting tier is a candidate.

~~~sh
bin/halo_publish.py --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
  --variant "qwen3-8-27b=$JOB/pipeline/qwen3-8-27b-1node/manifest.json" \
  --variant "inkling-2-mini=$JOB/pipeline/inkling-2-mini-1node/manifest.json"
~~~

For weights you built locally, put the publisher's license in `LICENSE`
and record the pinned publisher revision, source, and quantization changes
in `README.md`. Preserve any applicable `NOTICE`. Pass
`--model-docs MODEL=DIRECTORY` using the published model ID. The local
output and the Hub commit include the same files under `notices/MODEL/`.

Publish a candidate to an existing branch based on the intended catalog
commit. Use `--expected-parent` to refuse an unexpected catalog revision
before uploading. Leave the appliance pinned to its serving revision
until the candidate meets the release gates.

~~~sh
bin/halo_publish.py --models "$MODEL_ROOT" --output "$VERIFIED_CATALOG" \
  --variant "gemma-4-31b-publisher-control=$GEMMA_VARIANT_MANIFEST" \
  --model-docs "gemma-4-31b-publisher-control=$GEMMA_PUBLISHER_DOCS" \
  --repo han-minhee/halo-models --revision "$CANDIDATE_BRANCH" \
  --expected-parent "$EXPECTED_CATALOG_SHA" --token-file "$HF_WRITE_TOKEN_FILE" \
  --redistribution-approved
~~~

The publisher checks GGUF structure and bounds, filenames and split metadata,
hashes, exact cache tensor geometry, and 110/220/440 GiB tier budgets. For MLA
and other complex architectures supply the allocated cache cells and K/V widths
per layer from the pinned backend receipt. Confirm model licenses before
copying any weights into the catalog and preserve the model notices. A private
HF commit can contain pinned upstream references without copying their files.
During one invocation, tiers sharing the same file identity reuse its verified
SHA-256. Each tier still validates the GGUF layout and KV budget. The publisher
checks the file identities again before creating the Hub commit and reads
back the manifests, model documents, and weight metadata at that exact
revision. If readback fails after a commit is created, the error reports the
revision so it can be inspected before retrying.
