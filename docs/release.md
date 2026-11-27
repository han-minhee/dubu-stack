# Release Halo LLM

`han-minhee/halo-llm` is the source repository. Stable releases attach the
Python wheel, `release-manifest.json`, and a public `qualification.json`.
GHCR provides separate serving and tools images. The Hugging Face catalog
pins model repositories and commits. Keep large data, private receipts,
credentials, and signing keys on a dedicated volume outside Git.

## 1. Set up the Linux builder

Use Linux amd64, Python 3.12 or later, Docker with BuildKit and Compose, and
the runtime prerequisites in the [deployment guide](deployment.md). For
release checks install ShellCheck, actionlint, jq, OpenSSL, Git, the
Rust toolchain used by the transport smoke test, GitHub CLI, Crane, Skopeo,
and Cosign. Use one publishing operator at a time. Authenticate the registry
tools with a credential store, and put a repository-scoped Hugging Face token
in a 0600 file. Set `HALO_COSIGN_PUBLIC_KEY` to the absolute path to the
checked-in public key when working outside the checkout.

Build the wheel from the committed archive and both images from a clean
checkout of the same commit. With Actions disabled, the operator runs the checks below.

~~~sh
VERSION=v0.1.0
SOURCE=$(git rev-parse HEAD)
mkdir -p "$WORK/wheel-source"
git archive "$SOURCE" | tar -xf - -C "$WORK/wheel-source"
python3 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip wheel --no-deps --wheel-dir "$WORK" "$WORK/wheel-source"
python -m pip install "$WORK/halo_llm-0.1.0-py3-none-any.whl[hub,qualification]"

halo-llm --receipt-file "$WORK/runtime.json" image build --output "$WORK/runtime.oci.tar"
halo-llm --receipt-file "$WORK/tools.json" image build --target tools --output "$WORK/tools.oci.tar"
halo-llm --receipt-file "$WORK/candidates.json" publish candidates \
  --runtime "$WORK/runtime.oci.tar" --tools "$WORK/tools.oci.tar" \
  --source-commit "$SOURCE" --key "$COSIGN_SIGNING_KEY"
RUNTIME=$(jq -r .runtime.ref "$WORK/candidates.json")
TOOLS=$(jq -r .tools.ref "$WORK/candidates.json")
mkdir -p "$WORK/transport"
bash bin/check_release.sh "$RUNTIME" "$TOOLS" "$WORK/transport" > "$WORK/linux-checks.json"
~~~

The candidate package names end in `-candidate`. Keep them private.
The CI-equivalent check verifies the restricted runtime and the distinct
tools image, plus emulated transport. Source checks, emulation, SDK results,
GPU runs, and physical USB4 results are separate evidence.

## 2. Build and review model variants

Start with `halo-llm model plan gemma-4-31b --tier 1` to check disk budgets.
The tool estimates candidate weight and KV fit once given a converted
reference with `--reference`. For hybrid and sparse models, use the
[measured KV geometry procedure](../catalog/README.md#automated-tier-quantization)
and pass `--kv-layout` for the exact context, slot, and cache settings. A
model's publisher context limit and the release profile's tested context
are separate settings.

The tools image includes the pinned converter checkout and its Python
environment, the native ROCm binaries, and the CLI. Create a writable job
directory owned by the image's UID and pass the host GPU device groups.
The example runs partial GPU calibration. Use the pinned daemon and the
site's verified worker endpoints and tensor split for pooled calibration.

~~~sh
docker run --rm --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add "$KFD_GID" --group-add "$RENDER_GID" --ulimit memlock=-1:-1 \
  -v "$MODEL_WORK:/work" "$TOOLS" model build gemma-4-31b /work/gemma \
  --tier 1 --tier 2 --tier 4

halo-llm --receipt-file "$WORK/gemma-build.json" model verify "$MODEL_WORK/gemma"
~~~

A job contains `source/`, `reference/`, `quantization/`, the corpus, and
`model-receipt.json`. Restart the same command in the same job to reuse
verified work. Use a new job if inputs or options change. For a verified
local checkpoint, stage it into `source/` and pass `--offline`. For public
checkpoints, `--aria2 --rate-limit 12M` caps transfers. With aria2, pass
`--scratch` to stage partials on a separate mounted volume.
Candidate recipes and tensor maps are starting points for qualification.
For example, quantized publisher tensors require an explicitly reviewed
requantization recipe when the converter retains their packed representation.

Review the exact upstream license, notices, any acceptable-use terms,
and the intended redistribution. Capture the decision in a private JSON
record with the following fields.

~~~json
{
  "schema": 1,
  "redistribution_approved": true,
  "source": {"repo": "UPSTREAM/REPO", "revision": "FULL_COMMIT", "license": "UPSTREAM_LICENSE"},
  "build_sha256": "BUILD_SHA256_FROM_MODEL_VERIFY",
  "license_sha256": "LICENSE_FILE_SHA256",
  "notices": {"NOTICE": "NOTICE_FILE_SHA256"}
}
~~~

Provide a reviewed Markdown summary of candidate measurements for the model
card. Use an empty notices object when there are no required notices.
Store notice files beside the license file. Stage reviewed weights in
dedicated HF repositories, and keep their visibility private through
qualification.

~~~sh
halo-llm --receipt-file "$WORK/gemma-hub.json" publish model "$MODEL_WORK/gemma" \
  --repo han-minhee/halo-gemma-4-31b-it-gguf --version "$VERSION" --source-commit "$SOURCE" \
  --review "$WORK/gemma-review.json" --license-file "$WORK/upstream-gemma/LICENSE" \
  --measurements "$WORK/gemma-measurements.md" --token-file "$HF_TOKEN_FILE"
~~~

Repeat for each approved derivative. Derivatives without approval use a
local deployment manifest and a source recipe. Respect publisher access
terms when downloading source files or linking an upstream artifact.
The Hub staging commands are safe to retry with identical files. A new
public release requires privately staged destinations for its final
revisions.

Assemble the catalog from approved model publication receipts and the
embedding profiles from a pinned catalog. Pass one `--publication` argument
per generation model. Set `EMBEDDING_CATALOG` to the local directory
containing the three tier manifests under `configs/`. The embedding GGUF
locks must point to dedicated `han-minhee` Hub repositories.
The files in `$WORK/catalog/configs` are the exact private draft to deploy
for final qualification. Their serving status permits the normal startup
path. The release verifier is the promotion gate.
When updating an existing catalog, start with all three tier manifests at its
exact current commit. Incorporate the assembled profiles while retaining the
existing model IDs in each tier. Use `--expected-parent "$CATALOG_PARENT"` when
publishing that draft. This pins the new commit to the catalog parent and keeps
the catalog README. For an initial catalog, omit `--expected-parent`.

~~~sh
halo-llm catalog assemble --publication "$WORK/gemma-hub.json" \
  --publication "$WORK/inkling-hub.json" --publication "$WORK/qwen27b-hub.json" \
  --embedding-catalog "$EMBEDDING_CATALOG" \
  --output "$WORK/catalog" --token-file "$HF_TOKEN_FILE"
halo-llm catalog materialize "$WORK/catalog" --models "$WORK/materialized" \
  --token-file "$HF_TOKEN_FILE"
halo-llm catalog validate --configs "$WORK/catalog/configs" --models "$WORK/materialized" \
  --output "$WORK/validated-configs"
halo-llm --receipt-file "$WORK/catalog-receipt.json" publish catalog "$WORK/catalog" \
  --version "$VERSION" --expected-parent "$CATALOG_PARENT" --token-file "$HF_TOKEN_FILE"
CATALOG_REVISION=$(jq -r .revision "$WORK/catalog-receipt.json")
~~~

## 3. Qualify the final artifacts

Use `halo-llm release matrix` for the required rows. It enumerates the
head family, worker family counts, model and link mode for each supported
size. Use separate physical evidence for each row. The release uses 1, 2,
and 4 nodes. An unsupported memory or topology claim needs evidence of a
capacity or daemon limit. Lack of a test host leaves the row open.

For each passing cell, run the [authenticated matrix benchmark](development.md)
with `--profile standard` and the exact `--manifest`, image digest,
source commit and catalog revision. Keep the candidate and comparison
settings fixed. Use `bin/check_sdk.py` to run the default, opt-in, and
switch tests. For worker interruption use `bin/check_worker_recovery.py`
followed by an independent `bin/bench_api.py` recovery run. Use the
available topology's real links and take counter snapshots before and
after. For each bonded cell, `bin/bench_api.py --soak-minutes 60
--concurrency 4` records the continuous soak stream. Record peak memory,
and run the [held-out quality evaluator](../benchmarks/strix-history/docs/methodology.md).
The quality input directories each contain `ppl/`, `humaneval.json`,
and `canaries.json` in the existing evaluator's format.

Place the release descriptor in `$WORK`. It contains `schema: 1`,
`version`, `identities` with `source_commit`, `image_digest`, and
`catalog_revision`, the relative paths `linux_checks` and `catalog_receipt`, and `rows`
keyed by the IDs from `halo-llm release matrix`. Evidence paths are
relative to this descriptor. Keep the deployed catalog under
`catalog/configs/` beside it.

| Field in a passing row | Required evidence |
| --- | --- |
| `status` | `passed`. |
| `hosts` | Map keyed by `head`, then `worker1` through `worker3` as applicable. Each entry supplies `family` (`strix` or `gorgon`), `architecture` (`gfx1151`), `gtt_bytes`, `kernel`, `rocm`, and `hardware` (APU SKU and memory configuration). |
| `benchmark` | Path to the standard authenticated matrix receipt with one model ID and a deployed manifest pin. |
| `sdk` | Paths keyed by `default`, `opt_in` for the single-host default profile on each family, and `switch` when the public tier admits multiple models. Repeat `--embedding` for 4B and 8B in the opt-in run. |
| `vmstat` | Map keyed by host role with `before` and `after` paths to `/proc/vmstat` snapshots. |
| `ping`, `recovery` | Pooled runs need two directional `LC_ALL=C ping` outputs per worker and a `fault` and recovery `benchmark` path per worker. |
| `links`, `head_links` | Direct runs need `before` and `after` USB4 daemon JSON snapshots per host and an ordered array of its head cable indices per worker. |
| `soak` | Bonded runs need the soak `benchmark` path and separate per-host `vmstat` snapshots. |
| `quality` | `baseline` and `candidate` held-out evaluator directories. |
| `comparison` | Path to JSON with `baseline` from the recipe, ordered `candidate_weight_sha256`, and measured `baseline_peak_bytes` and `candidate_peak_bytes`. If memory improves by less than 5%, include `primary` (`ttft` or `decode`) and at least ten matched `performance_pairs` with `control_ttft`, `candidate_ttft`, `control_decode`, and `candidate_decode`. |
| `local_manifest` | Path to the deployed manifest when the model is qualified for local builds and omitted from the public catalog. Match the public tier's embedding locks and reserves. |

For an `insufficient-memory` row supply `hosts`, `minimum_tier`, and
an `admission` JSON path. The admission report identifies `model`,
`source_commit`, `minimum_required_bytes`, and a `method` of
`verified-gguf-inventory` or `physical-load-admission`. For an
`unsupported-topology` four-node direct row supply `hosts` and a
`topology_limit` JSON path with `source_commit`, `reason`, and a
`method` of `pinned-daemon-limit` or `physical-topology-limit`.
Keep operator logs that show how each bound or topology limit was derived.

~~~sh
halo-llm --receipt-file "$WORK/verified.json" release verify "$WORK/release.json" \
  --runtime "$WORK/runtime.oci.tar" --tools "$WORK/tools.oci.tar"
~~~

## 4. Audit and publish the existing GitHub repository

Before opening the repository, inspect all reachable Git history and remote
refs, issues and PRs with attachments, Actions history and artifacts, and
benchmark files. Look for credentials, private endpoints and host state,
and licenses or data terms that limit redistribution. Rotate exposed keys
and resolve the source of any sensitive historical material. Review
dependency notices in both images. Keep the existing GitHub repository
private until every release cell is closed and the audit is approved.

1. Run `publish images` below. It verifies the complete matrix, copies
   both signed OCI indexes into their release packages, and verifies
   the destination digests and signatures. Make only the release packages
   public in their GitHub Packages settings.
2. In Hugging Face Settings, make the audited catalog and approved weight
   repositories public. Add the weight repositories to a Halo LLM collection.
   Preserve the catalog revision and every referenced model revision.
3. With the owner's approval, change `han-minhee/halo-llm` to public. Set
   the repo description and topics and protect `main` and semantic version
   tags. Keep Actions disabled. Protect the release tag namespace from
   updates and deletion. Sign and push the stable Git tag for the source
   commit that was qualified.
4. Try the deployment from a fresh Linux checkout with a new cache and
   anonymous GHCR and Hub access. Use the qualified digest and catalog
   revision, then run an authenticated inference request. Publish GitHub
   release assets only after this check.

~~~sh
halo-llm publish images "$WORK/release.json" --key "$COSIGN_SIGNING_KEY" --token-file "$HF_TOKEN_FILE" \
  --runtime "$WORK/runtime.oci.tar" --tools "$WORK/tools.oci.tar"
# After the visibility audit and clean checkout deployment:
git tag -s "$VERSION" "$SOURCE" -m "Halo LLM $VERSION"
git push origin "refs/tags/$VERSION"
halo-llm publish github "$WORK/release.json" --runtime "$WORK/runtime.oci.tar" \
  --tools "$WORK/tools.oci.tar" --wheel "$WORK/halo_llm-0.1.0-py3-none-any.whl"
~~~

The GitHub command rechecks physical evidence, the signed Git tag, anonymous
registry and Hub readback, and every uploaded release asset. It resumes the
same release after an interrupted upload. A published version always keeps
its recorded commit and digests. If an artifact needs to be replaced, qualify
a new version. Users can roll back by deploying the digest and catalog
revision in the previous release manifest.
