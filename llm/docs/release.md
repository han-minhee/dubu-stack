# Release Dubu

Stable releases attach the `dubu-llm` and `dubu-image` wheels, `release-manifest.json`, and `qualification.json` to GitHub Releases, paired with signed GHCR container images and immutable Hugging Face commits in `han-minhee/dubu-catalog`.

## 1. Build wheels and candidate images

Prerequisites: Linux amd64, Python 3.12+, Docker Buildx/Compose, `shellcheck`, `actionlint`, `jq`, Rust 1.100.0 with Clippy and rustfmt, `gh`, `crane`, `skopeo`, and `cosign` (with `DUBU_COSIGN_PUBLIC_KEY` and a 0600 HF token file).

```sh
VERSION=v0.1.0
cd "$(git rev-parse --show-toplevel)"
SOURCE=$(git rev-parse HEAD)
mkdir -p "$WORK/wheel-source"
git archive "$SOURCE" llm image | tar -xf - -C "$WORK/wheel-source"
python3 -m venv "$WORK/venv" && . "$WORK/venv/bin/activate"
python -m pip wheel --no-deps --wheel-dir "$WORK" "$WORK/wheel-source/llm" "$WORK/wheel-source/image"
python -m pip install "$WORK/dubu_llm-0.1.0-py3-none-any.whl[hub,qualification]"

dubu-llm --receipt-file "$WORK/runtime.json" image build --output "$WORK/runtime.oci.tar"
dubu-llm --receipt-file "$WORK/tools.json" image build --target tools --output "$WORK/tools.oci.tar"
dubu-llm --receipt-file "$WORK/candidates.json" publish candidates \
  --runtime "$WORK/runtime.oci.tar" --tools "$WORK/tools.oci.tar" \
  --source-commit "$SOURCE" --key "$COSIGN_SIGNING_KEY"

RUNTIME=$(jq -r .runtime.ref "$WORK/candidates.json")
TOOLS=$(jq -r .tools.ref "$WORK/candidates.json")
mkdir -p "$WORK/transport"
bash llm/bin/check_release.sh "$RUNTIME" "$TOOLS" "$WORK/transport" > "$WORK/linux-checks.json"
```

## 2. Build and stage models and catalog

```sh
dubu-llm model plan gemma-4-31b --tier 1
docker run --rm --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add "$KFD_GID" --group-add "$RENDER_GID" --ulimit memlock=-1:-1 \
  -v "$MODEL_WORK:/work" "$TOOLS" model build gemma-4-31b /work/gemma --tier 1 --tier 2 --tier 4
dubu-llm --receipt-file "$WORK/gemma-build.json" model verify "$MODEL_WORK/gemma"
```

Record upstream license approval (`schema: 1`, `redistribution_approved: true`, `source`, `build_sha256`, `license_sha256`, `notices`) in `$WORK/gemma-review.json`, prepare a concise measurements Markdown file, and stage privately to Hugging Face:

```sh
dubu-llm --receipt-file "$WORK/gemma-hub.json" publish model "$MODEL_WORK/gemma" \
  --repo han-minhee/dubu-gemma-4-31b-it-gguf --version "$VERSION" --source-commit "$SOURCE" \
  --review "$WORK/gemma-review.json" --license-file "$WORK/upstream-gemma/LICENSE" \
  --measurements "$WORK/gemma-measurements.md" --token-file "$HF_TOKEN_FILE"
```

Assemble, verify, and publish the catalog manifests (pass `--expected-parent` when updating an existing catalog commit):

```sh
dubu-llm catalog assemble --publication "$WORK/gemma-hub.json" \
  --publication "$WORK/inkling-hub.json" --publication "$WORK/qwen27b-hub.json" \
  --embedding-catalog "$EMBEDDING_CATALOG" --output "$WORK/catalog" --token-file "$HF_TOKEN_FILE"
dubu-llm catalog materialize "$WORK/catalog" --models "$WORK/materialized" --token-file "$HF_TOKEN_FILE"
dubu-llm catalog validate --configs "$WORK/catalog/configs" --models "$WORK/materialized" --output "$WORK/validated-configs"
dubu-llm --receipt-file "$WORK/catalog-receipt.json" publish catalog "$WORK/catalog" \
  --version "$VERSION" --expected-parent "$CATALOG_PARENT" --token-file "$HF_TOKEN_FILE"
```

## 3. Qualify the release matrix

Collect physical evidence for all rows returned by `dubu-llm release matrix` into `$WORK/release.json` (`schema: 1`, `version`, `identities`, `linux_checks`, `catalog_receipt`, `rows`):

- Passing rows include `hosts`, `benchmark` (`bin/bench_matrix.py --profile standard`), `placement_log` (raw `llama-server` output), `sdk`, `vmstat` (before/after), `quality`, and `comparison`. The profile must set the recipe’s reasoning mode. Pooled runs also need `ping` and `recovery`. USB4 needs `links` and `head_links`. Bonded runs need `soak`.
- Unsupported/insufficient rows supply `hosts` and an `admission` or `topology_limit` JSON report.

```sh
dubu-llm --receipt-file "$WORK/verified.json" release verify "$WORK/release.json" \
  --runtime "$WORK/runtime.oci.tar" --tools "$WORK/tools.oci.tar"
```

## 4. Publish packages and GitHub release

First verify that the Engine workspace, Rust appliance, and both Python packages declare `$VERSION` without its leading `v`. Complete the Image gateway and worker builds and Engine checks for `$SOURCE`. Then audit Git history, licenses, and private host identifiers.

1. Promote and verify GHCR images (`publish images`), then mark the release packages and approved HF catalog/model repos public.
2. Tag and sign `$SOURCE`, test deployment from a clean Linux checkout with anonymous registry/Hub pulls, and publish the GitHub release assets:

```sh
dubu-llm publish images "$WORK/release.json" --key "$COSIGN_SIGNING_KEY" --token-file "$HF_TOKEN_FILE" \
  --runtime "$WORK/runtime.oci.tar" --tools "$WORK/tools.oci.tar"
git tag -s "$VERSION" "$SOURCE" -m "Dubu $VERSION"
git push origin "refs/tags/$VERSION"
dubu-llm publish github "$WORK/release.json" --runtime "$WORK/runtime.oci.tar" \
  --tools "$WORK/tools.oci.tar" --wheel "$WORK/dubu_llm-0.1.0-py3-none-any.whl" \
  --image-wheel "$WORK/dubu_image-0.1.0-py3-none-any.whl"
```
