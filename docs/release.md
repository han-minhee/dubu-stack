# Release Dubu

Dubu ships as one versioned Rust workspace (`Cargo.toml`) paired with signed GHCR container images and declarative catalog manifests (`catalog/`).

## 1. Verify Source and Workspace Identity

```sh
bash scripts/check.sh
dubu ops release-check --root .
```

`dubu ops release-check` confirms that every crate in `crates/` aligns with `[workspace.package].version`, [`keys/cosign.pub`](../keys/cosign.pub) is present, and all checked-in `catalog/` recipes, profiles, media locks, and Heretic config pass validation.

## 2. Build and Verify Container Images

Build the pure-Rust appliance image ([`deploy/docker/appliance.Dockerfile`](../deploy/docker/appliance.Dockerfile)) and ComfyUI worker image ([`deploy/docker/media-comfy.Dockerfile`](../deploy/docker/media-comfy.Dockerfile)), sign digests with `cosign`, and run [`scripts/check_release.sh`](../scripts/check_release.sh):

```sh
bash scripts/check_release.sh "$RUNTIME_REF@sha256:$DIGEST"
```

## 3. Qualify Models and Tag Release

1. Quantize/repack and evaluate candidate models using `dubu quantize`, `dubu repack`, and `dubu eval` (with `benchmarks/llama-cpp/run-compare.sh` when comparing against an upstream `llama-server` baseline).
2. Sign and push the release tag (`git tag -s "v$VERSION" -m "Dubu v$VERSION"`) and publish the signed GHCR digests and release artifacts.

## Publish the project site

Run the [quickstart](quickstart.md) from a fresh checkout. Record separate
results for the text appliance, a ComfyUI job through artifact download, and
a two-host run over physical USB4 and TCP. Record the source commit, model
hash, image digests, hardware, and backend. Use the [benchmark guide](../benchmarks/README.md)
for any comparison published with the release.

Review the published branch history, Actions logs, docs, and links before a
visibility change. After approval and integration, select **GitHub Actions**
as the Pages source and run **GitHub Pages** on `main`. Open the repository,
the site, and the linked guides as a signed-out visitor.
