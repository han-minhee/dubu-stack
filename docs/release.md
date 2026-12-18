# Release Dubu

Dubu ships as one versioned Rust workspace (`Cargo.toml`) paired with signed GHCR container images and declarative catalog manifests (`catalog/`).

## 1. Verify Source and Workspace Identity

```sh
bash scripts/check.sh
bash scripts/check_crates.sh
(cd site && npm ci && npm run check)
```

`dubu ops release-check --root .` confirms that every crate in `crates/` aligns with `[workspace.package].version`, [`keys/cosign.pub`](../keys/cosign.pub) is present, and all checked-in `catalog/` recipes, profiles, media locks, and Heretic config pass validation. `scripts/check_crates.sh` dry-runs crates.io publishing and verifies every `.crate` archive in `target/package/`.

## 2. Pre-Release Archive and Clean History (Initial Public Release)

Before flipping repository visibility from private to public for the first time, archive the full pre-release history privately and replace the public `main` branch with one clean orphan commit matching the verified source tree:

1. Create a private archive repository (for example, `han-minhee/dubu-stack-pre-release-YYYYMMDD`), push a full mirror of the pre-release branches and tags, and mark the archive repository as archived on GitHub.
2. Create an orphan commit on a temporary branch from the verified release tree with sole author `Han, Minhee <han-minhee@outlook.com>` and subject `chore: initial public release`, verify `git diff <old-main> HEAD` is empty, and fast-forward or `--force-with-lease` update `main`.

## 3. Build and Verify Container Images

On a Linux `x86_64` host from a clean checkout, build the pure-Rust appliance image ([`deploy/docker/appliance.Dockerfile`](../deploy/docker/appliance.Dockerfile)) and ComfyUI worker image ([`deploy/docker/media-comfy.Dockerfile`](../deploy/docker/media-comfy.Dockerfile)), push to GHCR, sign the immutable digests with `cosign`, and run [`scripts/check_release.sh`](../scripts/check_release.sh):

```sh
bash scripts/check_release.sh "$RUNTIME_REF@sha256:$DIGEST"
```

## 4. Qualify Models, Tag Release, and Publish Crates

1. Quantize/repack and evaluate candidate models using `dubu quantize`, `dubu repack`, and `dubu eval` (with `benchmarks/llama-cpp/run-compare.sh` when comparing against an upstream `llama-server` baseline).
2. Sign and push the release tag (`git tag -s "v$VERSION" -m "Dubu v$VERSION"`) and publish the signed GHCR digests and release artifacts.
3. Publish workspace crates in dependency order (or via `cargo publish --workspace --locked --registry crates-io`) and smoke-test installation in a clean temporary directory:

```sh
cargo install dubu-cli --registry crates-io --version "=$VERSION" --locked --root "$tmp_dir"
"$tmp_dir/bin/dubu" --help
```

## 5. Visibility Cutover and Project Site

Run the [quickstart](quickstart.md) from a fresh checkout. Record separate
results for the text appliance, a ComfyUI job through artifact download, and
a two-host run over physical USB4 and TCP. Record the source commit, model
hash, image digests, hardware, and backend. Use the [benchmark guide](../benchmarks/README.md)
for any comparison published with the release.

Review the published branch history, Actions logs, docs, and links before changing repository visibility. Confirm whether the default Hugging Face catalog (`han-minhee/dubu-catalog`) should be made public or remain optional. After approval and integration, flip repository visibility to public, select **GitHub Actions** as the Pages source, and run **GitHub Pages** on `main`. Open the repository, the site, and the linked guides as a signed-out visitor.
