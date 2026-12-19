# Release Dubu

Dubu ships as one versioned Rust workspace (`Cargo.toml`) paired with signed GHCR container images and declarative catalog manifests (`catalog/`).

## 1. Verify Source and Workspace Identity

```sh
bash scripts/check.sh
bash scripts/check_crates.sh
(cd site && npm ci && npm run check)
```

`scripts/check.sh` runs `cargo fmt`, `cargo clippy --workspace --all-targets --locked --no-deps -- -D warnings`, `cargo test` for the CPU/non-GPU workspace crates (`dubu-core`, `dubu-npu`, `dubu-gguf`, `dubu-tokenizer`, `dubu-dist`, `dubu-bench`, `dubu-media`, `dubu-appliance`, `dubu-ops`, `dubu-kv`, `dubu-server`, `dubu-cli`), `dubu ops release-check --root .`, and `shellcheck` when installed. GPU runtime crates (`dubu-engine`, `dubu-kernels`, `dubu-models`) are verified separately on target hardware.

`dubu ops release-check --root .` confirms that every crate in `crates/` aligns with `[workspace.package].version`, [`keys/cosign.pub`](../keys/cosign.pub) is present, and all checked-in `catalog/` recipes, profiles, media locks, and Heretic config pass validation. `scripts/check_crates.sh` dry-runs crates.io publishing and verifies every `.crate` archive in `target/package/`.

## 2. Initial Public Release Cutover (`dubu-stack-internal` -> `dubu-stack`)

Keep the existing private repository's full development history private, and initialize the public repository at `0.0.1` from the verified release tree:

1. **Rename the current private repository** `han-minhee/dubu-stack` to `han-minhee/dubu-stack-internal` (keeping all pre-release branches, tags, and history intact privately).
2. **Create the new public repository** `han-minhee/dubu-stack` (starting empty, visibility `PUBLIC`).
3. **Push a single clean initial commit** from the verified release tree with sole author `Han, Minhee <han-minhee@outlook.com>` and subject `chore: initial public release` (`git checkout --orphan public-main`, commit, verify empty `git diff <verified-tree> HEAD`, push to `han-minhee/dubu-stack` `main`).

## 3. Build and Verify Container Images

On a Linux `x86_64` host from a clean checkout, build the pure-Rust appliance image ([`deploy/docker/appliance.Dockerfile`](../deploy/docker/appliance.Dockerfile)) and ComfyUI worker image ([`deploy/docker/media-comfy.Dockerfile`](../deploy/docker/media-comfy.Dockerfile)), push to GHCR, sign the immutable digests with `cosign`, and run [`scripts/check_release.sh`](../scripts/check_release.sh):

```sh
bash scripts/check_release.sh "$RUNTIME_REF@sha256:$DIGEST"
```

## 4. Qualify Models, Tag Release, and Publish Crates

1. Quantize/repack and evaluate candidate models using `dubu quantize`, `dubu repack`, and `dubu eval` (with `benchmarks/llama-cpp/run-compare.sh` when comparing against an upstream `llama-server` baseline).
2. Sign and push the initial release tag (`git tag -s "v0.0.1" -m "Dubu v0.0.1"`) and publish the signed GHCR digests and release artifacts.
3. Publish workspace crates in dependency order (or via `cargo publish --workspace --locked --registry crates-io`) and smoke-test installation in a clean temporary directory:

```sh
cargo install dubu-cli --registry crates-io --version "=0.0.1" --locked --root "$tmp_dir"
"$tmp_dir/bin/dubu" --help
```

## 5. Public Repo Cutover and Project Site

Run the [quickstart](quickstart.md) from a fresh checkout. Record separate
results for the text appliance, a ComfyUI job through artifact download, and
a two-host run over physical USB4 and TCP. Record the source commit, model
hash, image digests, hardware, and backend. Use the [benchmark guide](../benchmarks/README.md)
for any comparison published with the release.

Review the public `han-minhee/dubu-stack` branch history, Actions logs, docs, and links after cutover. Confirm whether the default Hugging Face catalog (`dubu-stack/catalog`) should be made public or remain optional. Select **GitHub Actions** as the Pages source on `han-minhee/dubu-stack`, run **GitHub Pages** on `main`, and open the repository, the site, and the linked guides as a signed-out visitor.
