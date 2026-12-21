# Release Dubu

Dubu ships as one versioned Rust workspace (`Cargo.toml`) paired with signed GHCR container images and declarative catalog manifests (`catalog/`).

## 1. Verify Source and Workspace Identity

```sh
bash scripts/check.sh
bash scripts/check_crates.sh
(cd site && npm ci && npm run check)
```

`scripts/check.sh` runs `cargo fmt`, `cargo clippy --workspace --all-targets --locked --no-deps -- -D warnings`, `cargo test` for the CPU/non-GPU workspace crates (`dubu-core`, `dubu-npu`, `dubu-gguf`, `dubu-tokenizer`, `dubu-dist`, `dubu-bench`, `dubu-media`, `dubu-appliance`, `dubu-ops`, `dubu-kv`, `dubu-server`, `dubu-cli`), `dubu ops release-check --root .`, and `shellcheck` when installed. GPU runtime crates (`dubu-engine`, `dubu-kernels`, `dubu-models`) are verified separately on target hardware.

`dubu ops release-check --root .` confirms that every crate in `crates/` aligns with `[workspace.package].version`, [`keys/cosign.pub`](../keys/cosign.pub) is present, and all checked-in `catalog/` recipes, profiles, and media locks pass validation. `scripts/check_crates.sh` dry-runs crates.io publishing and verifies every `.crate` archive in `target/package/`.

## Release signing

Use [the current verification key](../keys/cosign.pub) for new releases.
Its SHA-256 fingerprint over DER SubjectPublicKeyInfo is
`9afb5ce2f2361eeaf9ba16ed0b03c88a4ac05534d7c30b55d307b83f1badba9a`.
The signing key stays outside the checkout and build containers.

On the signing host, in a clean checkout, sign each reviewed digest and review the Cosign transparency-log prompt before confirming publication.

```sh
dubu-sign --check
dubu-sign "$RUNTIME_REF@sha256:$DIGEST"
cosign verify --key keys/cosign.pub "$RUNTIME_REF@sha256:$DIGEST"
```

The offline self-test checks key possession and signature integrity. It does
not qualify an image. The release gate verifies the published signature
before running the image and compares its embedded key with the checkout.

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
