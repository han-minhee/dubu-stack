# Release Dubu

Dubu ships as one versioned Rust workspace (`Cargo.toml`) paired with signed GHCR container images and declarative catalog manifests (`catalog/`).

## 1. Verify Source and Workspace Identity

```sh
cargo xtask check
cargo xtask verify crates
cargo xtask verify compose
cargo xtask verify site
```

`cargo xtask check` runs `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked --no-deps -- -D warnings`, fast workspace tests (non-GPU crates; run `cargo xtask test --tier gpu` on target hardware for `dubu-engine`, `dubu-kernels`, and `dubu-models`), and catalog/version verification.

`cargo xtask verify crates` dry-runs crates.io publishing and verifies every `.crate` archive in `target/package/`. `cargo xtask verify compose` validates `deploy/compose/compose.yaml` and the USB4/SELinux overlays.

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

On a Linux `x86_64` host from a clean checkout, build the pure-Rust runtime image ([`deploy/docker/dubu.Dockerfile`](../deploy/docker/dubu.Dockerfile)) and ComfyUI worker image ([`deploy/docker/media-comfy.Dockerfile`](../deploy/docker/media-comfy.Dockerfile)), push to GHCR, sign the immutable digests with `cosign`, and run `cargo xtask verify release`:

```sh
cargo xtask verify release "$RUNTIME_REF@sha256:$DIGEST"
```

## 4. Qualify Models, Tag Release, and Publish Crates

1. Quantize/repack and evaluate candidate models using `dubu quantize`, `dubu models repack`, and `dubu bench run` (with `benchmarks/external/llama-cpp/run-compare.sh` when comparing against an upstream `llama-server` baseline).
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
