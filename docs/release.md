# Release dubu-stack

dubu-stack ships as one versioned Rust workspace (`Cargo.toml`) paired with signed GHCR container images and declarative catalog manifests (`catalog/`).

## 1. Verify Source and Workspace Identity

```sh
cargo xtask check
cargo xtask verify crates
cargo xtask verify compose
cargo xtask verify site
```

`cargo xtask check` runs `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked --no-deps -- -D warnings`, fast workspace tests (non-GPU crates; run `cargo xtask test --tier gpu` on target hardware for `crate::engine`, `crate::kernels`, and `crate::models`), and catalog/version verification.

`cargo xtask verify crates` dry-runs crates.io publishing and verifies every `.crate` archive in `target/package/`. `cargo xtask verify compose` validates `deploy/compose/compose.yaml` and the USB4/SELinux overlays.

For the macOS CPU archive, install Homebrew zstd and point `LIBRARY_PATH` at a
directory containing only its static `libzstd.a`. Keep `brew` off the Cargo build
path so the LLVM bundler cannot pick a dynamic library. Use a fresh target
directory after changing library paths. Check `otool -L` for accidental
Homebrew dependencies. The Linux HIP archive sets
`CUBECL_HIP_SYS_HIP_VERSION_OVERRIDE=60850` for the locked bindings. Newer
`hipconfig` patch numbers can select bindings absent from that crate. Validate
runtime compatibility separately on each supported device.

Run the CPU regression tests on a CPU builder before timing the starter model.
They compare partial Q8 batches and both F16 and Q8 cache paths with reference results.

```sh
cargo test --locked -p dubu --lib --no-default-features --features cpu -- \
  cpu_q8_prefill_handles_partial_batches cpu_rope_kv_and_flash_attention --test-threads=1
```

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

## 4. Qualify v0.1.0

Test the installed CLI with a clean profile and a reviewed deployment profile. Verify model discovery, a chat response, the active backend and optimized kernel paths on each target. Retain checksums for the twelve archives. Compare source and registry builds with the same device, model, settings and repeated runs.

Cargo consumers do not inherit workspace patches. Verify the dependency graph in an external consumer before publishing. Resolve all required backend packages first, then verify `dubu`, `dubu-server` and `dubu-cli` in order. Stop on missing optimizations or failed checks.

### Registry rehearsal

Dubu uses [the fork's `dubu` branch](https://github.com/han-minhee/cubecl/tree/dubu)
with an exact `dubu-cubecl` requirement. `Cargo.lock` pins one Git commit for
all 22 packages. [Cargo's multiple locations](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#multiple-locations)
use the registry version for published consumers. The upstream `cubecl-hip-sys`
binding remains separate. No local registry or Cargo source replacement is required.

Before publishing, check out the fork's matching branch in a sibling directory
called `cubecl`. Use Python 3.12+ and the same Cargo toolchain in both workspaces.
From the Dubu root, with `CARGO_TARGET_DIR` unset, run the following commands.

```sh
(cd ../cubecl && python check-dubu.py)
python scripts/stage-registry.py ../archive-check --fork ../cubecl --archives ../cubecl/target/package
(cd ../archive-check && cargo check --locked --workspace --all-targets)
```

The optional `--fork` argument redirects only this process's Git fetch to the
local branch before its first push. Omit it once the locked revision is on
GitHub. Use a new destination each time. The rehearsal extracts the exact Cargo
archives, applies paths only to the scratch manifest and compares the compiled
feature selections for twelve release targets plus Vulkan and Metal. It checks
the revision, manifests, sources and build inputs of all 22 packages and writes
`parity.json`. This does not run any backend or measure throughput.

For each update, merge upstream main into the fork's `dubu` branch and review the
[release guide](https://github.com/han-minhee/cubecl/blob/dubu/DUBU.md). Bump all
exact versions together, including the Dubu manifest. Update the lock with
`cargo update -p dubu-cubecl --precise <full-commit>` and inspect the diff.
Retain HIP rocWMMA, WGPU, Vulkan, Metal, CUDA and CPU feature mappings and the
release optimization profile. Verify the active backend and kernel paths with
matched model, device and driver settings before signing off.

After approval, make the locked fork revision available and release CubeCL in
the dependency order printed by `python check-dubu.py --order-only`. Wait for
all exact versions to appear on crates.io. Run the registry check without
`--archives` so the scratch manifest relies entirely on crates.io.

```sh
python scripts/stage-registry.py ../registry-check
(cd ../registry-check && cargo check --locked --workspace --all-targets)
cargo xtask verify crates
```

Stop on any difference or unavailable package. Only then qualify and release
`dubu`, `dubu-server` and `dubu-cli` in dependency order.

Install `dubu-cli` into an empty prefix using `cargo install --locked --version =0.1.0 dubu-cli --root <prefix>`. Repeat with `--no-default-features --features <backend>`. Match the toolchain, compiler flags, optimization settings and driver between comparisons. The [Rust example](../crates/README.md) must also run from a standalone consumer without the checkout's Cargo configuration.

### Local Hub review

Publish only the generated `dubu-stack/catalog` overlay. The local bundle includes extra recipes, profiles and workflows for development.

```sh
python scripts/prepare-hub.py
dubu models build ../bundle
python scripts/prepare-hub.py --bundle ../bundle --out ../hub-review
```

Use an initialized profile. Run `python scripts/prepare-hub.py --sync` before compiling after edits to [catalog sources](../catalog/). Review any stale JSON files manually. Match each native weight to the pinned repository manifest, storage size, LFS SHA-256 and checksum list. Retain historical engine revisions. Recheck licenses, model terms, and remote heads before any upload.

Treat the output as a file overlay. Preserve weights, manifests, license files, evaluations and other repository content. Each model updates its card and checksum list. Gemma and Muse also replace an incorrectly attributed license appendix. Review [license provenance](model-licenses.md) before applying those two corrections. Never mirror with deletion. Keep the new source revision and runtime evidence separate from historical results.

### Host checks

Use `cargo test-host` for the explicit host-only allowlist or
`cargo xtask check --host-only` for formatting, Clippy, host tests and release metadata.
The default workspace check also runs tests that initialize devices.
CI retains those checks. Host-only checks cannot qualify hardware.

### Archive qualification

For a rehearsal, dispatch the Release workflow from the candidate branch and
select one native target. This builds only that target's backends with the
Cargo version in the filenames. A manual run cannot create a release. Tag
pushes always build the full matrix. Verify the workflow commit and qualify
the exact archive digests again if the draft rebuilds them.

The draft workflow checks build identity and the exact archive set. After runtime validation, create one `<archive-name>.json` per archive with `sha256`, active `backend`, `hardware`, `model_sha256` and boolean `chat_passed`. Run `python scripts/release-assets.py --dist dist --tag v0.1.0 --evidence ../evidence` before approval. Include the exact archive filename in `archive` and the full reviewed Git SHA
in `commit`. Use the starter GGUF or one of the nine indexed weights.
Record matching ordered kernel names in `source_kernels` and `registry_kernels`
and at least three paired throughput samples in `source_tokens_per_s`
and `registry_tokens_per_s`. Run both builds on the same hardware with the
same model and settings. The gate requires positive finite measurements and
exactly matching kernel sequences. With matching kernels, treat a drop of
less than 1% in the registry median relative to the source median as noise.
A drop of 1% or more fails. Compare before rounding and keep both sample
arrays the same length. Record `emulated` explicitly. Only native runs with
`emulated: false` qualify an archive.
Keep full evidence for independent review.

Collect traces separately from timed runs. For CPU, use a fresh directory per
build in `CUBECL_DEBUG_PLIRON` and set `parallelism = 1` under `[compilation]`
in the trace process's `cubecl.toml`. Run the same request on each build.

```sh
python scripts/cpu-trace.py ../source-dump > ../source-trace.json
python scripts/cpu-trace.py ../registry-dump > ../registry-trace.json
```

Use each output's `kernels` array in the corresponding evidence field. Keep
both `raw` arrays and dumps. CubeCL appends a build-dependent identifier to
entry points. The trace includes the kernel name and a digest of optimized LLVM
IR with only that entry point renamed. Different instructions, settings that
change the IR, or a different compilation order still fail the comparison.
Collect a new trace if the filesystem cannot distinguish compilation times.

For timing, remove the trace settings, alternate which build runs first and
fix warmups and sample counts before starting. Keep every measured sample.

### Prepublication check

Add `--preflight` to the full command below before replacing the repository.
Set `staged_install` after testing a locked path install from the staged
registry workspace. Set `signing_ready` after verifying a local test signature
and the public signing identity. Preflight keeps all twelve native runtime
checks. Run the full command again after cutover, tagging and installation
from crates.io.

### Final readiness check

Run `python scripts/readiness.py --local` on a clean tree for source checks. Run `python scripts/test-install.py` for inert installer fixtures. The full command recomputes the registry graph and package fingerprints against the reviewed commit and manifests. It reports missing evidence and exits unsuccessfully until every check passes.

```sh
python scripts/readiness.py --registry ../registry-check/parity.json --dist dist --evidence ../evidence
```

In addition to the twelve archive records, supply `release.json` in the evidence directory with `commit` (full SHA), `tag` and reviewed boolean results for `crate_install`, `docs_build`, `model_terms`, `anonymous_catalog`, `optimization_parity`, `repository_settings` and `signed_tag`. These are reviewer attestations. Keep the underlying measurements and links for inspection. The command never signs, pushes, uploads or runs inference.

## 5. Publish after approval

Preserve the existing public history, tag and release assets in a recovery copy. Establish the approved single-root repository under the intended name before tagging. Confirm the previous tag and three legacy binary names are absent. Protect the default branch and require CI. Enable private vulnerability reporting, issues and Discussions. Configure Pages from Actions and verify documentation links signed out. Sign the `v0.1.0` tag on the approved commit. Review the draft release and compare every checksum before making it public.
