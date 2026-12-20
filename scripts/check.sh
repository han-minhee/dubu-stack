#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

cargo fmt --all --check
cargo clippy --workspace --all-targets --locked --no-deps -- -D warnings
if [[ $(uname -s) == Linux ]]; then
    cargo check --locked -p dubu-dist --features usb4-rdma --all-targets
fi
cargo test --workspace --locked --exclude dubu-kernels --exclude dubu-models --exclude dubu-engine
cargo run --locked -p dubu-cli -- ops release-check --root .

if command -v shellcheck >/dev/null 2>&1; then
    mapfile -t sh_files < <(git ls-files '*.sh')
    shellcheck -x "${sh_files[@]}"
fi
