#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

cargo fmt --all --check
cargo clippy --locked --no-deps -p dubu-appliance -p dubu-media -p dubu-ops -p dubu-core -p dubu-npu -p dubu-gguf -p dubu-tokenizer -p dubu-dist -p dubu-bench -p dubu-server -p dubu-cli --all-targets -- -D warnings
cargo test --locked -p dubu-core -p dubu-npu -p dubu-gguf -p dubu-tokenizer -p dubu-dist -p dubu-bench -p dubu-media -p dubu-appliance -p dubu-ops -p dubu-cli
cargo run --locked -p dubu-cli -- ops release-check --root .

if command -v shellcheck >/dev/null 2>&1; then
    shellcheck -x scripts/*.sh deploy/host-setup.sh deploy/docker/scripts/*.sh benchmarks/hardware/build_strix_instruments.sh benchmarks/llama-cpp/run-compare.sh
fi
