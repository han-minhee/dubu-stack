#!/usr/bin/env bash
# Compare an upstream llama-server baseline against dubu serve using `dubu eval`.
set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: $0 LLAMA_ENDPOINT DUBU_ENDPOINT MODEL_ID [OUT_DIR]" >&2
    exit 2
fi

LLAMA_ENDPOINT=$1
DUBU_ENDPOINT=$2
MODEL_ID=$3
OUT_DIR=${4:-./runs/compare}
mkdir -p "$OUT_DIR"

cargo run --release -p dubu-cli -- eval run \
    --endpoint "$LLAMA_ENDPOINT" \
    --endpoint-kind llama-cpp \
    --model-id "$MODEL_ID" \
    --label llama-cpp-baseline \
    --tiers perf,quant,behavioral \
    -o "$OUT_DIR/llama.json"

cargo run --release -p dubu-cli -- eval run \
    --endpoint "$DUBU_ENDPOINT" \
    --endpoint-kind openai \
    --model-id "$MODEL_ID" \
    --label dubu-engine \
    --tiers perf,quant,behavioral \
    -o "$OUT_DIR/dubu.json"

cargo run --release -p dubu-cli -- eval compare \
    --baseline "$OUT_DIR/llama.json" \
    --candidate "$OUT_DIR/dubu.json" \
    --preset engine-parity \
    -o "$OUT_DIR/compare.json" \
    --markdown "$OUT_DIR/compare.md"
