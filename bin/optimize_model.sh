#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
    echo 'Usage: optimize_model.sh REFERENCE.gguf WORK_DIR MODEL_ID [pipeline options...]' >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
reference=$1
work_dir=$2
model_id=$3
shift 3

exec python3 "$root/catalog/pipeline.py" "$reference" "$work_dir" --model-id "$model_id" "$@"
