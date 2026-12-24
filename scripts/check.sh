#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ -z "${CI:-}" && "${DUBU_CHECK_HOST_ONLY:-}" == 1 ]]; then
    echo "Local host-only checks. Device tests still required for release."
    exec cargo xtask check --host-only "$@"
fi
exec cargo xtask check "$@"
