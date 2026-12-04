#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec "${UMA_DEPLOY_BIN:-uma-deploy}" compose --root "$root" "$@"
