#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec "${DUBU_DEPLOY_BIN:-dubu-deploy}" compose --root "$root" "$@"
