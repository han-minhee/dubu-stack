#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec "${UNSOWN_DEPLOY_BIN:-unsown-deploy}" compose --root "$root" "$@"
