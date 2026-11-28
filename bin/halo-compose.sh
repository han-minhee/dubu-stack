#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec "${HALO_DEPLOY_BIN:-halo-deploy}" compose --root "$root" "$@"
