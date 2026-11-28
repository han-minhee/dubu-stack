#!/usr/bin/env bash
set -euo pipefail
exec "${HALO_DEPLOY_BIN:-halo-deploy}" host-setup "$@"
