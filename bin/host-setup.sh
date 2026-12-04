#!/usr/bin/env bash
set -euo pipefail
exec "${UNSOWN_DEPLOY_BIN:-unsown-deploy}" host-setup "$@"
