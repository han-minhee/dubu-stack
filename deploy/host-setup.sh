#!/usr/bin/env bash
set -euo pipefail
exec "${DUBU_DEPLOY_BIN:-dubu-deploy}" host-setup "$@"
