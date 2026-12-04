#!/usr/bin/env bash
set -euo pipefail
exec "${UMA_DEPLOY_BIN:-uma-deploy}" host-setup "$@"
