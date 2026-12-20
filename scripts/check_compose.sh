#!/usr/bin/env bash
# Validate Docker Compose configurations and SELinux overlay invariants.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

DUBU_IMAGE=dubu:check KFD_GID=109 RENDER_GID=110 \
    docker compose -f deploy/compose/compose.yaml --profile head --profile worker config --quiet

DUBU_IMAGE=dubu:check KFD_GID=109 RENDER_GID=110 USB4_SOCKET_DIR=/tmp/dubu-check \
    DUBU_USB4_SELINUX_LEVEL=s0:c100,c200 \
    docker compose -f deploy/compose/compose.yaml -f deploy/compose/compose.usb4.yaml \
    -f deploy/compose/compose.gpu-groups.yaml -f deploy/compose/compose.usb4.selinux.yaml \
    --profile head --profile worker config --format json |
    jq -e '[.services.head, .services.worker] | all(.security_opt | sort == ["label=level:s0:c100,c200", "no-new-privileges:true"])'
