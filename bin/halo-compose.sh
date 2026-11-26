#!/usr/bin/env bash
# Discover host GPU groups before invoking Docker Compose.
set -euo pipefail
render=${RENDER_DEVICE:-/dev/dri/renderD128}
[[ -c /dev/kfd && -c $render ]]
export KFD_GID RENDER_GID
KFD_GID=$(stat -c %g /dev/kfd)
RENDER_GID=$(stat -c %g "$render")
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
overlays=(-f "$root/compose.yaml")
if [[ $KFD_GID != "$RENDER_GID" ]]; then
    overlays+=(-f "$root/compose.gpu-groups.yaml")
fi
if [[ ${HALO_RPC_TRANSPORT:-local} == usb4 ]]; then
    overlays+=(-f "$root/compose.usb4.yaml")
    if [[ -n ${HALO_USB4_SELINUX_LEVEL:-} ]]; then
        if [[ ! $HALO_USB4_SELINUX_LEVEL =~ ^s0:c[0-9]+,c[0-9]+$ ]]; then
            echo 'Set HALO_USB4_SELINUX_LEVEL to the running sidecar MCS level.' >&2
            exit 2
        fi
        overlays+=(-f "$root/compose.usb4.selinux.yaml")
    fi
fi
exec docker compose "${overlays[@]}" "$@"
