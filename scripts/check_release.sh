#!/usr/bin/env bash
# Collect Linux source, container config, and exact-image smoke evidence.
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: check_release.sh RUNTIME_REF@sha256:DIGEST" >&2
    exit 2
fi

runtime=$1
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

[[ $(uname -s) = Linux && $(uname -m) = x86_64 && -z $(git status --porcelain) ]]
[[ $runtime =~ @sha256:[0-9a-f]{64}$ ]]
[[ $(crane digest "$runtime") = "${runtime##*@}" ]]

{
    bash scripts/check.sh
    DUBU_IMAGE=dubu:check KFD_GID=109 docker compose -f deploy/compose/compose.yaml --profile head --profile worker config --quiet
    DUBU_IMAGE=dubu:check KFD_GID=109 RENDER_GID=110 USB4_SOCKET_DIR=/tmp/dubu-check \
        DUBU_USB4_SELINUX_LEVEL=s0:c100,c200 \
        docker compose -f deploy/compose/compose.yaml -f deploy/compose/compose.usb4.yaml \
        -f deploy/compose/compose.gpu-groups.yaml -f deploy/compose/compose.usb4.selinux.yaml \
        --profile head --profile worker config --format json |
        jq -e '[.services.head, .services.worker] | all(.security_opt | sort == ["label=level:s0:c100,c200", "no-new-privileges:true"])'

    docker pull "$runtime"
    docker run --rm --network none --entrypoint /opt/dubu/bin/dubu "$runtime" --help
    docker run --rm --network none --entrypoint /opt/dubu/bin/dubu "$runtime" ops catalog-verify --root /opt/dubu
    docker run --rm --network none --entrypoint /bin/sh "$runtime" -c 'test -s /opt/dubu/keys/cosign.pub && test -s /opt/dubu/share/doc/dubu/NOTICE'
} >&2

jq -n --arg revision "$(git rev-parse HEAD)" --arg runtime "${runtime##*@}" \
    '{schema: 1, source_commit: $revision, runtime_digest: $runtime, source_checks: true, runtime_smoke: true}'
