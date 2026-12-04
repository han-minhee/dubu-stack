#!/usr/bin/env bash
# Collect distinct Linux source, emulated transport, and exact-image smoke evidence.
set -euo pipefail
if (( $# != 3 )); then
    echo 'Usage: check_release.sh RUNTIME_REF@sha256:DIGEST TOOLS_REF@sha256:DIGEST TRANSPORT_ARTIFACT_DIR' >&2
    exit 2
fi
runtime=$1
tools=$2
transport_dir=$(realpath "$3")
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
[[ $(uname -s) = Linux && $(uname -m) = x86_64 && -z $(git status --porcelain) ]]
[[ $runtime =~ @sha256:[0-9a-f]{64}$ && $tools =~ @sha256:[0-9a-f]{64}$ ]]
[[ $(crane digest "$runtime") = "${runtime##*@}" && $(crane digest "$tools") = "${tools##*@}" ]]

{
    cargo +1.100.0 fmt --manifest-path appliance/Cargo.toml --check
    cargo +1.100.0 clippy --locked --manifest-path appliance/Cargo.toml --all-targets -- -D warnings
    cargo +1.100.0 test --locked --manifest-path appliance/Cargo.toml
    python3 -m unittest discover -s tests -p 'test_*.py' -v
    shellcheck -x bin/*.sh appliance/*.sh tests/*.sh
    actionlint
    UNSOWN_IMAGE=unsown-llm:check KFD_GID=109 docker compose --profile head --profile worker config --quiet
    UNSOWN_IMAGE=unsown-llm:check KFD_GID=109 RENDER_GID=110 USB4_SOCKET_DIR=/tmp/unsown-check \
        UNSOWN_USB4_SELINUX_LEVEL=s0:c100,c200 \
        docker compose -f compose.yaml -f compose.usb4.yaml -f compose.gpu-groups.yaml \
        -f compose.usb4.selinux.yaml --profile head --profile worker config --format json |
        jq -e '[.services.head, .services.worker] | all(.security_opt | sort == ["label=level:s0:c100,c200", "no-new-privileges:true"])'

    UNSOWN_TEST_ARTIFACT_DIR="$transport_dir" bash tests/transport_smoke.sh
    docker pull "$runtime"
    docker pull "$tools"
    bash tests/image_smoke.sh "$runtime"
    docker run --rm --network none "$tools" model plan gemma-4-31b --tier 1
    docker run --rm --network none --entrypoint behavior-pipeline "$tools" --help
    docker run --rm --network none --entrypoint /opt/unsown/venv/bin/python "$tools" \
        /opt/llama.cpp/convert_hf_to_gguf.py --help
    for tool in llama-imatrix llama-quantize; do
        status=0
        usage=$(docker run --rm --network none --entrypoint "/opt/unsown/bin/$tool.bin" "$tools" --help 2>&1) || status=$?
        if (( status > 1 )) || [[ $usage != *Usage* && $usage != *usage* ]]; then
            printf '%s
' "$usage"
            exit 1
        fi
    done
    docker run --rm --network none --entrypoint sh "$runtime" -ec \
        'for tool in llama-bench llama-imatrix llama-quantize llama-perplexity; do test ! -e "/opt/unsown/bin/$tool.bin"; done'
} >&2

jq -n --arg revision "$(git rev-parse HEAD)" --arg runtime "${runtime##*@}" --arg tools "${tools##*@}" \
    '{schema: 1, source_commit: $revision, runtime_digest: $runtime, tools_digest: $tools,
      source_checks: true, emulated_transport: true, runtime_smoke: true, tools_smoke: true}'
