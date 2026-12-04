#!/usr/bin/env bash
set -euo pipefail

image=${1:?Pass the image tag or digest to test}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
restricted=(--rm --read-only --cap-drop ALL --security-opt no-new-privileges=true
    --tmpfs "/run/unsown:rw,nosuid,nodev,noexec,uid=10001,gid=10001,mode=0700"
    --tmpfs "/tmp:rw,nosuid,nodev,noexec,uid=10001,gid=10001,mode=0700")

docker run "${restricted[@]}" --entrypoint /opt/unsown/bin/llama-server.bin "$image" --version
docker run "${restricted[@]}" --entrypoint /opt/unsown/bin/ggml-rpc-server.bin "$image" --help
docker run "${restricted[@]}" --entrypoint /opt/unsown/bin/pingap "$image" --version
docker run "${restricted[@]}" --entrypoint sh "$image" -ec '
    if command -v python3 || command -v nginx; then exit 1; fi
    for binary in llama-bench llama-imatrix llama-quantize llama-perplexity; do
        test ! -e "/opt/unsown/bin/$binary"
        test ! -e "/opt/unsown/bin/$binary.bin"
    done
    test ! -e /opt/unsown/bin/test-backend-ops
    set -- /opt/unsown/lib/libggml-cuda.so* /opt/unsown/lib/libggml-vulkan.so*
    for library do test ! -e "$library"; done
'

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
chmod 0755 "$scratch"
install -d -m0755 "$scratch/tls"
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -config /dev/null -subj /CN=localhost \
    -addext subjectAltName=IP:127.0.0.1 -addext basicConstraints=critical,CA:FALSE \
    -keyout "$scratch/tls/tls.key" -out "$scratch/tls/tls.crt" 2>"$scratch/openssl.log" ||
    { cat "$scratch/openssl.log"; exit 1; }
chmod 0644 "$scratch"/tls/tls.*
smoke=$(cargo +1.100.0 test --locked --manifest-path "$root/appliance/Cargo.toml" \
    --test gateway_smoke --no-run --message-format=json |
    python3 -c 'import json,sys; paths = [d["executable"] for d in map(json.loads, sys.stdin) if d.get("target", {}).get("name") == "gateway_smoke" and d.get("executable")]; (path,) = paths; print(path)')
install -m0755 "$smoke" "$scratch/gateway-smoke"
docker run "${restricted[@]}" -e UNSOWN_SMOKE_PINGAP=/opt/unsown/bin/pingap \
    -v "$scratch:/fixture:ro,Z" --entrypoint /fixture/gateway-smoke "$image" \
    --ignored --exact packaged_pingap_contract

status=0
output=$(docker run "${restricted[@]}" "$image" 2>&1) || status=$?
test "$status" = 1
printf '%s\n' "$output" | grep -F '/dev/kfd'
