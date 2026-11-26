#!/usr/bin/env bash
set -euo pipefail

image=${1:?Pass the image tag or digest to test}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
restricted=(--rm --read-only --cap-drop ALL --security-opt no-new-privileges=true
    --tmpfs "/run/halo:rw,nosuid,nodev,noexec,uid=10001,gid=10001,mode=0700")

docker run "${restricted[@]}" --entrypoint /opt/halo/bin/llama-server.bin "$image" --version
docker run "${restricted[@]}" --entrypoint /opt/halo/bin/ggml-rpc-server.bin "$image" --help

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
install -d -m0755 "$scratch/tls"
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=localhost \
    -addext subjectAltName=IP:127.0.0.1 -keyout "$scratch/tls/tls.key" \
    -out "$scratch/tls/tls.crt" 2>"$scratch/openssl.log" || { cat "$scratch/openssl.log"; exit 1; }
chmod 0644 "$scratch"/tls/tls.*
for embeddings in 0 1; do
    docker run "${restricted[@]}" -i -e "HALO_SMOKE_EMBEDDINGS=$embeddings" \
        --entrypoint python3 "$image" - < "$root/gateway_smoke.py"
    docker run "${restricted[@]}" -i -e "HALO_SMOKE_EMBEDDINGS=$embeddings" -e HALO_SMOKE_TLS=1 \
        -v "$scratch/tls:/run/secrets:ro,Z" --entrypoint python3 "$image" - < "$root/gateway_smoke.py"
done

status=0
output=$(docker run "${restricted[@]}" "$image" 2>&1) || status=$?
test "$status" = 1
printf '%s\n' "$output" | grep -F '/dev/kfd'
