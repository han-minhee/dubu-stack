#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=appliance/backend-pins.env
source "$root/appliance/backend-pins.env"
tmp=$(mktemp -d)
pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
    rm -rf -- "$tmp"
}
trap cleanup EXIT
usb4=$tmp/usb4
"$root/appliance/fetch-source.sh" https://github.com/han-minhee/usb4-rdma.git "$USB4_REVISION" "$usb4"
(
    cd "$usb4"
    cargo +1.100.0 build --locked --release -p usb4-rdma-ctl -p usb4-llama-rpc
)
bin=$usb4/target/release
c++ -std=c++17 -Wall -Wextra -Werror -I"$root/appliance" -I"$usb4/include" -I"$usb4/adapters/llama-rpc" \
    "$root/tests/transport_smoke.cpp" -L"$bin" -Wl,-rpath,"$bin" -lusb4_rpc -pthread -o "$tmp/stream"
mkdir "$tmp/emu"
# The emulated backend uses short local endpoints and a private directory.
sed 's@"/sys/kernel/config/thunderbolt/stream/0-1.0/u4rd"@"endpoint"@g' \
    "$usb4/examples/two-node.toml" > "$tmp/cluster.toml"
for rank in 0 1; do
    "$bin/usb4-rdma-ctl" serve --config "$tmp/cluster.toml" --node "$rank" \
        --socket "$tmp/$rank.sock" --backend emulated --emulated-dir "$tmp/emu" > "$tmp/$rank.log" 2>&1 &
    pids+=("$!")
done
for ((i=0; i<100; i++)); do
    if "$bin/usb4-rdma-ctl" monitor --socket "$tmp/0.sock" >/dev/null 2>&1 &&
       "$bin/usb4-rdma-ctl" monitor --socket "$tmp/1.sock" >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done
(( i < 100 ))
run_case() {
    local server_mode=$1 client_mode=$2 server_expected=$3 client_expected=$4 allowed_peer=$5
    local worker i port server_rc=0 client_rc=0
    local flush_complete=$tmp/flushed-$server_mode-$client_mode
    : > "$tmp/port"
    USB4_RDMA_SOCKET="$tmp/0.sock" UNSOWN_RPC_ALLOWED_PEER="$allowed_peer" UNSOWN_TEST_FLUSH_COMPLETE="$flush_complete" \
        timeout 75 "$tmp/stream" "$server_mode" > "$tmp/port" &
    worker=$!
    pids+=("$worker")
    for ((i=0; i<50; i++)); do
        if [[ -s $tmp/port ]]; then break; fi
        sleep 0.1
    done
    read -r port < "$tmp/port"
    USB4_RDMA_SOCKET="$tmp/1.sock" UNSOWN_TEST_FLUSH_COMPLETE="$flush_complete" \
        timeout 65 "$tmp/stream" "$client_mode" "$port" || client_rc=$?
    wait "$worker" || server_rc=$?
    unset 'pids[${#pids[@]}-1]'
    if (( server_rc != server_expected || client_rc != client_expected )); then
        printf 'Unexpected %s/%s exit statuses: server=%s client=%s\n' \
            "$server_mode" "$client_mode" "$server_rc" "$client_rc" >&2
        return 1
    fi
}
run_case server client 0 0 127.0.0.1
run_case server incompatible 2 0 127.0.0.1
run_case rogue-server client-reject 0 2 127.0.0.1
run_case server client-reject 2 2 127.0.0.2

for rank in 0 1; do
    "$bin/usb4-rdma-ctl" monitor --socket "$tmp/$rank.sock" --links > "$tmp/$rank.json"
done
python3 - "$tmp/0.json" "$tmp/1.json" <<'PY'
import json
import sys
from pathlib import Path

server, client = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
payload = 2 * 1024 * 1024 + 17
assert server["submitted_payload_bytes"] == client["received_payload_bytes"] == payload + 1
assert client["submitted_payload_bytes"] == server["received_payload_bytes"] == payload + 2
PY
echo 'USB4 RPC passed fragmentation, 35 seconds idle, a contended idle receive, peer closure, version checks, and peer admission (Linux emulation)'

if [[ -n ${UNSOWN_TEST_ARTIFACT_DIR:-} ]]; then
    install -d "$UNSOWN_TEST_ARTIFACT_DIR"
    install "$bin/usb4-rdma-ctl" "$tmp/stream" "$UNSOWN_TEST_ARTIFACT_DIR/"
    install -m0644 "$bin/libusb4_rpc.so" "$UNSOWN_TEST_ARTIFACT_DIR/"
    (
        cd "$UNSOWN_TEST_ARTIFACT_DIR"
        sha256sum usb4-rdma-ctl stream libusb4_rpc.so > SHA256SUMS
    )
fi
