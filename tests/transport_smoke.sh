#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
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
"$root/appliance/fetch-source.sh" https://github.com/han-minhee/usb4-rdma.git 94fff361cc01b1535b94f5c47c1caa4a7ffe8d2e "$usb4"
(
    cd "$usb4"
    cargo +1.99.0 build --locked --release -p usb4-rdma-daemon -p usb4-rdma
)
bin=$usb4/target/release
c++ -std=c++17 -Wall -Wextra -Werror -I"$root/appliance" -I"$usb4/include" \
    "$root/tests/transport_smoke.cpp" -L"$bin" -Wl,-rpath,"$bin" -lusb4_rdma -pthread -o "$tmp/stream"
mkdir "$tmp/emu"
# The emulated backend uses short local endpoints and a private directory.
sed 's@"/sys/kernel/config/thunderbolt/stream/0-1.0/u4rd"@"endpoint"@g' \
    "$usb4/examples/two-node.toml" > "$tmp/cluster.toml"
for rank in 0 1; do
    "$bin/usb4-rdma-daemon" serve --config "$tmp/cluster.toml" --node "$rank" \
        --socket "$tmp/$rank.sock" --backend emulated --emulated-dir "$tmp/emu" > "$tmp/$rank.log" 2>&1 &
    pids+=("$!")
done
for ((i=0; i<100; i++)); do
    if "$bin/usb4-rdma-daemon" monitor --socket "$tmp/0.sock" >/dev/null 2>&1 &&
       "$bin/usb4-rdma-daemon" monitor --socket "$tmp/1.sock" >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done
for mode in client incompatible; do
    : > "$tmp/port"
    USB4_RDMA_SOCKET="$tmp/0.sock" timeout 40 "$tmp/stream" server > "$tmp/port" &
    worker=$!
    pids+=("$worker")
    for ((i=0; i<50; i++)); do
        if [[ -s $tmp/port ]]; then break; fi
        sleep 0.1
    done
    read -r port < "$tmp/port"
    USB4_RDMA_SOCKET="$tmp/1.sock" timeout 35 "$tmp/stream" "$mode" "$port"
    if [[ $mode == client ]]; then
        wait "$worker"
    else
        rc=0
        wait "$worker" || rc=$?
        [[ $rc == 2 ]]
    fi
    unset 'pids[${#pids[@]}-1]'
done
echo 'C ABI stream passed fragmentation, idle liveness, and incompatible peer rejection (Linux emulation)'

if [[ -n ${HALO_TEST_ARTIFACT_DIR:-} ]]; then
    install -d "$HALO_TEST_ARTIFACT_DIR"
    install "$bin/usb4-rdma-daemon" "$tmp/stream" "$HALO_TEST_ARTIFACT_DIR/"
    install -m0644 "$bin/libusb4_rdma.so" "$HALO_TEST_ARTIFACT_DIR/"
    (
        cd "$HALO_TEST_ARTIFACT_DIR"
        sha256sum usb4-rdma-daemon stream libusb4_rdma.so > SHA256SUMS
    )
fi
