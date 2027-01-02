#!/usr/bin/env bash
set -euo pipefail

# Build libdubu_xrt_bridge.so against an installed or extracted XRT 2.21+ tree.
# Searches $XILINX_XRT, /opt/xilinx/xrt, and ~/.local/opt/xrt19/tree/opt/xilinx/xrt.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/dubu_xrt_bridge.cpp"
OUT_DIR="${1:-${DUBU_XRT_BRIDGE_OUT_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/dubu/npu-runtime/amd-xdna}}"
OUT="${OUT_DIR}/libdubu_xrt_bridge.so"

XRT_ROOT="${XILINX_XRT:-}"
if [[ -z "${XRT_ROOT}" ]]; then
    for cand in \
        /opt/xilinx/xrt \
        "$HOME/.local/opt/xrt19/tree/opt/xilinx/xrt" \
        /usr/local/xilinx/xrt; do
        if [[ -f "${cand}/include/xrt/xrt_device.h" ]]; then
            XRT_ROOT="${cand}"
            break
        fi
    done
fi

if [[ -z "${XRT_ROOT}" || ! -f "${XRT_ROOT}/include/xrt/xrt_device.h" ]]; then
    echo "error: XRT headers not found (set XILINX_XRT=/path/to/opt/xilinx/xrt)" >&2
    exit 1
fi

CXX_BIN="${CXX:-g++}"
mkdir -p "${OUT_DIR}"

echo "Building ${OUT} against XRT at ${XRT_ROOT} ..."
"${CXX_BIN}" -std=c++17 -O3 -shared -fPIC \
    -Wall -Wextra \
    -I"${XRT_ROOT}/include" \
    -L"${XRT_ROOT}/lib" \
    -Wl,-rpath,"${XRT_ROOT}/lib" \
    "${SRC}" \
    -lxrt_coreutil -pthread \
    -o "${OUT}"

echo "Built ${OUT}"
echo "Export DUBU_XRT_BRIDGE_LIB=${OUT} if not installed in a default runtime search dir."
