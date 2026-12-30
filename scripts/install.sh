#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${DUBU_GIT_URL:-https://github.com/han-minhee/dubu-stack.git}"
INSTALL_DIR="${DUBU_INSTALL_DIR:-$HOME/.local/bin}"
SRC_DIR="${DUBU_SRC_DIR:-$HOME/.local/share/dubu/src}"
FROM_SOURCE=""
BACKEND="auto"
MODEL=""
HF_REPO=""
APPLIANCE=0
NO_PULL=0
NO_INIT=0
INSTALL_RUST=0
INSTALL_DEPS=0
NO_AUTO_DEPS=0
SOURCE=0
VERSION=v0.1.0
CHECK_DEPS=0

usage() {
    cat <<'EOF'
Install a checksum-verified Dubu release. Run dubu in a terminal to complete first-time setup.

Usage: install.sh [OPTIONS]

Options:
  --check-deps          Run build, GPU, and NPU dependency checks and exit
  --dir DIR             Binary install directory (default: ~/.local/bin)
  --src DIR             Source checkout directory (default: ~/.local/share/dubu/src)
  --from-source PATH    Build from an existing local checkout instead of cloning
  --source              Build from Git instead of downloading a release
  --version TAG         Prebuilt release (default v0.1.0)
  --backend NAME        Backend feature: auto, hip, metal-native, wgpu, vulkan, cuda, cpu
  --model SPEC          Model alias or Hugging Face repo to set/pull during init
  --hf-repo OWNER/REPO  Hugging Face catalog repository (default: dubu-stack/catalog)
  --appliance           Initialize Linux Docker appliance workspace instead of local CLI
  --no-pull             Skip downloading the starter model during init
  --no-init             Install binary only; skip running `dubu init`
  --install-rust        Install rustup automatically if cargo is missing
  --install-deps        Install missing source-build prerequisites automatically
  --no-auto-deps        Skip automatic runtime dependency setup after install
  -h, --help            Show this help message
EOF
}

while (($# > 0)); do
    case "$1" in
        --source) SOURCE=1; shift ;;
        --version) VERSION="$2"; shift 2 ;;
        --check-deps)
            CHECK_DEPS=1
            shift
            ;;
        --dir)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --src)
            SOURCE=1
            SRC_DIR="$2"
            shift 2
            ;;
        --from-source)
            FROM_SOURCE="$2"
            shift 2
            ;;
        --backend)
            BACKEND="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --hf-repo)
            HF_REPO="$2"
            shift 2
            ;;
        --appliance)
            APPLIANCE=1
            shift
            ;;
        --no-pull)
            NO_PULL=1
            shift
            ;;
        --no-init)
            NO_INIT=1
            shift
            ;;
        --install-rust)
            INSTALL_RUST=1
            shift
            ;;
        --install-deps)
            INSTALL_DEPS=1
            shift
            ;;
        --no-auto-deps)
            NO_AUTO_DEPS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

detect_backend() {
    if [[ "$BACKEND" != "auto" ]]; then
        echo "$BACKEND"
        return
    fi
    local os arch
    os=$(uname -s)
    arch=$(uname -m)
    if [[ "$os" == "Darwin" && "$arch" == "arm64" ]]; then
        echo "metal-native"
    elif [[ "$os" == "Linux" && "$arch" == "x86_64" && -e /dev/kfd ]] && (command -v rocminfo >/dev/null 2>&1 || command -v hipcc >/dev/null 2>&1); then
        echo "hip"
    else
        echo "wgpu"
    fi
}

SELECTED_BACKEND=$(detect_backend)
MISSING_REQUIRED=0

dep_ok()   { printf '  [ok     ] %s\n' "$1"; }
dep_warn() { printf '  [warn   ] %s\n' "$1"; if [[ -n "${2:-}" ]]; then printf '            fix: %s\n' "$2"; fi; }
dep_miss() { printf '  [missing] %s\n' "$1"; if [[ -n "${2:-}" ]]; then printf '            fix: %s\n' "$2"; fi; MISSING_REQUIRED=$((MISSING_REQUIRED + 1)); }

has_linux_lib() {
    local pattern="$1"
    shift
    local p
    for p in "$@"; do
        if [[ -e "$p" ]]; then
            return 0
        fi
    done
    if command -v ldconfig >/dev/null 2>&1; then
        if ldconfig -p 2>/dev/null | grep -Fq "$pattern"; then
            return 0
        fi
    fi
    return 1
}

check_npu_deps() {
    local os arch
    os=$(uname -s)
    arch=$(uname -m)
    echo ""
    echo "NPU runtime (optional):"

    if [[ "$os" == "Darwin" ]]; then
        if [[ "$arch" == "arm64" && -e "/System/Library/Frameworks/CoreML.framework/CoreML" ]]; then
            dep_ok "Apple Neural Engine (CoreML.framework)"
        elif [[ "$arch" == "arm64" ]]; then
            dep_warn "CoreML.framework not found for Apple Neural Engine"
        else
            dep_warn "Apple Neural Engine requires Apple Silicon; GPU/CPU inference remains available"
        fi
        return
    fi

    if [[ "$os" != "Linux" ]]; then
        dep_warn "NPU probing is not supported on $os"
        return
    fi

    if [[ ! -d /sys/class/accel ]]; then
        dep_warn "/sys/class/accel not present (amdxdna / intel_vpu driver not loaded)" \
            "Load amdxdna (Linux 6.14+) or intel_vpu (Linux 6.10+) for NPU offload"
        return
    fi

    local matched=0
    local sys_node node vendor device dev_path rw_ok
    for sys_node in /sys/class/accel/accel*; do
        [[ -e "$sys_node" ]] || continue
        node=$(basename "$sys_node")
        vendor=$(tr '[:upper:]' '[:lower:]' < "$sys_node/device/vendor" 2>/dev/null || true)
        device=$(tr '[:upper:]' '[:lower:]' < "$sys_node/device/device" 2>/dev/null || true)
        dev_path="/dev/accel/$node"
        rw_ok=0
        if [[ -r "$dev_path" && -w "$dev_path" ]]; then
            rw_ok=1
        fi

        if [[ "$vendor" == "0x1022" || "$vendor" == "1022" ]]; then
            case "${device#0x}" in
                17f0|17f1|17f2|1502)
                    matched=$((matched + 1))
                    if ((rw_ok == 0)); then
                        dep_warn "AMD XDNA NPU at $dev_path is not read/write accessible" \
                            "sudo usermod -aG render \"\$USER\" && newgrp render"
                    elif has_linux_lib "libxrt_coreutil.so" \
                        /opt/xilinx/xrt/lib/libxrt_coreutil.so.2 \
                        /opt/xilinx/xrt/lib/libxrt_coreutil.so \
                        /usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2 \
                        /usr/lib/libxrt_coreutil.so; then
                        dep_ok "AMD XDNA NPU ($dev_path + libxrt_coreutil.so)"
                    else
                        dep_warn "AMD XDNA NPU ($dev_path accessible; libxrt_coreutil.so missing, using ioctl fallback)" \
                            "Run 'dubu doctor --fix deps' or install AMD XRT / set XILINX_XRT"
                    fi
                    ;;
            esac
        elif [[ "$vendor" == "0x8086" || "$vendor" == "8086" ]]; then
            case "${device#0x}" in
                7d1d|ad1d|643e|b03e)
                    matched=$((matched + 1))
                    if ((rw_ok == 0)); then
                        dep_warn "Intel NPU at $dev_path is not read/write accessible" \
                            "sudo usermod -aG render \"\$USER\" && newgrp render"
                    elif has_linux_lib "libze_intel_vpu.so" \
                        /usr/lib/x86_64-linux-gnu/libze_intel_vpu.so.1 \
                        /usr/lib/x86_64-linux-gnu/libze_loader.so.1 \
                        || has_linux_lib "libze_loader.so" \
                        || has_linux_lib "libopenvino_c.so"; then
                        dep_ok "Intel NPU ($dev_path + Level Zero / OpenVINO)"
                    else
                        dep_warn "Intel NPU ($dev_path accessible; Level Zero / OpenVINO runtime not found)" \
                            "Run 'dubu doctor --fix deps' to install minimal OpenVINO runtime"
                    fi
                    ;;
            esac
        fi
    done

    if ((matched == 0)); then
        dep_warn "No AMD XDNA or Intel NPU detected under /sys/class/accel; GPU inference remains available"
    fi
}

check_deps() {
    local os allow_rust_install
    os=$(uname -s)
    allow_rust_install="${1:-0}"
    MISSING_REQUIRED=0

    echo "Dubu dependency check ($os / $(uname -m), backend: $SELECTED_BACKEND)"
    echo ""
    echo "Build tools (required):"

    if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
        dep_ok "cargo / rustc ($(rustc --version | cut -d' ' -f2))"
        if ! command -v rustup >/dev/null 2>&1; then
            dep_warn "rustup not found; workspace requires Rust >= 1.100 (rust-toolchain.toml)"
        fi
    elif ((allow_rust_install)); then
        dep_warn "cargo missing (will install rustup via --install-rust)"
        if command -v curl >/dev/null 2>&1; then
            dep_ok "curl ($(command -v curl))"
        else
            dep_miss "curl not found (needed for --install-rust)" "Install curl with your package manager"
        fi
    else
        dep_miss "Rust / Cargo not found" \
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh (or pass --install-rust)"
    fi

    if [[ -n "$FROM_SOURCE" ]]; then
        if [[ -f "$FROM_SOURCE/Cargo.toml" ]]; then
            dep_ok "local source ($FROM_SOURCE)"
        else
            dep_miss "Cargo.toml not found in --from-source $FROM_SOURCE"
        fi
    else
        if command -v git >/dev/null 2>&1; then
            dep_ok "git ($(git --version | cut -d' ' -f3))"
        else
            dep_miss "git not found" "Install git or pass --from-source PATH"
        fi
    fi

    if [[ "$os" == "Darwin" ]]; then
        if xcode-select -p >/dev/null 2>&1 && command -v cc >/dev/null 2>&1; then
            dep_ok "Apple Xcode Command Line Tools (cc)"
        else
            dep_miss "Xcode Command Line Tools / C linker missing" "xcode-select --install"
        fi
    else
        if command -v cc >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1; then
            dep_ok "C compiler / linker ($(command -v cc || command -v gcc || command -v clang))"
        else
            dep_miss "No C compiler/linker found (cc, gcc, or clang)" \
                "Install build-essential (Debian/Ubuntu), gcc (Fedora), or base-devel (Arch)"
        fi
    fi

    echo ""
    echo "GPU backend ($SELECTED_BACKEND):"
    case "$SELECTED_BACKEND" in
        hip)
            if [[ -e /dev/kfd ]]; then
                if [[ -r /dev/kfd && -w /dev/kfd ]]; then
                    dep_ok "/dev/kfd accessible"
                else
                    dep_warn "/dev/kfd exists but is not read/write accessible" \
                        "sudo usermod -aG render,video \"\$USER\" && newgrp render"
                fi
            else
                dep_miss "/dev/kfd missing (required for HIP)" "Install AMDGPU KFD / ROCm kernel driver"
            fi
            if command -v hipcc >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
                dep_ok "ROCm toolchain found"
            else
                dep_warn "hipcc / rocminfo not found on PATH"
            fi
            ;;
        metal-native)
            if [[ "$os" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1; then
                dep_ok "Apple Metal / xcrun ready"
            else
                dep_miss "Metal native backend requires macOS with Xcode CLT" "xcode-select --install"
            fi
            ;;
        cuda)
            if command -v nvcc >/dev/null 2>&1; then
                dep_ok "CUDA toolkit (nvcc)"
            else
                dep_miss "nvcc not found for --backend cuda" "Install NVIDIA CUDA toolkit"
            fi
            if command -v nvidia-smi >/dev/null 2>&1; then
                dep_ok "NVIDIA driver (nvidia-smi)"
            else
                dep_warn "nvidia-smi not found"
            fi
            ;;
        wgpu|vulkan)
            if [[ "$os" == "Linux" ]]; then
                local dri_found=0 dri_rw=0 d
                for d in /dev/dri/renderD*; do
                    [[ -e "$d" ]] || continue
                    dri_found=1
                    if [[ -r "$d" && -w "$d" ]]; then
                        dri_rw=1
                    fi
                done
                if ((dri_found && dri_rw)); then
                    dep_ok "DRM render node (/dev/dri/renderD*)"
                elif ((dri_found)); then
                    dep_warn "/dev/dri/renderD* not accessible" "sudo usermod -aG render,video \"\$USER\""
                else
                    dep_warn "No /dev/dri/renderD* GPU render node found"
                fi
                if has_linux_lib "libvulkan.so" /usr/lib/x86_64-linux-gnu/libvulkan.so.1 /usr/lib64/libvulkan.so.1 /usr/lib/libvulkan.so.1 \
                    || command -v vulkaninfo >/dev/null 2>&1; then
                    dep_ok "Vulkan loader found"
                else
                    dep_warn "Vulkan loader (libvulkan.so.1) not detected; wgpu may fall back to CPU" \
                        "Install libvulkan1 / vulkan-icd-loader"
                fi
            else
                dep_ok "OS graphics backend ($SELECTED_BACKEND)"
            fi
            ;;
        cpu)
            dep_ok "CPU backend (no GPU driver required)"
            ;;
        *)
            dep_warn "Unknown backend '$SELECTED_BACKEND' (expected auto, hip, metal-native, wgpu, vulkan, cuda, cpu)"
            ;;
    esac

    check_npu_deps

    if ((APPLIANCE || CHECK_DEPS)) && [[ "$os" == "Linux" ]]; then
        echo ""
        echo "Appliance tools (optional):"
        if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
            dep_ok "docker compose ready"
        elif command -v docker >/dev/null 2>&1; then
            dep_warn "docker found without compose v2 plugin" "Install docker-compose-plugin"
        else
            dep_warn "docker not found (needed only for --mode appliance)"
        fi
        if command -v openssl >/dev/null 2>&1; then
            dep_ok "openssl found"
        else
            dep_warn "openssl not found (pass --no-tls in appliance mode for local testing)"
        fi
    fi
}

if ((CHECK_DEPS)); then
    check_deps 0
    if ((MISSING_REQUIRED > 0)); then
        echo ""
        echo "Missing $MISSING_REQUIRED required build dependencies." >&2
        exit 1
    fi
    echo ""
    echo "All required build dependencies are ready."
    exit 0
fi

install_release() (
    [[ "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Expected --version vX.Y.Z" >&2; exit 1; }
    case "$(uname -s)/$(uname -m)" in
        Linux/x86_64) target=x86_64-unknown-linux-gnu; allowed="wgpu hip cuda cpu" ;;
        Linux/aarch64|Linux/arm64) target=aarch64-unknown-linux-gnu; allowed="wgpu cpu" ;;
        Darwin/arm64) target=aarch64-apple-darwin; allowed="metal-native cpu" ;;
        *) echo "No binary for this platform. Use --source." >&2; exit 1 ;;
    esac
    [[ "$SELECTED_BACKEND" =~ ^[a-z-]+$ && " $allowed " == *" $SELECTED_BACKEND "* ]] ||
        { echo "Available backends for $target: $allowed. Or use --source." >&2; exit 1; }
    stem="dubu-$VERSION-$target-$SELECTED_BACKEND"
    base="https://github.com/han-minhee/dubu-stack/releases/download/$VERSION"
    mkdir -p "$INSTALL_DIR"
    tmp=$(mktemp -d "$INSTALL_DIR/.dubu.XXXXXXXX")
    trap 'rm -f "$tmp/sums" "$tmp/archive" "$tmp/dubu"; rmdir "$tmp"' EXIT
    fetch() { curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$base/$1" -o "$tmp/$2"; }
    fetch SHA256SUMS.txt sums
    expected=$(awk -v name="$stem.tar.gz" '$2==name {print $1}' "$tmp/sums")
    [[ "$expected" =~ ^[a-f0-9]{64}$ ]] || { echo "Missing or duplicate release checksum. Use --source if unpublished." >&2; exit 1; }
    fetch "$stem.tar.gz" archive
    if command -v sha256sum >/dev/null; then
        actual=$(sha256sum < "$tmp/archive")
    else
        actual=$(shasum -a 256 < "$tmp/archive")
    fi
    [[ "${actual%% *}" == "$expected" ]] || { echo "SHA-256 mismatch" >&2; exit 1; }
    tar -xzOf "$tmp/archive" "$stem/dubu" > "$tmp/dubu"
    test -s "$tmp/dubu"
    chmod 755 "$tmp/dubu"
    mv -f "$tmp/dubu" "$INSTALL_DIR/dubu"
)

install_build_deps() {
    local os="$1"
    local sudo_cmd=""
    if [[ "$(id -u)" -ne 0 ]]; then
        if command -v sudo >/dev/null 2>&1; then
            sudo_cmd="sudo"
        else
            echo "Cannot install system packages without root or sudo." >&2
            return 1
        fi
    fi
    if [[ "$os" == "Darwin" ]]; then
        if ! xcode-select -p >/dev/null 2>&1; then
            xcode-select --install || true
        fi
        return 0
    fi
    if command -v apt-get >/dev/null 2>&1; then
        $sudo_cmd apt-get update -qq && $sudo_cmd apt-get install -y -qq git curl build-essential libvulkan1
    elif command -v dnf >/dev/null 2>&1; then
        $sudo_cmd dnf install -y -q git curl gcc gcc-c++ make vulkan-loader
    elif command -v pacman >/dev/null 2>&1; then
        $sudo_cmd pacman -Sy --noconfirm --needed git curl base-devel vulkan-icd-loader
    else
        echo "No supported package manager found for --install-deps." >&2
        return 1
    fi
}

if ((SOURCE || INSTALL_RUST || INSTALL_DEPS)) || [[ -n "$FROM_SOURCE" ]]; then
    if ((INSTALL_DEPS)); then
        INSTALL_RUST=1
        install_build_deps "$(uname -s)"
    fi
    check_deps "$INSTALL_RUST"
    if ((MISSING_REQUIRED > 0)); then
        echo ""
        echo "Cannot build Dubu until required dependencies above are installed." >&2
        exit 1
    fi

    if ! command -v cargo >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        # shellcheck disable=SC1091
        source "$HOME/.cargo/env"
    fi

    if [[ -n "$FROM_SOURCE" ]]; then
        BUILD_ROOT="$FROM_SOURCE"
    else
        mkdir -p "$(dirname "$SRC_DIR")"
        if [[ -d "$SRC_DIR/.git" ]]; then
            git -C "$SRC_DIR" fetch --depth 1 origin main
            git -C "$SRC_DIR" checkout -q origin/main
        else
            git clone --depth 1 "$REPO_URL" "$SRC_DIR"
        fi
        BUILD_ROOT="$SRC_DIR"
    fi

    echo ""
    echo "Building dubu-cli (backend feature: $SELECTED_BACKEND)..."
    if [[ "$SELECTED_BACKEND" == "wgpu" ]]; then
        cargo build --manifest-path "$BUILD_ROOT/Cargo.toml" --locked --release -p dubu-cli
    else
        cargo build --manifest-path "$BUILD_ROOT/Cargo.toml" --locked --release -p dubu-cli --no-default-features --features "$SELECTED_BACKEND"
    fi

    mkdir -p "$INSTALL_DIR"
    install -m 0755 "$BUILD_ROOT/target/release/dubu" "$INSTALL_DIR/dubu"

else
    install_release
fi

case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        echo "Add $INSTALL_DIR to your PATH:"
        echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
        ;;
esac

if ((NO_INIT)) || { ((!APPLIANCE && !NO_PULL)) && [[ -z "$MODEL$HF_REPO" ]]; }; then
    if ((!NO_INIT && !NO_AUTO_DEPS)); then
        "$INSTALL_DIR/dubu" doctor --fix deps >/dev/null 2>&1 || true
    fi
    echo "Installed dubu to $INSTALL_DIR/dubu"
    exit 0
fi

INIT_ARGS=()
if ((APPLIANCE)); then
    SUBCMD=(cluster init)
else
    SUBCMD=(init)
    if [[ -n "$MODEL" ]]; then
        INIT_ARGS+=("$MODEL")
    fi
    if ((!NO_PULL)); then
        INIT_ARGS+=(--pull)
    fi
    if ((NO_AUTO_DEPS)); then
        INIT_ARGS+=(--no-auto-deps)
    fi
fi
SET_ARGS=()
if [[ -n "$HF_REPO" ]]; then
    SET_ARGS+=(-s "hub.repo=$HF_REPO")
fi

"$INSTALL_DIR/dubu" "${SET_ARGS[@]}" "${SUBCMD[@]}" "${INIT_ARGS[@]}" </dev/null
