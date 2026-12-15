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

usage() {
    cat <<'EOF'
Install Dubu from source and initialize your workspace.

Usage: install.sh [OPTIONS]

Options:
  --dir DIR             Binary install directory (default: ~/.local/bin)
  --src DIR             Source checkout directory (default: ~/.local/share/dubu/src)
  --from-source PATH    Build from an existing local checkout instead of cloning
  --backend NAME        Backend feature: auto, hip, metal-native, wgpu, cuda, cpu
  --model SPEC          Model alias or Hugging Face repo to set/pull during init
  --hf-repo OWNER/REPO  Hugging Face catalog repository (default: han-minhee/dubu-catalog)
  --appliance           Initialize Linux Docker appliance workspace instead of local CLI
  --no-pull             Skip downloading the starter model during init
  --no-init             Install binary only; skip running `dubu init`
  --install-rust        Install rustup automatically if cargo is missing
  -h, --help            Show this help message
EOF
}

while (($# > 0)); do
    case "$1" in
        --dir)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --src)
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
    elif [[ "$os" == "Linux" && -e /dev/kfd ]] && (command -v rocminfo >/dev/null 2>&1 || command -v hipcc >/dev/null 2>&1); then
        echo "hip"
    else
        echo "wgpu"
    fi
}

if ! command -v cargo >/dev/null 2>&1; then
    if ((INSTALL_RUST)); then
        if ! command -v curl >/dev/null 2>&1; then
            echo "curl is required to install rustup." >&2
            exit 1
        fi
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        # shellcheck disable=SC1091
        source "$HOME/.cargo/env"
    else
        cat >&2 <<'EOF'
Rust/Cargo is required to build Dubu.
Install rustup first:
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
Or re-run with --install-rust.
EOF
        exit 1
    fi
fi

if [[ -n "$FROM_SOURCE" ]]; then
    BUILD_ROOT="$FROM_SOURCE"
else
    if ! command -v git >/dev/null 2>&1; then
        echo "git is required to clone $REPO_URL (or pass --from-source PATH)." >&2
        exit 1
    fi
    mkdir -p "$(dirname "$SRC_DIR")"
    if [[ -d "$SRC_DIR/.git" ]]; then
        git -C "$SRC_DIR" fetch --depth 1 origin main
        git -C "$SRC_DIR" checkout -q origin/main
    else
        git clone --depth 1 "$REPO_URL" "$SRC_DIR"
    fi
    BUILD_ROOT="$SRC_DIR"
fi

SELECTED_BACKEND=$(detect_backend)
echo "Building dubu-cli (backend feature: $SELECTED_BACKEND)..."
if [[ "$SELECTED_BACKEND" == "wgpu" ]]; then
    cargo build --manifest-path "$BUILD_ROOT/Cargo.toml" --locked --release -p dubu-cli
else
    cargo build --manifest-path "$BUILD_ROOT/Cargo.toml" --locked --release -p dubu-cli --no-default-features --features "$SELECTED_BACKEND"
fi

mkdir -p "$INSTALL_DIR"
install -m 0755 "$BUILD_ROOT/target/release/dubu" "$INSTALL_DIR/dubu"

if [[ "$(uname -s)" == "Linux" ]]; then
    echo "Building dubu-deploy for Linux appliance workflows..."
    cargo build --manifest-path "$BUILD_ROOT/Cargo.toml" --locked --release -p dubu-appliance --bin dubu-deploy
    install -m 0755 "$BUILD_ROOT/target/release/dubu-deploy" "$INSTALL_DIR/dubu-deploy"
fi

case ":$PATH:" in
    *":$INSTALL_DIR:"*) ;;
    *)
        echo "Add $INSTALL_DIR to your PATH:"
        echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
        ;;
esac

if ((NO_INIT)); then
    echo "Installed dubu to $INSTALL_DIR/dubu"
    exit 0
fi

INIT_ARGS=()
if ((APPLIANCE)); then
    INIT_ARGS+=(--mode appliance)
else
    INIT_ARGS+=(--mode local)
    if ((NO_PULL)); then
        INIT_ARGS+=(--no-pull)
    else
        INIT_ARGS+=(--pull)
    fi
fi
if [[ -n "$MODEL" ]]; then
    INIT_ARGS+=(--model "$MODEL")
fi
if [[ -n "$HF_REPO" ]]; then
    INIT_ARGS+=(--hf-repo "$HF_REPO")
fi

"$INSTALL_DIR/dubu" init "${INIT_ARGS[@]}"
