#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    printf 'usage: %s LLAMA_SOURCE NATIVE_UMA_DIR OUTPUT\n' "$0" >&2
    exit 2
fi

source_dir=$(realpath "$1")
native=$(realpath "$2")
output=$(realpath -m "$3")
here=$(dirname "$(realpath "$0")")
patches=$(realpath "$here/../llama-cpp")
if [[ -e "$output" ]]; then
    printf 'instrument build output already exists: %s\n' "$output" >&2
    exit 2
fi
available=$(df --output=avail -B1 "$(dirname "$output")" | tail -1)
if (( available < 21 * 1024 * 1024 * 1024 )); then
    printf 'insufficient space for the instruments plus the site reserve\n' >&2
    exit 2
fi
umask 077
mkdir -p "$output/source/tools/llama-bench" "$output/source/tools/perplexity"
cp "$source_dir/tools/llama-bench/llama-bench.cpp" "$output/source/tools/llama-bench/"
cp "$source_dir/tools/perplexity/perplexity.cpp" "$output/source/tools/perplexity/"
sha256sum "$output"/source/tools/*/*.cpp "$patches"/llama-{bench-context,perplexity-blocks,perplexity-stream}.patch \
    > "$output/inputs.sha256"
(
    cd "$output/source"
    git apply "$patches/llama-bench-context.patch"
    git apply "$patches/llama-perplexity-stream.patch"
    git apply "$patches/llama-perplexity-blocks.patch"
)

compile() {
    local name=$1
    local source=$2
    "${CXX:-g++}" -std=c++17 -O2 -DNDEBUG -fPIC -shared -pthread \
        -I "$source_dir/common" -I "$source_dir/include" -I "$source_dir/ggml/include" -I "$source_dir/vendor" \
        "$source" -L "$native/lib" -Wl,-z,defs -lllama-common -lllama -lggml -lggml-base \
        -o "$output/lib$name-impl.so"
}

compile llama-bench "$output/source/tools/llama-bench/llama-bench.cpp"
compile llama-perplexity "$output/source/tools/perplexity/perplexity.cpp"
sha256sum "$output"/lib*.so > "$output/instruments.sha256"
