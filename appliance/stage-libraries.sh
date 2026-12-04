#!/bin/bash
set -euo pipefail
base=/staging
inspection=$(mktemp -d)
trap 'rm -rf -- "$inspection"' EXIT
cp -L /build/bin/libggml-hip.so "$inspection/hip.so"
/opt/rocm/llvm/bin/llvm-objdump --offloading "$inspection/hip.so" > "$inspection/architecture.txt"
grep -qm1 -F gfx1151 "$inspection/architecture.txt"
install -d "$base/opt/unsown/bin" "$base/opt/unsown/lib" "$base/opt/rocm/lib" "$base/usr/share/doc/unsown-llm"
for binary in llama-server ggml-rpc-server; do
    install "/build/bin/$binary" "$base/opt/unsown/bin/$binary.bin"
done
install -d /staging-tools/opt/unsown/bin
for binary in llama-bench llama-imatrix llama-quantize; do
    install "/build/bin/$binary" "/staging-tools/opt/unsown/bin/$binary.bin"
done
cp -L /opt/usb4/lib/libusb4_rpc.so "$base/opt/unsown/lib/"
mapfile -t llama_libraries < <(find /build/bin -maxdepth 1 -regextype posix-extended \
    -regex '.*/lib[^/]+\.so(\.[0-9]+)*')
for library in "${llama_libraries[@]}"; do
    cp -a "$library" "$base/opt/unsown/lib/"
done
export LD_LIBRARY_PATH=/build/bin:/opt/rocm/lib:/opt/rocm/lib64:/opt/usb4/lib
for binary in /build/bin/llama-server /build/bin/ggml-rpc-server "${llama_libraries[@]}"; do
    if ! linkage=$(ldd "$binary" 2>&1); then
        printf 'Cannot inspect dynamic dependencies for %s: %s\n' "$binary" "$linkage" >&2
        exit 1
    fi
    if grep -F 'not found' <<<"$linkage"; then exit 1; fi
    while read -r soname library; do
        cp -L "$library" "$base/opt/rocm/lib/$soname"
    done < <(awk '$3 ~ /^\/opt\/rocm\// {print $1, $3}' <<<"$linkage")
done
for component in rocblas hipblaslt; do
    for source in "/opt/rocm/lib/$component/library" "/opt/rocm/lib64/$component/library"; do
        if [[ ! -d "$source" ]]; then continue; fi
        destination="$base/opt/rocm/lib/$component/library"
        install -d "$destination"
        while IFS= read -r -d '' file; do
            relative=${file#"$source"/}
            if [[ $relative == *gfx* && $relative != *gfx1151* ]]; then continue; fi
            install -D -m0644 "$file" "$destination/$relative"
        done < <(find -L "$source/" -type f -print0)
    done
done
# ROCm 10.1/10.2 resolves runtime code objects from the sibling KPack directory.
# ROCm's library prefix can contain symlinks to the versioned Core SDK.
rocm_root=$(dirname "$(readlink -f /opt/rocm/lib)")
kpack_dir="$rocm_root/.kpack"
test -r "$kpack_dir/blas_lib_gfx1151.kpack"
install -d "$base/opt/rocm/.kpack"
find -L "$kpack_dir" -maxdepth 1 -type f \
    \( -name '*_gfx1151.kpack' -o -name '*_gfx11-generic.kpack' \) \
    -exec install -m0644 -t "$base/opt/rocm/.kpack" {} +
if test -d /usr/share/doc; then
    for notice in /usr/share/doc/amdrocm-*/copyright; do
        if [[ -f $notice ]]; then
            package=$(basename "$(dirname "$notice")")
            cp "$notice" "$base/usr/share/doc/unsown-llm/$package.copyright"
        fi
    done
fi
cp /src/llama/LICENSE "$base/usr/share/doc/unsown-llm/llama.cpp.LICENSE"
cp /src/usb4/LICENSE "$base/usr/share/doc/unsown-llm/usb4-rdma.LICENSE"
cp /src/usb4/NOTICE "$base/usr/share/doc/unsown-llm/usb4-rdma.NOTICE"
