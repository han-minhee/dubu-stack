#!/usr/bin/env bash
set -euo pipefail
if (( $# != 4 )); then
    echo 'Usage: calibrate.sh INPUT.gguf CORPUS.txt TARGET_GIB WORK_DIR' >&2
    exit 2
fi
fail() { echo "calibrate: $*" >&2; exit 1; }

input=$(realpath "$1")
corpus=$(realpath "$2")
budget=$3
build_dir=$(realpath "$4")
[[ -f $input && -f $corpus && $budget =~ ^[1-9][0-9]{0,3}$ && -d $build_dir ]] || fail 'invalid input, corpus, budget or work directory'
imatrix=$(realpath "$(command -v llama-imatrix.bin)")
quantize=$(realpath "$(command -v llama-quantize.bin)")

shard_count=1
shards=("$input")
if [[ $input =~ ^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$ ]]; then
    [[ ${BASH_REMATCH[2]} == 00001 ]] || fail 'input must be the first GGUF shard'
    shard_count=$((10#${BASH_REMATCH[3]}))
    (( shard_count >= 2 && shard_count <= 100 )) || fail 'unsupported shard count'
    prefix=${BASH_REMATCH[1]}
    shards=()
    for ((i=1; i<=shard_count; i++)); do
        printf -v shard '%s-%05d-of-%05d.gguf' "$prefix" "$i" "$shard_count"
        [[ -f $shard ]] || fail "missing source shard $shard"
        shards+=("$shard")
    done
fi

quant_flags=()
matrix_flags=()
provenance=()
type=${HALO_QUANT_TYPE:-solver}
name=${HALO_QUANT_BASENAME:-candidate}
buffer=${HALO_QUANT_BUFFER_MIB:-1024}
[[ $name =~ ^[a-zA-Z0-9][A-Za-z0-9_.-]{0,99}$ && $buffer =~ ^[1-9][0-9]{0,3}$ ]] || fail 'invalid candidate name or buffer size'
quant_flags+=(--max-buffer-size "$buffer")
if [[ $type == solver ]]; then
    quant_flags+=(--target-size "${budget}GiB" --state-file quant.state)
    type=F16
else
    [[ $type =~ ^[A-Z0-9_]+$ ]] || fail 'invalid quantization type'
fi
if [[ -n ${HALO_QUANT_RULES_FILE:-} ]]; then
    rules=$(realpath "$HALO_QUANT_RULES_FILE")
    quant_flags+=(--tensor-type-file "$rules")
    provenance+=("$rules")
fi
if [[ -n ${HALO_SOURCE_RECEIPT:-} ]]; then
    provenance+=("$(realpath "$HALO_SOURCE_RECEIPT")")
fi
case ${HALO_ALLOW_REQUANTIZE:-0} in
    0) ;;
    1) quant_flags+=(--allow-requantize) ;;
    *) fail 'HALO_ALLOW_REQUANTIZE must be 0 or 1' ;;
esac
case ${HALO_CALIBRATION_LAZY_TABLE:-0} in
    0) ;;
    1) matrix_flags+=(--lazy-mode on) ;;
    *) fail 'HALO_CALIBRATION_LAZY_TABLE must be 0 or 1' ;;
esac
if (( shard_count > 1 )); then
    quant_flags+=(--keep-split)
fi

case ${HALO_CALIBRATION_MODE:-partial} in
    partial)
        layers=${HALO_CALIBRATION_GPU_LAYERS:-25}
        [[ $layers =~ ^(0|[1-9][0-9]{0,2})$ ]] || fail 'invalid partial GPU layer count'
        offload=(-ngl "$layers" -lm mmap --device ROCm0)
        ;;
    usb4|tcp)
        : "${RPC_PEERS:?Set the pinned worker endpoint list}"
        : "${NODE_TENSOR_SPLIT:?Set the measured layer weights}"
        export HALO_RPC_TRANSPORT=${HALO_CALIBRATION_MODE}
        IFS=, read -ra peers <<< "$RPC_PEERS"
        devices=ROCm0
        for i in "${!peers[@]}"; do
            devices+=",RPC$i"
        done
        offload=(-ngl all -lm none --rpc "$RPC_PEERS" --device "$devices" --split-mode layer --tensor-split "$NODE_TENSOR_SPLIT")
        ;;
    *) echo 'HALO_CALIBRATION_MODE must be partial, usb4, or tcp' >&2; exit 2 ;;
esac
cd "$build_dir"
exec 9>.calibration.lock
flock -n 9 || fail 'another calibration process holds this work directory'

printf '%q ' "$input" "$corpus" "$imatrix" "$quantize" "$name" "$type" "$budget" "${provenance[@]}" \
    "${offload[@]}" "${matrix_flags[@]}" "${quant_flags[@]}" > calibration-options.part
printf '\n' >> calibration-options.part
if [[ -e calibration-options.txt ]]; then
    cmp -s calibration-options.part calibration-options.txt || fail 'options changed; use a fresh work directory'
    rm -f calibration-options.part
else
    mv calibration-options.part calibration-options.txt
fi
if [[ -e calibration-inputs.sha256 && -e calibration-results.sha256 ]]; then
    sha256sum --check --quiet calibration-inputs.sha256 calibration-results.sha256
    exit 0
fi
sha256sum -- "${shards[@]}" "$corpus" "$imatrix" "$quantize" "${provenance[@]}" calibration-options.txt > calibration-inputs.part
if [[ -e calibration-inputs.sha256 ]]; then
    cmp -s calibration-inputs.part calibration-inputs.sha256 || fail 'inputs changed; use a fresh work directory'
    rm -f calibration-inputs.part
else
    [[ ! -e quant.state && ! -e calibration.imatrix && ! -e "$name.gguf" ]] || fail 'found outputs without locked inputs'
    mv calibration-inputs.part calibration-inputs.sha256
fi

available_kib=$(df -Pk . | awk 'NR == 2 {print $4}')
(( available_kib >= (budget + 20) * 1024 * 1024 )) || fail "reserve ${budget} GiB for the candidate plus 20 GiB"

if [[ -e calibration-imatrix.sha256 ]]; then
    sha256sum --check --quiet calibration-imatrix.sha256
else
    "$imatrix" -m "$input" -f "$corpus" -o calibration-part.imatrix "${offload[@]}" "${matrix_flags[@]}"
    mv -f calibration-part.imatrix calibration.imatrix
    sha256sum calibration.imatrix > calibration-imatrix.part
    mv calibration-imatrix.part calibration-imatrix.sha256
fi

mkdir -p .quantize
outputs=()
if (( shard_count > 1 )); then
    "$quantize" --imatrix calibration.imatrix "${quant_flags[@]}" "$input" ".quantize/$name" "$type"
    for ((i=1; i<=shard_count; i++)); do
        printf -v shard '%s-%05d-of-%05d.gguf' "$name" "$i" "$shard_count"
        outputs+=("$shard")
    done
else
    "$quantize" --imatrix calibration.imatrix "${quant_flags[@]}" "$input" ".quantize/$name.gguf" "$type"
    outputs=("$name.gguf")
fi

for output in "${outputs[@]}"; do
    [[ -s .quantize/$output ]] || fail "quantizer did not write $output"
done
for output in "${outputs[@]}"; do
    mv -f ".quantize/$output" "$output"
done
sha256sum -- calibration.imatrix "${outputs[@]}" > calibration-results.part
mv calibration-results.part calibration-results.sha256
