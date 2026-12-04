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
script=$(realpath -- "${BASH_SOURCE[0]}")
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
quant_threads=()
matrix_flags=()
provenance=()
type=${UNSOWN_QUANT_TYPE:-solver}
name=${UNSOWN_QUANT_BASENAME:-candidate}
buffer=${UNSOWN_QUANT_BUFFER_MIB:-1024}
calibration_only=${UNSOWN_CALIBRATION_ONLY:-0}
[[ $name =~ ^[a-zA-Z0-9][A-Za-z0-9_.-]{0,99}$ && $buffer =~ ^[1-9][0-9]{0,3}$ ]] || fail 'invalid candidate name or buffer size'
[[ $calibration_only == 0 || $calibration_only == 1 ]] || fail 'UNSOWN_CALIBRATION_ONLY must be 0 or 1'
if [[ -n ${UNSOWN_QUANT_THREADS:-} ]]; then
    [[ $UNSOWN_QUANT_THREADS =~ ^[1-9][0-9]{0,3}$ ]] || fail 'invalid UNSOWN_QUANT_THREADS'
    quant_threads=("$UNSOWN_QUANT_THREADS")
fi
quant_flags+=(--max-buffer-size "$buffer")
if [[ $type == solver ]]; then
    quant_flags+=(--target-size "${budget}GiB" --state-file quant.state)
    type=F16
else
    [[ $type =~ ^[A-Z0-9_]+$ ]] || fail 'invalid quantization type'
fi
if [[ -n ${UNSOWN_QUANT_RULES_FILE:-} ]]; then
    rules=$(realpath "$UNSOWN_QUANT_RULES_FILE")
    quant_flags+=(--tensor-type-file "$rules")
    provenance+=("$rules")
fi
if [[ -n ${UNSOWN_SOURCE_RECEIPT:-} ]]; then
    provenance+=("$(realpath "$UNSOWN_SOURCE_RECEIPT")")
fi
reference_hashes=()
if [[ -n ${UNSOWN_CONVERSION_RECEIPT:-}${UNSOWN_CONVERSION_RECEIPT_SHA256:-}${UNSOWN_CONVERSION_SHARDS_SHA256:-} ]]; then
    [[ -n ${UNSOWN_CONVERSION_RECEIPT:-} && ${UNSOWN_CONVERSION_RECEIPT_SHA256:-} =~ ^[a-f0-9]{64}$ ]] ||
        fail 'missing or invalid conversion receipt lock'
    receipt=$(realpath -e "$UNSOWN_CONVERSION_RECEIPT")
    sha=$(sha256sum -- "$receipt")
    sha=${sha%% *}
    [[ ${sha#\\} == "$UNSOWN_CONVERSION_RECEIPT_SHA256" ]] || fail 'conversion receipt SHA-256 mismatch'
    read -r -a reference_hashes <<< "${UNSOWN_CONVERSION_SHARDS_SHA256:-}"
    [[ ${#reference_hashes[@]} == "$shard_count" ]] || fail 'conversion receipt is missing shard digests'
    provenance+=("$receipt")
fi
check_reference_hashes() {
    (( ${#reference_hashes[@]} )) || return 0
    local expected entry actual
    for expected in "${reference_hashes[@]}"; do
        IFS= read -r entry || fail 'missing calibration input checksum'
        actual=${entry%% *}
        [[ $expected =~ ^[a-f0-9]{64}$ && ${actual#\\} == "$expected" ]] ||
            fail 'reference shard SHA-256 differs from the conversion receipt'
    done < "$1"
}
matrix_input_hashes() {
    LC_ALL=C head -n "$((shard_count + 2))" -- "$1" | sed 's/^\\//; s/ .*//'
}
matrix_source=
if [[ -n ${UNSOWN_IMATRIX_SOURCE_JOB:-} ]]; then
    matrix_source=$(realpath -e "$UNSOWN_IMATRIX_SOURCE_JOB")
    [[ $matrix_source != "$build_dir" &&
       -s $matrix_source/calibration-inputs.sha256 &&
       -s $matrix_source/calibration-imatrix.sha256 &&
       -s $matrix_source/calibration.imatrix ]] || fail 'the source job must contain a completed importance matrix'
    provenance+=("$matrix_source/calibration-inputs.sha256" "$matrix_source/calibration-imatrix.sha256"
                 "$matrix_source/calibration.imatrix")
fi
# A recipe promoted from the quantization search pins the exact matrix it measured.
pinned_matrix=
if [[ -n ${UNSOWN_IMATRIX_FILE:-}${UNSOWN_IMATRIX_SHA256:-} ]]; then
    [[ -n ${UNSOWN_IMATRIX_FILE:-} && ${UNSOWN_IMATRIX_SHA256:-} =~ ^[a-f0-9]{64}$ && -z $matrix_source ]] ||
        fail 'a pinned importance matrix needs UNSOWN_IMATRIX_FILE, UNSOWN_IMATRIX_SHA256 and no source job'
    pinned_matrix=$(realpath -e "$UNSOWN_IMATRIX_FILE")
    sha=$(sha256sum -- "$pinned_matrix")
    sha=${sha%% *}
    [[ ${sha#\\} == "$UNSOWN_IMATRIX_SHA256" ]] || fail 'pinned importance matrix SHA-256 mismatch'
    provenance+=("$pinned_matrix")
fi
case ${UNSOWN_QUANT_PURE:-0} in
    0) ;;
    1) quant_flags+=(--pure) ;;
    *) fail 'UNSOWN_QUANT_PURE must be 0 or 1' ;;
esac
case ${UNSOWN_ALLOW_REQUANTIZE:-0} in
    0) ;;
    1) quant_flags+=(--allow-requantize) ;;
    *) fail 'UNSOWN_ALLOW_REQUANTIZE must be 0 or 1' ;;
esac
case ${UNSOWN_CALIBRATION_LAZY_TABLE:-0} in
    0) ;;
    1) matrix_flags+=(--lazy-mode on) ;;
    *) fail 'UNSOWN_CALIBRATION_LAZY_TABLE must be 0 or 1' ;;
esac
for setting in UNSOWN_CALIBRATION_CTX_SIZE:--ctx-size UNSOWN_CALIBRATION_BATCH_SIZE:--batch-size \
    UNSOWN_CALIBRATION_UBATCH_SIZE:--ubatch-size UNSOWN_CALIBRATION_CHUNKS:--chunks UNSOWN_CALIBRATION_THREADS:--threads; do
    parameter=${setting%%:*}
    value=${!parameter:-}
    [[ -n $value ]] || continue
    if ! [[ $value =~ ^[1-9][0-9]{0,9}$ ]] || (( value > 2147483647 )); then
        fail "invalid $parameter"
    fi
    matrix_flags+=("${setting#*:}" "$value")
done
case ${UNSOWN_CALIBRATION_FIT:-} in
    "") ;;
    on|off) matrix_flags+=(--fit "$UNSOWN_CALIBRATION_FIT") ;;
    *) fail 'UNSOWN_CALIBRATION_FIT must be on or off' ;;
esac
if (( shard_count > 1 )); then
    quant_flags+=(--keep-split)
fi

case ${UNSOWN_CALIBRATION_MODE:-partial} in
    partial)
        layers=${UNSOWN_CALIBRATION_GPU_LAYERS:-25}
        load_mode=${UNSOWN_CALIBRATION_LOAD_MODE:-mmap}
        [[ $layers =~ ^(0|[1-9][0-9]{0,2})$ ]] || fail 'invalid partial GPU layer count'
        case $load_mode in
            mmap|none) ;;
            *) fail 'UNSOWN_CALIBRATION_LOAD_MODE must be mmap or none' ;;
        esac
        offload=(-ngl "$layers" -lm "$load_mode" --device ROCm0)
        ;;
    usb4|tcp)
        : "${RPC_PEERS:?Set the pinned worker endpoint list}"
        : "${NODE_TENSOR_SPLIT:?Set the measured layer weights}"
        export UNSOWN_RPC_TRANSPORT=${UNSOWN_CALIBRATION_MODE}
        IFS=, read -ra peers <<< "$RPC_PEERS"
        devices=ROCm0
        for i in "${!peers[@]}"; do
            devices+=",RPC$i"
        done
        offload=(-ngl all -lm none --rpc "$RPC_PEERS" --device "$devices" --split-mode layer --tensor-split "$NODE_TENSOR_SPLIT")
        ;;
    *) echo 'UNSOWN_CALIBRATION_MODE must be partial, usb4, or tcp' >&2; exit 2 ;;
esac
cd "$build_dir"
exec 9>.calibration.lock
flock -n 9 || fail 'another calibration process holds this work directory'

printf '%q ' "$input" "$corpus" "$imatrix" "$quantize" "$name" "$type" "$budget" "${provenance[@]}" \
    "${offload[@]}" "${matrix_flags[@]}" "${quant_flags[@]}" "${quant_threads[@]}" > calibration-options.part
if (( calibration_only )); then
    printf '%q ' calibration-only >> calibration-options.part
fi
printf '\n' >> calibration-options.part
if [[ -e calibration-options.txt ]]; then
    cmp -s calibration-options.part calibration-options.txt || fail 'options changed; use a fresh work directory'
    rm -f calibration-options.part
else
    mv calibration-options.part calibration-options.txt
fi
completed=0
if [[ -e calibration-inputs.sha256 && -e calibration-results.sha256 ]]; then
    check_reference_hashes calibration-inputs.sha256
    sha256sum --check --quiet calibration-inputs.sha256 calibration-results.sha256
    if [[ -z ${UNSOWN_SHARED_IMATRIX_DIR:-} || ! -f calibration-imatrix.sha256 ]]; then
        exit 0
    fi
    completed=1
else
    sha256sum -- "${shards[@]}" "$corpus" "$imatrix" "$quantize" "${provenance[@]}" calibration-options.txt > calibration-inputs.part
    check_reference_hashes calibration-inputs.part
    if [[ -e calibration-inputs.sha256 ]]; then
        cmp -s calibration-inputs.part calibration-inputs.sha256 || fail 'inputs changed; use a fresh work directory'
        rm -f calibration-inputs.part
    else
        [[ ! -e quant.state && ! -e calibration.imatrix && ! -e "$name.gguf" ]] || fail 'found outputs without locked inputs'
        mv calibration-inputs.part calibration-inputs.sha256
    fi
    available_kib=$(df -Pk . | awk 'NR == 2 {print $4}')
    if (( calibration_only )); then
        (( available_kib >= 20 * 1024 * 1024 )) || fail 'reserve 20 GiB for the calibration work volume'
    else
        (( available_kib >= (budget + 20) * 1024 * 1024 )) || fail "reserve ${budget} GiB for the candidate plus 20 GiB"
    fi
fi

shared_matrix=
if [[ -n ${UNSOWN_SHARED_IMATRIX_DIR:-} && -z $pinned_matrix ]]; then
    shared_dir=$(realpath -e "$UNSOWN_SHARED_IMATRIX_DIR")
    [[ -d $shared_dir ]] || fail 'the shared importance matrix directory is missing'
    # The optimizer shares this private directory within a single invocation.
    key=$({
        # Preserve the ordered source, corpus, and imatrix executable checksums.
        head -n "$((shard_count + 2))" calibration-inputs.sha256
        printf '%q ' "${UNSOWN_CALIBRATION_MODE:-partial}" "${offload[@]}" "${matrix_flags[@]}"
        printf '\n'
    } | sha256sum)
    shared_matrix=$shared_dir/${key%% *}
fi

if [[ -e calibration-imatrix.sha256 ]]; then
    sha256sum --check --quiet calibration-imatrix.sha256
else
    if [[ -n $pinned_matrix ]]; then
        cp --reflink=auto -- "$pinned_matrix" calibration-part.imatrix
    elif [[ -n $matrix_source ]]; then
        cmp -s <(matrix_input_hashes calibration-inputs.sha256) \
               <(matrix_input_hashes "$matrix_source/calibration-inputs.sha256") ||
            fail 'the source importance matrix used different input shards, corpus, or executable'
        (cd "$matrix_source" && sha256sum --check --strict --quiet calibration-imatrix.sha256)
        cp --reflink=auto -- "$matrix_source/calibration.imatrix" calibration-part.imatrix
    elif [[ -n $shared_matrix && -f $shared_matrix/calibration-imatrix.sha256 ]]; then
        (cd "$shared_matrix" && sha256sum --check --quiet calibration-imatrix.sha256)
        cp --reflink=auto -- "$shared_matrix/calibration.imatrix" calibration-part.imatrix
    else
        "$imatrix" -m "$input" -f "$corpus" -o calibration-part.imatrix "${offload[@]}" "${matrix_flags[@]}"
    fi
    [[ -s calibration-part.imatrix ]] || fail 'imatrix did not write data'
    mv -f calibration-part.imatrix calibration.imatrix
    sha256sum calibration.imatrix > calibration-imatrix.part
    mv calibration-imatrix.part calibration-imatrix.sha256
    if [[ -n $shared_matrix ]]; then
        printf '%s\n' "${key%% *}" > calibration-imatrix.reuse-key.part
        mv calibration-imatrix.reuse-key.part calibration-imatrix.reuse-key
    fi
fi
if [[ -n $shared_matrix && ! -e $shared_matrix && -f calibration-imatrix.reuse-key &&
      $(< calibration-imatrix.reuse-key) == "${key%% *}" ]]; then
    cache_part=$(mktemp -d -- "$shared_dir/.matrix.XXXXXXXX")
    trap 'rm -f -- "$cache_part/calibration.imatrix" "$cache_part/calibration-imatrix.sha256"; rmdir -- "$cache_part"' EXIT
    cp --reflink=auto -- calibration.imatrix "$cache_part/calibration.imatrix"
    cp -- calibration-imatrix.sha256 "$cache_part/calibration-imatrix.sha256"
    mv -T -- "$cache_part" "$shared_matrix"
    trap - EXIT
fi
if (( completed || calibration_only )); then
    exit 0
fi

if [[ $type == Q3_K_M && -n ${UNSOWN_QUANT_RULES_FILE:-} ]]; then
    rules_sha=$(sha256sum < "$rules")
    if [[ ${rules_sha%% *} == 80f7e56bd0e50e892bb2a54b7a7324e75635573944353077eea9afebdb62dd0c ]]; then
        python3 "${script%/*}/../catalog/reference_receipt.py" --check-minimax-matrix "$input" calibration.imatrix
    fi
fi

if [[ $type == IQ4_NL && -n ${rules:-} && ${rules##*/} == qwen3-8-flash-next-1node.types ]]; then
    "$quantize" --dry-run --imatrix calibration.imatrix "${quant_flags[@]}" "$input" "$type" "${quant_threads[@]}" \
        > calibration-native-sizing.log 2>&1
    python3 "${script%/*}/../catalog/reference_receipt.py" --check-flash-quantization calibration-native-sizing.log \
        --disk-gib "$budget"
fi

mkdir -p .quantize
outputs=()
if (( shard_count > 1 )); then
    "$quantize" --imatrix calibration.imatrix "${quant_flags[@]}" "$input" ".quantize/$name" "$type" "${quant_threads[@]}"
    for ((i=1; i<=shard_count; i++)); do
        printf -v shard '%s-%05d-of-%05d.gguf' "$name" "$i" "$shard_count"
        outputs+=("$shard")
    done
else
    "$quantize" --imatrix calibration.imatrix "${quant_flags[@]}" "$input" ".quantize/$name.gguf" "$type" "${quant_threads[@]}"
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
