# Publisher checkpoints and calibration recipes

`checkpoint-lock.json` pins the publisher revisions, conversion revision, byte
counts and SHA-256 hashes for model shards, tokenizer assets and configuration.
Stage the sources on an independently verified data volume. Keep the snapshots
and intermediate GGUFs outside Git.

```sh
python3 catalog/checkpoint.py stage "$MODEL" "$JOB/source" > "$JOB/source-receipt.json"
python3 catalog/checkpoint.py verify "$MODEL" "$JOB/source"
```

For a capped NAS relay, add `--aria2 --rate-limit 12M` to `stage` and set the
limit for the available link and volume. `stage` verifies one file at a time and
reuses the recorded identity of intact files on retry. `verify` rereads and
hashes every byte. Keep the source revision and notices with derivative weights.
Qwen Flash Next uses the Qwen Community License 1.0. Keep the campaign internal
and check the terms before redistribution or third-party serving.

Check out llama.cpp at the `converter_revision` in the lock and install its
conversion requirements. Run the converter on the verified local snapshot.
Increase disk headroom for the publisher files, converted reference, candidate,
and any model replica before starting large jobs.

```sh
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" "$JOB/source" \
  --outtype bf16 --outfile "$JOB/reference.gguf"
REFERENCE="$JOB/reference.gguf"
python3 catalog/generate_calibration.py "$JOB/corpus.txt"
mkdir -p "$JOB/quant"
```

For Flash Next and DeepSeek, add `--split-max-size 40G` during conversion and
pass `reference-00001-of-NNNNN.gguf` as `REFERENCE`. Check the actual shard count
and largest individual file. A single GGUF tensor can exceed the split limit.
Inkling's published NVFP4 and MXFP8 tensors are expanded from the original
values during conversion. DeepSeek preserves the original MXFP4 routed experts
in the reference, so changing those expert types requires explicit requantization.

| Profile ID | Initial weight target | `HALO_QUANT_TYPE` | Rules and calibration mode |
| --- | ---: | --- | --- |
| `inkling-2-mini` | 20 GiB | `Q8_0` | Profile `.types` file. Partial GPU and local NVMe. |
| `qwen3-8-27b` | 18 GiB | `solver` | Profile `.types` file. Partial GPU and local NVMe. |
| `gemma-4-31b` | 18 GiB | `solver` | Use the solver defaults for the existing comparison. |
| `qwen3-8-flash-next` | 105 GiB | `IQ4_NL` | Profile `.types` file. Two-node calibration with explicit lazy lookup-table loading. |
| `deepseek-v4-1-flash-1017` | 310 GiB | `Q2_K_S` | Profile `.types` file and `HALO_ALLOW_REQUANTIZE=1`. Qualify the lazy lookup and reference fit before calibration. |

```sh
export HALO_SOURCE_RECEIPT="$JOB/source-receipt.json"
export HALO_QUANT_BASENAME="$MODEL-halo-v1"
export HALO_QUANT_TYPE=solver
export HALO_QUANT_RULES_FILE="$PWD/catalog/$MODEL.types"
bin/calibrate.sh "$REFERENCE" "$JOB/corpus.txt" "$TARGET_GIB" "$JOB/quant"
```

Use the table's type, unset `HALO_QUANT_RULES_FILE` for Gemma, and set
`HALO_CALIBRATION_MODE=usb4` or `tcp` with the verified `RPC_PEERS` and
`NODE_TENSOR_SPLIT` for a pooled run. Enable selective lookup-table loading
with `HALO_CALIBRATION_LAZY_TABLE=1` only for Flash Next or DeepSeek and keep
those shards on local NVMe. The solver treats `TARGET_GIB` as its target.
Fixed-type recipes use it for free-space admission. Inspect the actual output
size and per-tensor types before testing fit. Measure the reference on a
topology that can hold its resident tensors before scheduling an imatrix job.

The job stores input and binary hashes, immutable options, imatrix checksums,
solver state, and each output shard hash. Restart with the same inputs and job
directory to reuse verified stages. Keep receipts with the measured runtime
configuration. Publish a candidate only after validating GGUF structure,
memory admission, and the applicable redistribution terms. Promote it after
held-out quality and authenticated streaming qualification pass.
