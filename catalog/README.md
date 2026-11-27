# Publisher checkpoints and calibration recipes

`checkpoint-lock.json` pins the publisher revisions, conversion revision, byte
counts and SHA-256 hashes for model shards, tokenizer assets and configuration.
Stage the sources on an independently verified data volume. Keep the snapshots
and intermediate GGUFs outside Git.

```sh
python3 catalog/checkpoint.py stage "$MODEL" "$JOB/source" > "$JOB/source-receipt.json"
python3 catalog/checkpoint.py verify "$MODEL" "$JOB/source"
```

For a capped staging transfer, add `--aria2 --rate-limit 12M` to `stage` and set the
limit for the available link and volume. `stage` verifies one file at a time and
reuses the recorded identity of intact files on retry. `verify` rereads and
hashes every byte. Keep the source revision and notices with derivative weights.
Use `--scratch /path/to/nvme` with `--aria2` to put new partial downloads
on a faster volume. Keep the same scratch and destination paths on retry.
Existing destination-volume partials resume in place. Across volumes,
staging verifies the source and a temporary destination copy before
publishing the shard. Keep space for one full shard plus 20 GiB on each
volume and run one stage process per checkpoint destination.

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

For Flash Next and MiniMax M3.1 Flash, add `--split-max-size 40G` during
conversion and pass `reference-00001-of-NNNNN.gguf` as `REFERENCE`. Check the
actual shard count and largest file. A single GGUF tensor can exceed
the split limit.
Inkling's published NVFP4 and MXFP8 tensors are expanded from the original
values during conversion. MiniMax's publisher snapshot contains NVFP4 and
MXFP8 tensors. Run the following local conversion to keep the packed NVFP4
tensors in private disk scratch while the pinned writer produces its normal
split GGUF. Use a disk-backed scratch directory and budget the 260 GiB spool
cap in addition to the converted reference and source files.

```sh
python3 catalog/convert_spooled.py \
  --converter "$LLAMA_CPP" \
  --converter-revision 171527522610996f5f0acf12334e185156ca8f44 \
  --spool-parent "$JOB" \
  -- "$JOB/source" --outtype bf16 --split-max-size 40G \
  --outfile "$JOB/reference.gguf"
```

Verify the converted tensor types and expert scales before calibration.
For a comparison that changes retained expert tensor types,
use the pipeline's explicit `--allow-requantize` option and validate the
result against the publisher-derived reference. The locked 48-shard MiniMax
checkpoint covers the base model. The baseline recipe excludes the
separate DSpark draft.

Preserve the MiniMax publisher's copyright and license notice with any
derivative weights. The community license has terms for commercial use.
[MiniMax publisher license](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/LICENSE)

| Profile ID | Initial weight target | `HALO_QUANT_TYPE` | Rules and calibration mode |
| --- | ---: | --- | --- |
| `inkling-2-mini` | 20 GiB | `Q8_0` | Profile `.types` file. Partial GPU and local NVMe. |
| `qwen3-8-27b` | 18 GiB | `solver` | Profile `.types` file. Partial GPU and local NVMe. |
| `gemma-4-31b` | 18 GiB | `solver` | Use the solver defaults for the existing comparison. |
| `qwen3-8-flash-next` | 105 GiB | `IQ4_NL` | Profile `.types` file. Two-node calibration with explicit lazy lookup-table loading. |
| `minimax-m3-1-flash` | Plan from the converted inventory | `Q3_K_M` to screen first | Text generation with 4,096 tokens per slot. Check the exact resulting fit and expert-scale correctness before pooled calibration or serving. |

```sh
export HALO_SOURCE_RECEIPT="$JOB/source-receipt.json"
export HALO_QUANT_BASENAME="$MODEL-halo-v1"
export HALO_QUANT_TYPE=solver
export HALO_QUANT_RULES_FILE="$PWD/catalog/$MODEL.types"
bin/calibrate.sh "$REFERENCE" "$JOB/corpus.txt" "$TARGET_GIB" "$JOB/quant"
```

Use the table's type and unset `HALO_QUANT_RULES_FILE` for the default Gemma
and MiniMax comparisons. Set
`HALO_CALIBRATION_MODE=usb4` or `tcp` with the verified `RPC_PEERS` and
`NODE_TENSOR_SPLIT` for a pooled run. Enable selective lookup-table loading
with `HALO_CALIBRATION_LAZY_TABLE=1` when testing Flash Next and keep
those shards on local NVMe. The solver treats `TARGET_GIB` as its target.
Fixed-type recipes use it for free-space admission. Inspect the actual output
size and per-tensor types before testing fit. Measure the reference on a
topology that can hold its resident tensors before scheduling an imatrix job.

The partial profile defaults to mmap. Set
`HALO_CALIBRATION_LOAD_MODE=none` to screen conventional loading on a host
with sufficient RAM to hold the reference. Use a fresh calibration work
directory when changing the load mode or GPU layer count.

Pin the importance-matrix shape for memory-constrained runs. Context and
batch sizes of 512 tokens give the pinned backend one sequence per batch.
Set `HALO_CALIBRATION_CHUNKS=1` in a fresh work directory for a one-chunk
screen, and leave it unset when processing the full corpus.

```sh
export HALO_CALIBRATION_CTX_SIZE=512 HALO_CALIBRATION_BATCH_SIZE=512
export HALO_CALIBRATION_UBATCH_SIZE=128 HALO_CALIBRATION_THREADS=8
export HALO_CALIBRATION_FIT=off
```

Explicit settings appear in the job's option lock and the shared matrix
cache key. Leaving these settings unset keeps the backend defaults.

Set `HALO_QUANT_THREADS` when writing weights in a CPU-limited job. For a
job allotted four CPUs, use `HALO_QUANT_THREADS=4`. This value controls the
quantizer separately from `HALO_CALIBRATION_THREADS` and is recorded in the
output job's option lock. A different quantizer thread count requires a new
output directory. The same verified importance matrix can be reused.

When a converted reference fits on GPU-host NVMe but the quantized output
would exceed the work volume, run `bin/calibrate.sh` there with
`HALO_CALIBRATION_ONLY=1`. This writes the importance matrix and input
checksums and uses the 20 GiB work-volume reserve. Copy the verified matrix
job to the host that will write the quantized weights, then set
`HALO_IMATRIX_SOURCE_JOB` for the normal optimizer run. The reference shard
order, corpus bytes, and imatrix executable must have the same checksums on
both hosts. Local paths may differ.

The job stores input and binary hashes, immutable options, imatrix checksums,
solver state, and each output shard hash. Restart with the same inputs and job
directory to reuse verified stages. Keep receipts with the measured runtime
configuration. Publish a candidate only after validating GGUF structure,
memory admission, and the applicable redistribution terms. Promote it after
held-out quality and authenticated streaming qualification pass.

Keep the publisher's `source-receipt.json` and the converter's ordered reference
checksums. Generate `reference.sha256` with `sha256sum` from the directory that
contains the converted GGUFs, using their basenames in shard order. Bind the
source and converted weights before quantization.

```sh
python3 catalog/reference_receipt.py "$JOB/source-receipt.json" \
  "$JOB/reference.sha256" > "$JOB/conversion-receipt.json"
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" "$MODEL" \
  --nodes 1 --context 4096 --slots 4 \
  --conversion-receipt "$JOB/conversion-receipt.json"
```

The optimizer checks the publisher identity and shard lengths while planning.
For the locked MiniMax M3.1 Flash and Qwen3.8 Flash Next conversions, it
also checks GGUF header geometry. This covers the MiniMax NVFP4 expert
roster and present F32 scale vectors, and the Flash Next BF16 lookup
table and PLE bucket bounds. The header checks do not read weight values.
At execution the optimizer also matches exact shard hashes before
starting native calibration, using the existing input checksum pass.

## Automated tier quantization

Use the launcher to inspect a complete GGUF and plan native quantization for
the 110 GiB, 220 GiB and 440 GiB tiers. The defaults are one and two nodes.
Pass `--nodes 1,2,4` to include the four-node tier. The planner accounts for
attention KV, the tier reserves and the default embedding allocation. It
tries higher-bit native recipes first, with Q3 and Q2 available for tight
budgets.

For a measured deployment, select one tier and pass `--node-gib-list`
with the same head-first whole GiB values used in `NODE_GIB_LIST`.
The plan records the capacity and the per-node split after runtime reserves
and the default head-local embedding allocation. Final output must fit the
same budget with its actual GGUF-derived KV requirement.

```sh
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" "$MODEL" --plan-only
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" "$MODEL" \
  --nodes 2 --node-gib-list 95,95 --context 4096 --plan-only
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" "$MODEL" \
  --nodes 1 --context 4096 --slots 4 --corpus "$JOB/corpus.txt"
```

The launcher defaults to the checkpoint's context limit. For hybrid,
sliding-window, and MLA layouts outside the catalog's built-in formulas,
pass a backend-verified profile or explicit `kv_layout` using `--kv-layout`.
An explicit layout must match the selected context, slots and cache. For
Inkling 2 Mini the planner reads the loop and sliding-window geometry from
the GGUF. Each visit to a repeated layer keeps a separate KV allocation.
The measured four-slot, 4,096-token Q8_0 profile uses 697 MiB of attention
KV. The runtime reserve covers short-convolution state and compute buffers.
Enable `--lazy-table` after verifying native lazy placement on the target topology.
Plan-only mode can inspect a quantized control. Execution defaults to a
floating-point reference and requires a deliberate `--allow-requantize`
for mixed-native or prequantized inputs.

Use `--recipe Q4_K_S` or another supported recipe to select a specific
comparison arm. The planner still applies the selected tier's capacity
check. Give each arm its own work directory so its inputs, importance
matrix, and outputs remain independently verifiable.

Use `--target-gib` to run the native size solver. The planner checks the
target against the selected tier after reserving KV and embeddings, then
validates the total output size across all shards. Use `--rules-file`
with a solver target or a fixed recipe to apply per-tensor precision rules.
For fixed recipes, the initial size estimate uses the base recipe. Final
validation checks the actual tensors and byte counts.
Use `--native-dry-run` with a fixed recipe to size it with the same
`llama-quantize.bin` used for quantization. This reads the input inventory
without writing weights, includes the tensor rules and native type
substitutions, and uses the reported output lookup size for `--lazy-table`.
The report estimates tensor payload. Finalization still checks the full
GGUF files and KV budget.

```sh
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" qwen3-8-27b \
  --nodes 1 --context 4096 --slots 4 --target-gib 18 \
  --rules-file catalog/qwen3-8-27b.types --corpus "$JOB/corpus.txt"
```

For the pinned Flash Next backend at 4,096 tokens and four slots, the
catalog accounts for the dense trunk attention KV and the QSA index cache.
The appliance's runtime reserve also needs to cover the recurrent state,
compute buffers and backend allocations. A plan is an estimate until all
shards and the resulting GPU allocations have been measured together.

Recipe sizes are estimates. The launcher validates the output shards and
checks the resulting bytes against the tier budget before writing a candidate
manifest and `pipeline-receipt.json`. GPU loading, held-out evaluation and
publication use the existing qualification process.

A multi-tier optimizer run reuses the importance matrix when the input
shards, corpus, imatrix executable and placement options match. Each tier
retains its own matrix checksum, quantization state and output validation.

## Strix Halo comparisons

To rebuild the Gemma 4 31B IT control precision from the publisher
reference, use `--recipe Q4_K_S --rules-file
catalog/gemma-4-31b-control.types` and the existing Gemma importance
matrix. The fixed rules reproduce the incumbent's per-tensor formats
for the pinned 31B checkpoint. The rebuilt weights need their own
quality and ROCm measurements.

For Qwen3.8 27B, use `--recipe Q4_K_S --rules-file
catalog/qwen3-8-27b-gfx1151.types` as the fixed comparison to the 18 GiB
solver. It preserves Q8_0 for the Q/K/V and SSM tensors and uses Q5_K
for the attention output projections. Check the completed file against
the 18 GiB target.

For Inkling 2 Mini, compare the existing Q8_0 recipe with the mixed
expert rules in `catalog/inkling-2-mini-gfx1151.types`. It uses Q4_K for
the gate and up projections and IQ4_NL for the 1,152-wide down
projections. Use the same source, importance matrix, slots, and context
in both trials.

For MiniMax M3.1 Flash, the two-node comparison uses `--recipe Q3_K_M
--rules-file catalog/minimax-m3-1-flash-gfx1151.types --native-dry-run`. It keeps the
main attention, token embeddings, and output in Q8_0 and assigns IQ3_XXS
to the routed gate, up, and down weights. The quantizer preserves the input
types of the routers and indexers. The pinned native dry run sized the
stock tensor inventory at 158.21 GiB. Run a full importance matrix on
the verified publisher reference before quantizing and test placement
and quality before serving.

Set `HALO_IMATRIX_SOURCE_JOB` to a previous tier job to run a different
recipe with that job's completed importance matrix. Calibration verifies
the ordered reference, corpus, and imatrix executable checksums and records
the imported matrix in the new job's input receipt.

These recipes use quantization formats available in the pinned HIP
backend. Qualify each completed weight on gfx1151 at the requested
context and concurrency. Capture native layer placement, any compute
fallback, and host swap and OOM counters alongside the API and quality
results.
