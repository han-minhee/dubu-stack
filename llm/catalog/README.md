# Publisher checkpoints and calibration recipes

`catalog/checkpoint-lock.json` pins upstream revisions, byte lengths, SHA-256 digests, and `llama.cpp` converter revisions for every catalog recipe. Keep large checkpoints and intermediate GGUFs outside Git.

## Supported recipes

| Profile ID | Target weight | `DUBU_QUANT_TYPE` | Notes |
| --- | ---: | --- | --- |
| `gemma-4-31b` | 18 GiB | `solver` / `Q4_K_S` | Default control (`gemma-4-31b-control.types`) or solver |
| `qwen3-8-27b` | 18 GiB | `solver` / `Q4_K_S` | `catalog/qwen3-8-27b.types` (or `-gfx1151.types` fixed comparison) |
| `inkling-2-mini` | 20 GiB | `Q8_0` | `catalog/inkling-2-mini.types` (or `-gfx1151.types` mixed expert rules) |
| `qwen3-8-flash-next` | 105 GiB | `IQ4_NL` | Two-node pooled calibration with `--lazy-table` |
| `qwen4-35b-a3b` | 36 GiB ceiling | `Q4_K_M` | One-node text candidate with Q4_K routed experts and a lazy Q4_0 n-gram table |
| `minimax-m3-1-flash` | Pool-sized | `Q3_K_M` with `IQ3_XXS` routed experts | Pooled calibration and native sizing with `catalog/minimax-m3-1-flash-gfx1151.types` |

Check upstream licenses before redistributing derivatives (notably Qwen Flash Next and MiniMax M3.1 Flash community licenses).

MiniMax builds use the pinned quantizer to size the protected tensor mix. To run
the same sizing check before starting a build, use the tools image with
`dubu-llm model plan minimax-m3-1-flash --tier 2 --reference "$REFERENCE" --kv-layout "$KV_LAYOUT" --native-dry-run`.

## 1. Stage and convert a source checkpoint

```sh
python3 catalog/checkpoint.py stage "$MODEL" "$JOB/source" > "$JOB/source-receipt.json"
python3 catalog/checkpoint.py verify "$MODEL" "$JOB/source"

python3 "$LLAMA_CPP/convert_hf_to_gguf.py" "$JOB/source" \
  --outtype bf16 --outfile "$JOB/reference.gguf"
python3 catalog/generate_calibration.py "$JOB/corpus.txt"
```

- Pass `--aria2 --rate-limit 12M --scratch /path/to/nvme` to `stage` for resumable capped downloads across volumes (keep 20 GiB free headroom).
- For large checkpoints (`qwen3-8-flash-next`, `minimax-m3-1-flash`), pass `--split-max-size 40G` to `convert_hf_to_gguf.py`. For packed NVFP4/MXFP8 MiniMax tensors, wrap conversion with `catalog/convert_spooled.py` (`260 GiB` disk scratch).

Generate a conversion receipt binding the source snapshot to the converted GGUFs:

```sh
(cd "$(dirname "$REFERENCE")" && sha256sum *.gguf > "$JOB/reference.sha256")
python3 catalog/reference_receipt.py "$JOB/source-receipt.json" \
  "$JOB/reference.sha256" > "$JOB/conversion-receipt.json"
```

## 2. Plan and quantize across tiers

`bin/optimize_model.sh` plans fit against the 110 / 220 / 440 GiB tier budgets (accounting for attention KV, runtime reserves, and default embeddings), generates or reuses an importance matrix, and validates final shard sizes and hashes.

```sh
# Dry-run capacity plan
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" "$MODEL" --plan-only

# Quantize for 1-node (or --nodes 1,2,4)
bash bin/optimize_model.sh "$REFERENCE" "$JOB/pipeline" "$MODEL" \
  --nodes 1 --context 4096 --slots 4 --corpus "$JOB/corpus.txt" \
  --conversion-receipt "$JOB/conversion-receipt.json"
```

### Common optimizer options

- `--node-gib-list 95,95`: Plan against explicit measured head-first node GTT budgets.
- `--recipe Q4_K_S` / `--target-gib 18`: Choose a fixed quantizer or invoke the native size solver.
- `--rules-file catalog/<model>.types`: Apply per-tensor precision rules.
- `--native-dry-run`: Run `llama-quantize` inventory sizing without writing weight shards.
- `--lazy-table` / `--kv-layout`: Configure lazy lookup-table placement and explicit hybrid KV geometry.
- `--allow-requantize`: Required when re-quantizing prequantized tensors.

## 3. Search for better recipes

To find per-tensor rules that beat unsloth and publisher GGUFs on size, KLD and gfx1151 speed, see [quantization search](../docs/quant-search.md). The search promotes its winner into `catalog/<model>-search.types` and the recipe.

### ERNIE 5.5 Flash Preview dense Q8_0

Use the converted ERNIE GGUF with BF16 dense weights and MXFP4 routed
experts. The trial puts selected attention and feed-forward projections
in Q8_0 and specifies a type for every tensor. Use F16 KV for serving
and run the [qualification checks](../docs/qualification.md) on the full model.
The verifier checks tokenizer metadata and compares sampled bytes from each
unchanged tensor.

```sh
python3 catalog/ernie_dense_q8.py "$REFERENCE" --rules "$JOB/ernie-dense-q8.types"
llama-quantize --pure --tensor-type-file "$JOB/ernie-dense-q8.types" \
  "$REFERENCE" "$JOB/ernie-dense-q8.gguf" Q8_0
python3 catalog/ernie_dense_q8.py "$REFERENCE" --verify "$JOB/ernie-dense-q8.gguf"
```

## 4. Manual calibration and imatrix reuse

For custom `bin/calibrate.sh` jobs or splitting calibration from CPU quantization:

```sh
export DUBU_SOURCE_RECEIPT="$JOB/source-receipt.json"
export DUBU_QUANT_BASENAME="$MODEL-dubu-v1"
export DUBU_QUANT_TYPE=solver
export DUBU_QUANT_RULES_FILE="$PWD/catalog/$MODEL.types"
bin/calibrate.sh "$REFERENCE" "$JOB/corpus.txt" "$TARGET_GIB" "$JOB/quant"
```

- **Two-node calibration**: Set `DUBU_CALIBRATION_MODE=usb4` (or `tcp`) with `RPC_PEERS` and `NODE_TENSOR_SPLIT`; add `DUBU_CALIBRATION_LAZY_TABLE=1` for Flash Next.
- **Imatrix handoff**: Run `DUBU_CALIBRATION_ONLY=1` on a GPU host, copy the verified imatrix directory to another host, and set `DUBU_IMATRIX_SOURCE_JOB` to skip re-calibration when reusing the same reference, corpus, and quantizer binary.
- **Memory-constrained tuning**: Use `DUBU_CALIBRATION_CTX_SIZE=512 DUBU_CALIBRATION_BATCH_SIZE=512 DUBU_CALIBRATION_UBATCH_SIZE=128 DUBU_CALIBRATION_FIT=off` and `DUBU_QUANT_THREADS=4` as needed.
