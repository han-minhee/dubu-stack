# Development

## Build and test

Build on Linux amd64 with Docker BuildKit (`ROCM_BUILDER` can override the base SDK image):

```sh
python3 -m unittest discover -s tests -p 'test_*.py' -v
shellcheck bin/*.sh appliance/*.sh
actionlint
HALO_IMAGE=halo-llm:check KFD_GID=109 RENDER_GID=109 \
  docker compose --profile head --profile worker config --quiet
docker buildx build --platform linux/amd64 --load --tag halo-llm:check .
```

Pinned runtime stack: signed ROCm 10.1.0 `gfx1151` packages, Lemonade `v2026.47.1`, `llama.cpp` `v1.1.0` (HIP Flash Attention + RDNA WMMA, `LLAMA_BUILD_UI=OFF`), and the `usb4-rdma` C RPC adapter.

## Attested OCI archives

The [direct-server experiment](direct-server.md) uses the transactional
USB4 RPC plugin from the pinned transport workspace. Qualify Linux emulation
separately from physical cabling and native inference.

Build an attested OCI archive and verify its source labels, SPDX SBOM, SLSA provenance, and restricted smoke behavior:

```sh
docker buildx build --platform linux/amd64 --provenance=mode=max --sbom=true \
  --label org.opencontainers.image.source=https://github.com/han-minhee/halo-llm \
  --label "org.opencontainers.image.revision=$SOURCE_COMMIT" \
  --output "type=oci,dest=$CANDIDATE_ARCHIVE" .

python3 bin/verify_oci_archive.py "$CANDIDATE_ARCHIVE" --source-commit "$SOURCE_COMMIT" > "$JOB/oci-verification.json"
```

## Benchmarking and qualification tools

- **API latency/throughput**: `bin/bench_api.py` measures TTFT, decode tok/s, concurrency, and stream completion (`--prompt-file`, `--warmup 1`, `--activation-timeout`, `--soak-minutes 60`). Capture `/proc/vmstat` and `usb4-rdma-ctl monitor --links` before/after timed runs.
- **Multi-profile matrix**:
  ```sh
  python3 bin/bench_matrix.py "$BASE_URL" "$KEY_FILE" "$JOB/matrix.json" \
    --profile standard --max-tokens 384 --model gemma-4-31b \
    --manifest "$MANIFEST" --image-digest "$IMAGE_DIGEST" \
    --source-commit "$SOURCE_COMMIT" --catalog-revision "$CATALOG_REVISION"
  ```
- **Matrix diff**: `python3 bin/compare_matrix.py "$BASELINE/matrix.json" "$CANDIDATE/matrix.json" > "$JOB/comparison.json"`
- **SDK routes check**: `python3 bin/check_sdk.py "$BASE_URL" "$KEY_FILE" [--embedding ID ... | --generation-only]`
- **Worker fault check**: `python3 bin/check_worker_recovery.py "$BASE_URL" "$KEY_FILE" -- docker stop "$TEST_WORKER"`

Collect a complete qualification receipt (covering `runs`, `soak`, `ethernet`, `sdk`, `catalog_manifest`, `catalog_matrix`, and `worker_interruption`) and verify promotion eligibility (`--require-catalog-matrix`, `--require-native-placement` with `LEMONADE_CI_MODE=1` loader logs):

```sh
python3 bin/collect_qualification.py INPUT.json > RECEIPT.json
python3 bin/verify_release.py RECEIPT.json --image-digest "$IMAGE_DIGEST" \
  --source-commit "$SOURCE_COMMIT" --catalog-revision "$CATALOG_REVISION"
bin/promote_candidate.sh v0.1.0 RECEIPT.json "$IMAGE_DIGEST" "$SOURCE_COMMIT" "$CATALOG_REVISION"
```
