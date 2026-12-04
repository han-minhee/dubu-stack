# ROCm 10.2.0 and Unified-Memory Qualification Runbook

This runbook translates the gfx1151 v1 architecture gates into concrete verification steps across `unsown-llm`, `unsown-image`, and `usb4-rdma`. Record build checks, container smoke checks, physical GPU runs, and physical transport runs separately.

## Toolchain Pin and Instant Rollback

- Default `Dockerfile` build pins `ROCM_SERIES=10.2` and `ROCM_VERSION=10.2.0-2` (`amdrocm10.2-gfx1151` + `amdrocm-core-dev10.2-gfx1151`), compiling `llama.cpp-unsown` strictly for `-DGPU_TARGETS=gfx1151` with `-DGGML_HIP_NO_VMM=ON` and `-DGGML_HIP_MMQ_MFMA=ON`.
- Keep the prior `ROCm 10.1.0` OCI image on disk for `<30s` rollback, or rebuild with:

```sh
docker buildx build --platform linux/amd64 --target runtime \
  --build-arg ROCM_SERIES=10.1 --build-arg ROCM_VERSION=10.1.0-3 \
  -t unsown-llm:rocm10.1 .
```

## Co-Location Admission and Coordination

- `unsown-appliance` enforces unified-memory and thermal admission on generation requests (`UNSOWN_OS_RESERVE_GIB=16`, `UNSOWN_MAX_JUNCTION_C=95`) using `/proc/meminfo`, `mem_info_gtt_used`, and `amdgpu` hwmon temperature sensors.
- `UNSOWN_STARTUP_SMOKE=1` (default) executes a short non-streaming GPU generation check against the default model before launching Pingap.
- Set `UNSOWN_COORDINATION_FILE` (for example `/run/unsown-shared/llm-coord.json` mounted read-write on `unsown-llm` and read-only on `unsown-image`) so co-located `unsown-image` / `unsown-video` workers yield between denoising steps when interactive LLM generation is active.
- Models requiring shared slot KV can opt in per catalog entry with `"kv_unified": true` (`kv-unified = true` in the generated preset).

## Experiment Matrix (Post-Build Hardware Gates)

1. **Experiment 1 (ROCm 10.2 vs 10.1 & GTT Policy)**: Run a 30-minute soak verifying 0 memory-aperture faults (`#10097`), `>=0.99x` `llama-bench` parity via `python3 bin/bench_gfx1151.py`, `>=1.05x` ComfyUI `--use-pytorch-cross-attention` with `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` (overridable via `UNSOWN_IMAGE_ATTENTION_FLAG`) throughput, and valid `energy_joules` / `peak_junction_c` telemetry.
2. **Experiment 2 (Language Saturation & Kernel Ablation)**: Run `unsown-llm evidence bench-matrix` across `C=1, 2, 4, 8` and `bin/bench_gfx1151.py` ablations; keep `llama.cpp-unsown` HIP as default unless `vLLM 0.32.0` is provisioned for dedicated `C>=4` / batched-embedding profiles.
3. **Experiment 3 (Image Parity & Wan 2.2 TI2V-5B Video)**: Qualify `unsown-image` on ROCm 10.2.0 (`--use-pytorch-cross-attention` + `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, overridable via `UNSOWN_IMAGE_ATTENTION_FLAG`) and `/v1/media/jobs` (`wan2.2-ti2v-5b`, `1280x704`, 121 frames at 24 fps, FFmpeg `hevc_vaapi`, VMAF `>=93`, 0 swap).
4. **Experiment 4 (Mixed-Load Co-Location)**: Run concurrent LLM + media bursts with `UNSOWN_COORDINATION_FILE` shared; promote media to a dedicated node if LLM `p99` TPOT exceeds `1.60x` isolated baseline.
5. **Experiment 5 (USB4 Pooling Gate)**: Keep `UNSOWN_RPC_TRANSPORT=local` by default; enable `usb4` only after `usb4-rdma` achieves `>=30 Gb/s` bonded goodput, `0` stalls `>1 ms`, and `>=1.50x` `B=1` scaling on models exceeding single-node usable capacity.
