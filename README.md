# cobble

An ultra-lightweight distributed LLM inference engine for heterogeneous edge
clusters, written in Rust. The long-term design pairs a unified `Backend`
trait over vendor runtimes (OpenVINO, QNN, Metal, Vulkan, ggml) with
asymmetric pipeline parallelism: model layers are partitioned non-uniformly
across nodes based on their compute/memory/network profile.

**Current status (Phase 2 milestone):** the layer split now crosses machines.
A stage can run in a worker process on another host, reached over QUIC with a
fingerprint-pinned TLS connection, and produces token-for-token identical
output to running it in-process. Phase 1's two real backends (candle CPU and
OpenVINO fed by runtime ONNX generation) are unchanged underneath. Validated
end-to-end on Qwen2.5-0.5B-Instruct Q4_K_M.

```
[stage 0: candle CPU]           [stage 1: any backend, any machine]
embed + layers 0..N     --->    layers N..M  (+ KV cache)
  ^                                   |
  +--- final norm + LM head <---------+
        ^                             |
        +---- QUIC (TensorData) ------+
```

Only hidden states cross the wire (896 x 4B = 3.5 KB/step for this model).
The stage owning the embedding and the LM head stays on the coordinator, so
logits (151936 x 4B = 600 KB/step) never leave it — keeping that invariant is
what makes remote stages cheap.

## Workspace layout

| Crate | Purpose |
|---|---|
| `cobble-core` | Framework-free core: `TensorData` interchange type, `Backend` trait, pure-Rust GGUF metadata reader, layer-split plan, pipeline scheduler, sampler |
| `cobble-backend-cpu` | candle backend (vendored quantized qwen2 model, refactored for per-span execution; optional dequant-f32 arbitration mode) |
| `cobble-backend-openvino` | OpenVINO backend: dequantizes a GGUF layer span to f32, emits an ONNX graph in memory (prost), compiles it via `read_model_from_buffer`, host-owned stateless KV cache |
| `cobble-net` | Wire protocol and transport: `TensorData` codec, control messages, QUIC with certificate-fingerprint pinning, join tickets (QR payloads). No ML dependencies — this half cross-compiles to Android/iOS |
| `cobble-node` | Node runtime: the worker service that hosts stages, and `RemoteBackend`, a `Backend` whose layers run on another machine |
| `cobble-cli` | `cobble` binary: download, tokenize, generate, per-stage timing, and `cobble serve` to run as a worker |

Design rule: candle/openvino types never cross a crate boundary. Backends
exchange only `TensorData` (shape + dtype + bytes) — the struct that becomes
the network wire format when stages move to separate machines in Phase 2.

## Setup

Rust 1.9x + `protoc` required. For the OpenVINO backend (sudo-free):

```bash
python3 -m venv ~/.venvs/openvino
~/.venvs/openvino/bin/pip install openvino
# build-time linking needs unversioned .so names:
cd ~/.venvs/openvino/lib/python3.12/site-packages/openvino/libs
for f in *.so.*; do ln -sf "$f" "${f%.*}"; done
```

Then `source env.sh` (sets `LD_LIBRARY_PATH` for openvino-rs's finder and
`HF_HOME`). To build without OpenVINO: `cargo build --no-default-features -p cobble-cli`.

## Run

```bash
source env.sh
# all-candle, single stage:
cargo run -p cobble-cli --release -- --prompt "Write a haiku about rivers."
# split pipeline, upper half on OpenVINO:
cargo run -p cobble-cli --release -- --prompt "Write a haiku about rivers." \
    --split 12 --stage2 openvino
```

To put the upper half of the model on another machine, start a worker there:

```bash
# on machine B:
cobble serve --listen 0.0.0.0:7777
# prints a join ticket:
#   cobble://join?v=1&h=192.168.1.20&p=7777&fp=<cert-sha256>&t=<token>&c=cobble

# on machine A, paste the ticket:
cobble --prompt "Write a haiku about rivers." --split 12 \
    --node 'cobble://join?v=1&h=192.168.1.20&p=7777&fp=...&t=...&c=cobble'
```

The ticket carries the address, the SHA-256 of the worker's self-signed
certificate, and a join token; the coordinator pins that fingerprint, so no CA
or OS trust store is involved. It is the same payload the desktop app will
render as a QR code for phones to scan.

Both machines need the GGUF at the same path for now — the worker resolves
`--model-path` on its own filesystem. Coordinator-streamed weight shards
(so a phone never downloads a full model) are the next step.

First run downloads Qwen2.5-0.5B-Instruct-GGUF (~400 MB). The timing report
prints per-stage prefill/decode wall time. On a Xeon Gold 6438N the OpenVINO
stage runs its 12 layers ~13x faster per decode step than the candle stage
(f32 GEMM + threading vs quantized single-thread kernels), roughly doubling
end-to-end tokens/s.

## Tests

```bash
cargo test --workspace                      # unit tests (OpenVINO smoke included)
source env.sh
export COBBLE_TEST_GGUF=$HOME/.cache/cobble-hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots/*/qwen2.5-0.5b-instruct-q4_k_m.gguf
cargo test --workspace --release -- --ignored   # real-model integration tests
```

Verification ladder (each step localizes a different failure class):

1. **ONNX plumbing** (`onnx_smoke`): in-memory protobuf -> OpenVINO compile ->
   infer, dynamic shapes, forced-f32 precision asserted (Sapphire Rapids
   otherwise silently selects bf16).
2. **Block parity** (`decoder_parity`): RMSNorm / RoPE / full layer / 2-layer
   KV decode vs an independent candle reference, random weights, `< 1e-4`.
3. **Real weights** (`real_weights_parity`): 12-layer span, OpenVINO vs candle
   dequant-f32, prefill + decode, `< 5e-3` across the stack.
4. **Scheduler** (`split_parity`): candle/candle split is bit-identical to
   single-stage.
5. **End-to-end** (`e2e_pipeline`): candle+OpenVINO split produces greedy
   tokens identical to candle+candle-dequant-f32 (same math, different
   engine) over 3 prompts x 32 tokens. Note: token-identity with the
   *all-quantized* baseline is not guaranteed — quantized kernels round
   differently and occasionally tip an argmax; the dequant-f32 baseline is
   the arbitration oracle.
6. **Wire codec** (`cobble-net`): `TensorData` round-trips for every dtype and
   rank, every truncation of a frame is rejected, join tickets survive
   escaping, and a mismatched certificate fingerprint fails the QUIC handshake.
7. **Remote stage** (`loopback`): a stub backend served over QUIC matches a
   local one tensor-for-tensor across embed / prefill / decode / reset, and
   worker-side errors surface as `BackendError` without killing the stream.
8. **Network parity** (`network_split_matches_in_process_split`): the M0 gate —
   a real-model split whose stage 1 runs in a worker over QUIC yields tokens
   bit-identical to the in-process split. Divergence here is a codec or
   stream-ordering bug, never arithmetic: the same candle kernels run in both.

## Roadmap

- **Phase 2** (done): QUIC activation transfer between nodes (`TensorData` as
  wire format), 2-node pipeline parallelism.
- **Phase 2.1**: mDNS node discovery, join-token redemption, and
  coordinator-streamed weight shards (a sub-GGUF carved from the tensor-info
  table, so a node only receives the layers it runs).
- **Phase 2.2**: Tauri desktop app (Linux/Windows/macOS) — discover nodes,
  show the join QR, drive workloads, live per-stage timings.
- **Phase 3**: Flutter mobile worker (Android/iOS) over `flutter_rust_bridge`;
  QNN/Vulkan and Metal ports; profiler-driven asymmetric layer partitioning.
- **Phase 4**: distributed radix prefix cache, structured decoding,
  OpenAI-compatible server.

## Notes

- `cobble-backend-cpu/src/model.rs` is vendored from candle-transformers
  0.11.0 (`quantized_qwen2.rs`, Apache-2.0/MIT) with span-execution
  modifications; candle versions are pinned exactly for this reason.
- The OpenVINO device string is `CPU` today; on machines with an Intel NPU the
  same backend targets it by switching the device (plus per-device precision
  policy) — the ONNX generation path is device-agnostic.
