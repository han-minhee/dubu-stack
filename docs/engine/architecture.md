# How it works

On systems with an integrated GPU, the CPU and GPU share the same system RAM. Dubu is built for that layout so models, runtime state, and the operating system fit comfortably in shared memory without unnecessary copies.

- **Memory-aware loading.** Dubu tracks model weights and context memory against available RAM so jobs stay within budget.
- **Integrated GPU execution.** Quantized GGUF weights are read directly by GPU kernels tailored for unified memory bandwidth.
- **Media coordination.** On a Linux server setup, text generation and ComfyUI image/video jobs can share the same machine while prioritizing active text requests.
- **Multi-machine scaling.** Connecting a second host over USB4 lets Dubu split larger models across both machines' memory.

See [NPU offload](npu.md) for optional NPU acceleration and the [benchmark guide](../../benchmarks/README.md) to test speed on your hardware.

## Packed experts

Run the format and GPU reference checks from the workspace root on a machine with a supported compute device.

```sh
cargo test --locked -p dubu-gguf --lib iq_expert_block_layouts_and_codes
cargo test --locked -p dubu-kernels --lib packed_frontier_experts_match_cpu
cargo test --locked -p dubu-kernels --lib ernie55_kernels_parity
cargo test --locked -p dubu-kernels --lib nemochonk
cargo test --locked -p dubu-models --lib -- inkling ernie55 nemochonk flash_next_grouped qwen4_mixed_moe host_spilled_moe
```

For single-token UProg24, stage active experts before selecting the block-sum path. Use `moe_forward_uprog24_q8_1_blocksum_indexed` with gate/up and down indices in the same routing slot order when staging compacts the projections independently. The shared-index entry point remains valid when both maps match.

Raw MXFP4 gate/up/down and Q5_K gate/up with Q6_K down use FP32 activations during decode. Quantizing these activations to Q8_1 can amplify errors across the two projections.

Inkling 2 Mini stores each expert’s Q5_K gate rows followed by its up rows. The packed path selects experts by biased sigmoid score, applies SiTu, and combines Q5_1 or Q8_0 down projections on the device. The final softcap masks the padded vocabulary before sampling.

Inkling 2 Small (48 flat layers, 384 routed experts, SiTU) supports TP=2 and PP=2 execution over USB4 RDMA and mixed-precision `.dubu` v2 presets (`inkling2-small-2node-hq`, `inkling2-small-2node-1m`). To preserve relative-position and gate accuracy across SWA and full attention layers, use `q8` or `f16` KV cache (`q4` is rejected for `Inkling2`).

ERNIE 5.5 Flash (`ernie5_5`, 43 layers: 37 HCA compressed-KV layers + 6 MLA-DSA lightning-indexer layers, 4-stream mHC, Latent SiTU MoE, and MultiMax logits) supports TP=2 and PP=2 execution with `ernie55-flash-2node-hq` `.dubu` v2 sharding (`DQ4` routed experts with `Q8_0` edge `ffn_down_exps`, `Q8_0` projections/indexer/shared experts, and `F32` norms/routers/VHA/APE/sinks) using `f16` KV cache.

Mistral 5 Nano (`nemochonk`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, 40 trunk layers + 1 MTP draft layer: 32 Gated Delta Product recurrent layers + 8 MQA+DSA indexer layers, 3-stream static hyper-connections, 4 dense FFN layers (`0, 1, 38, 39`), 8 attention-only layers (`2, 6, 11, 16, 21, 26, 31, 35`), and 28 latent shared+routed ungated ReLU^2+tanh-clamp MoE layers) runs native `MXFP4` 3D experts on GPU without host dequantization and supports `budget` `.dubu` quantization for `56gb` and `42gb` single-node budgets with `q8` KV cache (`178,257,920` B at 32K context).

Mistral 5 Flash (`nemochonk`, `mistralai/NemoChonk-Flash-422B-A24B-Preview`, 52 trunk layers: 40 GDP recurrent layers (`ssm_n_heads=40`, `ssm_decay_min=-20.0`) + 12 MQA+DSA indexer layers (`3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48`, 8 indexer heads × 128), 3-stream static hyper-connections, 4 dense FFN layers (`0, 1, 50, 51`, `22528`), 12 attention-only layers (`2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47`), and 36 latent MoE layers (`512` MXFP4 experts, `expert_hidden_dim=7168`, `latent=1536`, `top_k=10`, logit-space router bias)) uses split `MXFP4` GGUFs (`217.32 GiB`, `267,386,880` B `q8` KV at 32K context) and supports TP/PP `.dubu` sharding including head-repeated GDP `attn_k`/`attn_v`/`ssm_beta`, block-sliced `ssm_conv1d`, and vocab-sharded `token_embd`/`output`.

Qwen3.8 Flash Next uses the Qwen4 loader. Its routed projections keep IQ3_XXS gate and up blocks and IQ4_NL down blocks in GGML order. Grouped prefill shares decoded weights across up to eight tokens routed to the same expert. Dense IQ projections use the existing F16 upload path. Use [GGUF type conversions](../../crates/dubu-gguf/src/types.rs) for wire codes because internal dtype IDs differ.

These tests use synthetic weights. Validate real checkpoints separately with the [benchmark pipeline](benchmark-pipeline.md).

## File Format Conventions & `.dubu-cache` Retirement Plan

Dubu uses role-tagged filenames under `.dubu` for model/table payloads alongside four dedicated auxiliary extensions:

| Extension | Magic | Role & Filename Convention |
| --- | --- | --- |
| `.dubu` | `DUBU` *(reads `DBUS`)* | Primary weight & table format. Role is encoded directly in the filename: single-node weights use `model.dubu` or `<model>-<size>.dubu`; distributed rank shards use `rank<r>-of-<w>.dubu` or `<stem>.rank<r>-of-<w>.dubu`; offloaded Engram tables use `engram.dubu` or `<stem>.engram.dubu`. (`dubu-elastic` host-paged exports keep `.engram.mmap`.) |
| `.dubu-npu` | `DUBUNPU1` | Compiled NPU context cache (`<hash>.dubu-npu`). |
| `.dubu-log` | `DUBULGT1` | Evaluation reference logits snapshot (`dubu bench snapshot --kind logits`). |
| `.dubu-act` | `DUBUACT1` | Evaluation reference per-layer hidden-state snapshot (`dubu bench snapshot --kind acts`). |
| `.dubu-cache` | `DBUC` | Legacy pre-repacked SoA sidecar cache for GGUF loading (`<name>.gguf.dubu-cache`, `dubu models repack`). |

Native `.dubu` files store UMA-aligned Row-Quad / SoA planes directly and do not require `.dubu-cache`. `.dubu-cache` remains only for legacy GGUF fast-path loading (`use_cache: true`, `dubu models repack`).
