# Inference on shared memory

The CPU and GPU draw from the same RAM on a UMA machine. A model's weights, working buffers, and KV cache have to fit alongside the operating system and any other jobs. Dubu's appliance checks available memory before it admits work. The engine's [memory budget](../../crates/dubu-core/src/memory.rs) tracks those allocations separately.

Text decode reads model weights repeatedly. For supported formats such as `Q4_K`, Dubu [repacks the weights](../../crates/dubu-core/src/repack.rs) into separate streams of packed values and scales. Its [GPU kernels](../../crates/dubu-kernels/src/lib.rs) can read contiguous groups of values. A paged [KV cache](../../crates/dubu-kv/src/lib.rs) stores attention state as the context grows.

Text and media jobs can compete for the same RAM and GPU. The Linux appliance runs the text engine and forwards image and video jobs to ComfyUI. Its [admission and media configuration](../../crates/dubu-appliance/src/bin/dubu-appliance.rs) can make media jobs yield while text generation is active.

A second machine adds a separate memory budget. Dubu can assign part of the model to each host and pass activations between them. With USB4, each rank connects to the local `usb4-rdma` daemon and the daemons move the data over the cable. [Two hosts over USB4](../usb4.md)

These choices target shared-memory machines. See [NPU Offloading on UMA](npu.md) for heterogeneous speculative drafting and prefill offload, and use the [benchmark guide](../../benchmarks/README.md) to compare their effect on a specific model and GPU.

## Packed experts

Run the format and GPU reference checks from the workspace root on a machine with a supported compute device.

```sh
cargo test --locked -p dubu-gguf --lib iq_expert_block_layouts_and_codes
cargo test --locked -p dubu-kernels --lib packed_frontier_experts_match_cpu
cargo test --locked -p dubu-kernels --lib ernie55_kernels_parity
cargo test --locked -p dubu-kernels --lib nemochonk
cargo test --locked -p dubu-models --lib -- inkling ernie55 nemochonk flash_next_grouped qwen4_mixed_moe
```

Inkling 2 Mini stores each expert’s Q5_K gate rows followed by its up rows. The packed path selects experts by biased sigmoid score, applies SiTu, and combines Q5_1 or Q8_0 down projections on the device. The final softcap masks the padded vocabulary before sampling.

Inkling 2 Small (48 flat layers, 384 routed experts, SiTU) supports TP=2 and PP=2 execution over USB4 RDMA and mixed-precision `.dubu-shard` v2 presets (`inkling2-small-2node-hq`, `inkling2-small-2node-1m`). To preserve relative-position and gate accuracy across SWA and full attention layers, use `Q8_0` or `F16` KV cache (`Q4H` is rejected for `Inkling2`).

ERNIE 5.5 Flash (`ernie5_5`, 43 layers: 37 HCA compressed-KV layers + 6 MLA-DSA lightning-indexer layers, 4-stream mHC, Latent SiTU MoE, and MultiMax logits) supports TP=2 and PP=2 execution with `ernie55-flash-2node-hq` `.dubu-shard` v2 sharding (`U_PROG24` routed experts with `Q8_0` edge `ffn_down_exps`, `Q8_0` projections/indexer/shared experts, and `F32` norms/routers/VHA/APE/sinks) using `F16` KV cache.

Mistral 5 Nano (`nemochonk`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, 40 trunk layers + 1 MTP draft layer: 32 Gated Delta Product recurrent layers + 8 MQA+DSA indexer layers, 3-stream static hyper-connections, 4 dense FFN layers (`0, 1, 38, 39`), 8 attention-only layers (`2, 6, 11, 16, 21, 26, 31, 35`), and 28 latent shared+routed ungated ReLU^2+tanh-clamp MoE layers) runs native `MXFP4` 3D experts on GPU without host dequantization and supports `budget` `.dubu-shard` quantization for `56gb` and `42gb` single-node budgets with `Q8_0` KV cache (`178,257,920` B at 32K context).

Qwen3.8 Flash Next uses the Qwen4 loader. Its routed projections keep IQ3_XXS gate and up blocks and IQ4_NL down blocks in GGML order. Grouped prefill shares decoded weights across up to eight tokens routed to the same expert. Dense IQ projections use the existing F16 upload path. Use [GGUF type conversions](../../crates/dubu-gguf/src/types.rs) for wire codes because internal dtype IDs differ.

These tests use synthetic weights. Validate real checkpoints separately with the [benchmark pipeline](benchmark-pipeline.md).
