# Architecture

Engine, LLM, and Image each own their build context, dependency metadata, and deployment settings. Dubu releases bind the component versions to one signed Git tag. `llama.cpp-uma` and `usb4-rdma` are external pinned dependencies.

- **Engine** owns model execution, weight layout, token and KV state, and distributed transport. CLI and HTTP adapters use its execution interfaces. Profiling and comparative evaluation belong to the benchmark package.
- **LLM** owns HTTP inference through the Rust appliance and the ROCm backend. The Python package contains model builds, catalog publication, qualification evidence, and release tools. Python and Rust share catalog validation fixtures.
- **Image** owns workflow translation, the media gateway, and the persistent job lifecycle. Its ComfyUI and Diffusers clients implement rendering. FFmpeg handles video transcoding.

The appliance writes the coordination status atomically. Image reads its `updated_at_ms` and `active_generation_requests` to enforce its existing bounded yield policy. The [version 1 fixture](../llm/tests/fixtures/coordination-v1.json) is checked by the Rust writer and the [Python reader](../tests/contracts/test_coordination.py).

Use separate build, authentication, GPU, and physical transport receipts. See [Dubu releases](../llm/docs/release.md) for promotion and artifact identity checks.
