# dubu-llm

Part of the `Dubu` stack focused on Unified Memory Architecture (UMA) devices (validated on AMD Strix Halo and Gorgon Halo `gfx1151`). Use the installed shared rules from agent-rules. Run `agent-workflow start`
for applicable guidance and `python scripts/check.py llm` from the monorepo root for source checks.

Read `README.md`, `docs/development.md`, and `docs/release.md` before making
changes. Keep CUDA, Vulkan, SGLang and host kernel setup outside the appliance
runtime. Use the pinned `usb4-rdma` C ABI for direct transport. Report CI,
authenticated API, physical GPU and physical transport evidence independently.
Keep model files, credentials, private hostnames and private host state out of
Git.
