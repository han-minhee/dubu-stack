# Dubu

<img src="docs/assets/dubu-icon.svg" alt="Dubu" width="84" height="84">

Pure-Rust AI inference, media gateway, and appliance stack for Unified Memory Architecture (UMA) devices (validated on AMD Strix Halo `gfx1151`, Apple Silicon, and Snapdragon X).

| Component | Entry point |
| --- | --- |
| Engine & CLI | [`dubu`](crates/dubu-cli/src/main.rs) (`info`, `run`, `bench`, `repack`, `quantize`, `eval`, `serve`, `media`, `ops`) |
| Appliance | [`dubu-appliance`](crates/dubu-appliance/src/bin/dubu-appliance.rs) & `dubu-deploy` (Pingap TLS + Axum gateway, LLM + ComfyUI media, UMA admission) |
| Media Gateway | [`dubu-media`](crates/dubu-media/src/lib.rs) (ComfyUI workflow dispatch, atomic job queue, VCN VA-API video muxing, model lock verification) |
| Operations | [`dubu-ops`](crates/dubu-ops/src/lib.rs) (Catalog & release verification, Heretic study prep) |

Read [Architecture](docs/architecture.md), [Deployment](docs/deployment.md), [Release](docs/release.md), and [Heretic Calibration](docs/heretic.md).

Run `bash scripts/check.sh` on Linux/macOS or `cargo test --locked` across the workspace crates to verify a checkout.
