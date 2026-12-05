# Dubu

AI inference for unified-memory devices. The stack includes a CubeCL inference engine, a ROCm LLM appliance, and an image and video gateway.

| Component | Entry point |
| --- | --- |
| Engine | `dubu` Rust CLI and engine |
| [LLM](llm/README.md) | `dubu-llm` tools and `dubu-deploy` |
| [Image](image/README.md) | `dubu-image` gateway and media tools |

Read the [architecture](docs/architecture.md) for code ownership and the [release procedure](llm/docs/release.md) for the shared signed tag.

Run `python scripts/check.py` to verify the checkout. Pass a component such as `llm` or `image` to run its isolated checks. Use `--native` on an approved Linux development host to add the locked Rust appliance checks.
