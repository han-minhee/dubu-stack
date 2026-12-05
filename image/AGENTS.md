# dubu-image

Part of the `Dubu` stack focused on Unified Memory Architecture (UMA) devices (including `dubu-video` workloads, validated on AMD Strix Halo `gfx1151`). Use the installed shared rules from agent-rules. Run `agent-workflow start`
for applicable guidance and `python scripts/check.py image` from the monorepo root for source checks.

Read `README.md` and `docs/pipeline.md` before making changes. Keep model
weights, API keys, TLS private keys, private hostnames, and private host IPs
out of Git. Report unit tests, model verification, container builds, and
physical GPU smoke runs independently.
