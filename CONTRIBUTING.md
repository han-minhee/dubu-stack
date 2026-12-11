# Contributing to DUBU

Open a focused issue or pull request. Include the command you ran, the result you expected, and the result you saw. For runtime and performance reports, include the source commit, hardware, backend, and model hash.

Run `bash scripts/check.sh` before submitting. For container changes, follow the [release checks](docs/release.md). Report source checks, emulation, and physical GPU or USB4 runs as separate evidence. Record shared research notes, benchmark tables, and sprint worklogs in Linear under **DUBU — Engineering Knowledge Base** (`Research/`, `Benchmarks/`, `Worklogs/` in project `P-MIN-1`).

Write documentation for a task a reader can do. Start with the result or command. Use one claim per sentence, give measured claims a source, and keep the explanation where the code or process is maintained.

Keep weights, generated binaries, credentials, and private deployment details out of Git. For security reports, see [Security](SECURITY.md).
