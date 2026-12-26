# Contributing to DUBU

## Pull requests & issues

Open a focused issue or pull request. Include the command you ran, the expected result, and the actual result. For runtime and performance reports, include the source commit, hardware, backend, and model hash.

## Verification

- Run `cargo xtask check` before submitting.
- For container changes, follow the [release checks](docs/release.md).
- Report source checks, emulation, and physical GPU or USB4 runs separately.

## Documentation style

Write documentation for a task a reader can do. Start with the result or command. Keep one claim per sentence, give measured claims a source, and keep explanations next to the code or workflow that owns them.

## Boundaries

Keep model weights, generated binaries, credentials, and private deployment details out of Git. For security reports, see [Security](SECURITY.md).
