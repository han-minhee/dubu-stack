# Contributing to Unsown LLM

Open a focused issue for changes to recipe formats, catalog or API behavior,
the build pipeline, or hardware support. In a pull request, include the
commands you ran and identify the source commit, catalog revision, and
image digest where relevant.

On a Linux amd64 development host, run the source and Compose checks in
[development](docs/development.md). For changes affecting an image, use
the exact-image smoke procedure in the [release runbook](docs/release.md).
Record source tests, emulation, authenticated API tests, physical ROCm
runs, and physical USB4 runs separately.

Keep weights, generated binaries, authentication material, raw host state
and private evidence outside Git. Include the upstream license and source
pin for any recipe contribution.
