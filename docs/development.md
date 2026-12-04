# Development

Use Linux amd64, Rust 1.100.0, Python 3.12+, and Docker BuildKit.

```sh
cargo fmt --manifest-path appliance/Cargo.toml --check
cargo +1.100.0 clippy --manifest-path appliance/Cargo.toml --locked --all-targets -- -D warnings
cargo +1.100.0 test --manifest-path appliance/Cargo.toml --locked
python3 -m unittest discover -s tests -p 'test_*.py'
shellcheck -x bin/*.sh appliance/*.sh tests/*.sh
actionlint
docker buildx build --target runtime --platform linux/amd64 --load -t unsown-llm:check .
bash tests/image_smoke.sh unsown-llm:check
bash tests/transport_smoke.sh
```

The runtime ships the Rust controller, Pingap, pinned ROCm, and `llama.cpp-unsown`. The backend source pin follows [han-minhee/llama.cpp-unsown](https://github.com/han-minhee/llama.cpp-unsown). The tools image supplies the Python wheel, converter, and native quantization tools. Report restricted image smoke, authenticated API, physical GPU, and physical transport evidence separately.

Use `unsown-llm evidence bench-matrix` and `compare-matrix` for matched serving runs. Use `check-sdk` for authenticated route coverage and `check-worker-recovery` for the fault test. See [Qualification](qualification.md) for release gates.
