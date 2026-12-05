# Run a model locally

Install Rust with `rustup` and clone Dubu. The checkout pins the toolchain. Start with the [platform guide](engine/targets.md) if you need a specific GPU backend.

Download [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf). Check the SHA-256 with `sha256sum`, `shasum -a 256`, or PowerShell's `Get-FileHash`.

```text
9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
```

From the checkout, build the CLI and confirm the adapter shown by `info`.

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu info
./target/release/dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8
```

In PowerShell, use `.\target\release\dubu.exe` and the path to your local model. You should see generated text followed by model load, prefill, and decode timings.

To try the local HTTP API, run `dubu serve -m /path/to/Qwen3-0.6B-Q8_0.gguf` and request `http://127.0.0.1:8080/v1/models`. Use the [appliance](deployment.md) when you need authentication or ComfyUI.
