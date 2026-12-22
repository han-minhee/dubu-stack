# Quickstart

Install Rust with `rustup` and clone Dubu, or use [the setup guide](setup.md). The checkout pins the Rust toolchain; see [the hardware matrix](engine/device-matrix.md) for backend flags.

## Build and run

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu init --pull
./target/release/dubu serve
```

`dubu init --pull` writes `dubu.toml` with hardware defaults and downloads `qwen3-0.6b` (`Qwen3-0.6B-Q8_0.gguf`). `dubu serve` runs in Router Mode on `127.0.0.1:13828` by default (`/v1` OpenAI/Anthropic API, `/admin/v1` loopback control, `/healthz`, `/readyz`, `/metrics`).

Pull any other GGUF from Hugging Face directly:

```sh
dubu pull unsloth/gemma-4-E4B-it-GGUF --quant IQ4_NL
dubu run -m gemma-4-e4b-it-iq4-nl -p "The capital of France is" -n 16
```

## Manual download

Download [Qwen3-0.6B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) and check its SHA-256 with `sha256sum`, `shasum -a 256`, or PowerShell `Get-FileHash`:

```text
9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
```

Build the CLI and pass the file path directly:

```sh
cargo build --locked --release -p dubu-cli
./target/release/dubu doctor
./target/release/dubu run -m /path/to/Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 8
```

On PowerShell, run `.\target\release\dubu.exe`. Run `dubu serve /path/to/Qwen3-0.6B-Q8_0.gguf` (binds `127.0.0.1:13828` by default), or see [the Linux appliance guide](deployment.md) for TLS, auth, and ComfyUI.
