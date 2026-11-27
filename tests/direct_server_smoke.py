"""Exercise the native llama-server router over emulated USB4STREAM."""

from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from direct_server import DirectControl, write_presets


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def process(work, name, command, env=None):
    path = work / f"{name}.log"
    with path.open("wb") as log, subprocess.Popen(command, env=env, stdout=log, stderr=log) as child:
        try:
            yield child
        except BaseException:
            print(path.read_text(encoding="utf-8", errors="replace")[-24000:], file=sys.stderr)
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()


def wait_for(predicate, process):
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        try:
            if predicate():
                return
        except (OSError, RuntimeError, HTTPException):
            pass
        time.sleep(0.1)
    raise RuntimeError("a smoke process did not become ready")


def run(server, model, ctl, config):
    worker = server.with_name("ggml-rpc-server")
    with tempfile.TemporaryDirectory(prefix="halo-direct-") as tmp, ExitStack() as stack:
        work = Path(tmp)
        fabric = work / "links"
        fabric.mkdir()
        daemons = [stack.enter_context(process(work, f"node{rank}", [
            ctl, "serve", "--config", config, "--node", str(rank), "--socket", work / str(rank),
            "--backend", "emulated", "--emulated-dir", fabric,
        ])) for rank in (0, 1)]
        for rank, daemon in enumerate(daemons):
            wait_for(lambda: subprocess.run([ctl, "monitor", "--socket", work / str(rank)],
                                             capture_output=True).returncode == 0, daemon)
        rpc_port = free_port()
        worker_env = {**os.environ, "GGML_RPC_USB4": "1", "USB4_RDMA_SOCKET": str(work / "1"),
                      "HALO_RPC_ALLOWED_PEER": "127.0.0.1"}
        rpc = stack.enter_context(process(work, "worker", [
            worker, "--host", "127.0.0.1", "--port", str(rpc_port), "--device", "CPU",
        ], worker_env))
        wait_for(lambda: bool(subprocess.check_output(["ss", "-Hltn", f"sport = :{rpc_port}"]).strip()), rpc)

        baseline = {"context": 256, "slots": 1, "cache": "f16", "kind": "generation", "peers": [], "split": []}
        pooled = {**baseline, "id": "pooled", "peers": [f"127.0.0.1:{rpc_port}"], "split": [1]}
        local = {**baseline, "id": "local"}
        embed = {**baseline, "kind": "embedding", "id": "embed"}
        profiles = {}
        for profile in (pooled, local, embed):
            alias = work / f"{profile['id']}.gguf"
            alias.symlink_to(model.resolve())
            profiles[str(alias)] = profile
        preset = work / "models.ini"
        write_presets(preset, profiles)
        cpu = preset.read_text().replace("device = ROCm0,RPC0", "device = RPC0")
        cpu = cpu.replace("device = ROCm0", "device = none")
        preset.write_text(cpu)
        cache = work / "cache"
        cache.mkdir()
        port = free_port()
        env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
        env.update(GGML_RPC_USB4="1", USB4_RDMA_SOCKET=str(work / "0"), LLAMA_CACHE=str(cache))
        native = stack.enter_context(process(work, "router", [
            server, "--host", "127.0.0.1", "--port", str(port), "--models-preset", preset,
            "--models-max", "2", "--no-models-autoload",
        ], env))
        control = DirectControl({item["id"]: item for item in profiles.values()}, port)
        wait_for(control.inventory, native)
        control.load("pooled")
        control.load("embed")

        def request(path, **payload):
            with closing(HTTPConnection("127.0.0.1", port, timeout=45)) as conn:
                conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
                result = conn.getresponse()
                body = result.read()
            assert result.status == 200, (path, result.status, body)
            return body

        def stream(name):
            result = request("/v1/chat/completions", model=name, stream=True, max_tokens=4,
                             messages=[{"role": "user", "content": "Once upon a time"}])
            assert b"data: " in result and b"[DONE]" in result, result

        stream("pooled")
        legacy = json.loads(request("/v1/completions", model="pooled", prompt="Once upon a time", max_tokens=4))
        assert legacy["choices"][0]["text"]
        responses = request("/v1/responses", model="pooled", input="Once upon a time",
                            max_output_tokens=16, stream=True)
        assert b"response.completed" in responses
        messages = request("/v1/messages", model="pooled", max_tokens=4, stream=True,
                           messages=[{"role": "user", "content": "Once upon a time"}])
        assert b"message_stop" in messages
        vector = json.loads(request("/v1/embeddings", model="embed", input="A small test."))
        assert vector["data"][0]["embedding"]
        assert control.switch("pooled", "local") == "local"
        assert control.inventory()["embed"]["value"] == "loaded"
        stream("local")
        assert control.switch("local", "pooled") == "pooled"
        stream("pooled")

        def counters(rank):
            return json.loads(subprocess.check_output([ctl, "monitor", "--socket", work / str(rank), "--links"]))
        first, second = counters(0), counters(1)
        assert first["submitted_payload_bytes"] == second["received_payload_bytes"] > 0
        assert first["received_payload_bytes"] == second["submitted_payload_bytes"] > 0
        print(json.dumps({"direct_llama_server": "passed", "generation_switches": 2, "embedding": "passed",
                          "generation_routes": 4, "emulated_usb4_tx_bytes": first["submitted_payload_bytes"],
                          "emulated_usb4_rx_bytes": first["received_payload_bytes"]}))


if __name__ == "__main__":
    run(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
