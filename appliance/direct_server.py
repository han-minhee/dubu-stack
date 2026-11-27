"""Control the pinned llama-server router with an explicit model inventory."""

from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
import os
import subprocess
import time


BINARY = "/opt/halo/bin/llama-server.bin"
# Same bound as router.MODEL_LOAD_TIMEOUT_SECONDS; router imports this module.
LOAD_TIMEOUT_SECONDS = 960


def write_presets(path, profiles):
    lines = []
    for artifact, profile in profiles.items():
        if any(char in artifact for char in "\r\n;#"):
            raise ValueError("model path cannot be represented safely in a llama.cpp preset")
        settings = {
            "model": artifact,
            "ctx-size": profile["context"] * profile["slots"],
            "parallel": profile["slots"],
            "fit": "off",
            "gpu-layers": "all",
            "load-mode": "none",
            "flash-attn": "on",
            "cache-type-k": profile["cache"],
            "cache-type-v": profile["cache"],
            "kv-unified": "false",
        }
        devices = ["ROCm0"]
        if profile["peers"]:
            settings.update(rpc=",".join(profile["peers"]), **{
                "split-mode": "layer", "tensor-split": ",".join(map(str, profile["split"])),
            })
            devices.extend(f"RPC{index}" for index in range(len(profile["peers"])))
        settings["device"] = ",".join(devices)
        if profile.get("lazy_table"):
            settings["lazy-mode"] = "on"
        # Match the Lemonade path's per-profile options in gpu-wrapper.py.
        if "prompt_cache_ram_mib" in profile:
            budget = profile["prompt_cache_ram_mib"]
            if profile["kind"] != "generation" or type(budget) is not int or budget != 0:
                raise ValueError("prompt_cache_ram_mib must be the integer 0 on a generation profile")
            settings["cache-ram"] = 0
        if profile["kind"] == "embedding":
            settings.update(embeddings="true", pooling="last", **{
                "batch-size": profile["context"], "ubatch-size": profile["context"], "embd-normalize": 2,
            })
        else:
            default = "off" if profile["id"] == "gemma-4-31b" else "auto"
            settings.update(reasoning=profile.get("reasoning", default), **{"ubatch-size": 256})
            if "reasoning_budget_tokens" in profile:
                settings["reasoning-budget"] = profile["reasoning_budget_tokens"]
        lines += [f"[{profile['id']}]", *(f"{key} = {value}" for key, value in settings.items()), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def start(directory, profiles, embedding_count, port):
    cache = directory / "llama-direct-cache"
    cache.mkdir(mode=0o700)
    presets = directory / "llama-models.ini"
    write_presets(presets, profiles)
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_ARG_")}
    env["LLAMA_CACHE"] = str(cache)
    return subprocess.Popen([BINARY, "--host", "127.0.0.1", "--port", str(port), "--models-preset", str(presets),
                             "--models-max", str(1 + embedding_count), "--no-models-autoload",
                             "--models-memory-margin", "0"], env=env, start_new_session=True)


class DirectControl:
    def __init__(self, models, port):
        self.models = {name for name, profile in models.items() if profile["kind"] == "generation"}
        self.admitted = set(models)
        self.port = port

    def request(self, route, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=15)) as connection:
            connection.request("GET" if payload is None else "POST", route, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            content = response.read(1_048_577)
        if response.status != 200 or len(content) > 1_048_576:
            raise RuntimeError(f"llama-server control operation {route} returned HTTP {response.status}")
        return json.loads(content)

    def inventory(self):
        try:
            items = self.request("/models")["data"]
            states = {item["id"]: item["status"] for item in items}
            if any(status["value"] not in ("unloaded", "loading", "loaded", "sleeping") for status in states.values()):
                raise ValueError("llama-server returned an unknown model state")
        except (KeyError, TypeError) as exc:
            raise ValueError("llama-server returned a malformed model inventory") from exc
        if len(states) != len(items) or set(states) != self.admitted:
            raise ValueError("llama-server inventory differs from the admitted catalog")
        return states

    def wait(self, model, state, timeout):
        deadline = time.monotonic() + timeout
        while True:
            status = self.inventory()[model]
            if status["value"] == state:
                return
            if (state == "loaded" and status.get("failed")) or time.monotonic() >= deadline:
                raise RuntimeError(f"llama-server did not make {model} {state}")
            time.sleep(0.25)

    def load(self, model):
        if self.request("/models/load", {"model": model}).get("success") is not True:
            raise RuntimeError(f"llama-server rejected the load for {model}")
        self.wait(model, "loaded", LOAD_TIMEOUT_SECONDS)

    def unload(self, model):
        if self.inventory()[model]["value"] == "unloaded":
            return
        if self.request("/models/unload", {"model": model}).get("success") is not True:
            raise RuntimeError(f"llama-server rejected the unload for {model}")
        self.wait(model, "unloaded", 45)

    def switch(self, previous, target):
        states = self.inventory()
        resident = {model for model in self.models if states[model]["value"] != "unloaded"}
        if resident - {previous}:
            raise RuntimeError("llama-server has an unexpected resident generation model")
        if previous in resident:
            self.unload(previous)
        try:
            self.load(target)
        except (OSError, RuntimeError, ValueError, HTTPException):
            self.unload(target)
            if previous is not None:
                self.load(previous)
            return previous
        return target
