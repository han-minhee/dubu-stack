#!/usr/bin/python3
"""Force the packaged ROCm backend and resource settings."""
import json
import os
from pathlib import Path
import sys

binary = "/opt/halo/bin/llama-server.bin"
args = sys.argv[1:]


def fail(message):
    raise SystemExit(f"halo-llm GPU wrapper: {message}")


if args in (["--version"], ["--help"], ["--list-devices"]):
    os.execv(binary, [binary, *args])

profiles = json.loads(Path("/run/halo/profiles.json").read_text())
if args.count("-m") != 1:
    fail("one verified local model is required")
path_index = args.index("-m") + 1
if path_index == len(args):
    fail("missing local model path")
path = str(Path(args[path_index]).resolve())
profile = profiles.get(path)
if profile is None:
    fail("model is outside the active catalog")

if "prompt_cache_ram_mib" in profile:
    budget = profile["prompt_cache_ram_mib"]
    if profile["kind"] != "generation" or type(budget) is not int or budget != 0:
        fail("prompt_cache_ram_mib must be the integer 0 on a generation profile")
    # The native parser normalizes underscores in long options.
    if any(arg.replace("_", "-").startswith(("-cram", "--cache-ram")) for arg in args):
        fail("upstream prompt cache RAM option conflicts with the locked profile")
    args.extend(["--cache-ram", "0"])

if args.count("--ctx-size") != 1:
    fail("expected one Lemonade context option")
args[args.index("--ctx-size") + 1] = str(profile["context"] * profile["slots"])
if "--parallel" in args:
    args[args.index("--parallel") + 1] = str(profile["slots"])
else:
    args.extend(["--parallel", str(profile["slots"])])
args.extend(["--host", "127.0.0.1", "--alias", profile["id"], "--fit", "off", "-ngl", "all", "-lm", "none",
             "-fa", "on", "-ctk", profile["cache"], "-ctv", profile["cache"], "--no-kv-unified"])
if profile.get("lazy_table"):
    args.extend(["--lazy-mode", "on"])
if profile["kind"] == "embedding":
    context = str(profile["context"])
    args.extend(["--batch-size", context, "--ubatch-size", context, "--pooling", "last", "--embd-normalize", "2"])
else:
    # The starter serving recipe reserves the request budget for answer tokens.
    gemma_default = "off" if profile["id"] == "gemma-4-31b" else "auto"
    args.extend(["--ubatch-size", "256", "--reasoning", profile.get("reasoning", gemma_default)])
    if "reasoning_budget_tokens" in profile:
        args.extend(["--reasoning-budget", str(profile["reasoning_budget_tokens"])])
devices = ["ROCm0"]
if profile["peers"]:
    devices.extend(f"RPC{i}" for i in range(len(profile["peers"])))
    args.extend(["--rpc", ",".join(profile["peers"]), "--split-mode", "layer",
                 "--tensor-split", ",".join(map(str, profile["split"]))])
# Discovery may omit unavailable devices. Require each expected GPU.
args.extend(["--device", ",".join(devices)])
for name in [name for name in os.environ if name.startswith("LLAMA_ARG_")]:
    os.environ.pop(name)
os.execv(binary, [binary, *args])
