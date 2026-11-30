"""Execute queued trials on one node (or one pooled node group)."""

from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading
import time

from ..common import identity, read_json, require
from . import evaluate
from .queue import LEASE_SECONDS, Queue
from .taxonomy import shards


def state(store):
    return read_json(Path(store) / "state.json")


def chunks_for(spec, fidelity):
    evaluation = spec["eval"]
    return {"screen": evaluation["screen_chunks"], "mid": evaluation.get("mid_chunks", 0),
            "full": evaluation["full_chunks"]}[fidelity]


def kld_base_path(store, corpus, ctx=None):
    name = f"{corpus}.kld" if ctx is None else f"{corpus}-c{ctx}.kld"
    return Path(store) / "artifacts" / "kld-base" / name


def evaluation_corpora(st, fidelity):
    if fidelity == "full" and st.get("holdout_corpora"):
        return st["holdout_corpora"]
    return st["eval_corpora"]


def kld_bases(store, st, ctx=None, *, fidelity="screen"):
    return {corpus: kld_base_path(store, corpus, ctx) for corpus in evaluation_corpora(st, fidelity)}


def run_kld_base(runner, store, st, trial):
    corpus = trial["payload"]["corpus"]
    ctx = trial["payload"].get("ctx")
    output = kld_base_path(store, corpus, ctx)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    evaluation = st["spec"]["eval"]
    holdout_corpora = st.get("holdout_corpora", {})
    chunks = evaluation["full_chunks"]
    manifest = holdout_corpora[corpus] if corpus in holdout_corpora else st["eval_corpora"][corpus]
    if corpus in holdout_corpora:
        require(identity(Path(manifest["path"])) == {key: manifest[key] for key in ("bytes", "sha256")},
                f"holdout corpus {corpus} changed after initialization")
    if ctx is not None:
        chunks = evaluation["long_ctx"]["chunks"]
    elif holdout_corpora and corpus not in holdout_corpora:
        chunks = max(evaluation["screen_chunks"], evaluation.get("mid_chunks", 0))
    elif chunks and not holdout_corpora:
        chunks = max(chunks, evaluation["screen_chunks"], evaluation.get("mid_chunks", 0))
    # Previous stores could have built their reference logits with explicit worker KV options.
    cache_args = evaluate.cache_options(st.get("quality_cache"))
    scoring = st.get("scoring_reference")
    runner.kld_base(scoring["path"] if scoring else st["reference"], manifest["path"], ctx or evaluation["ctx"], partial,
                    Path(store) / "trials" / trial["id"] / "kld-base.log",
                    extra=cache_args, chunks=chunks)
    os.replace(partial, output)
    return {"schema": 1, "corpus": corpus, "logits": str(output), "bytes": output.stat().st_size}


def source_path(st, source):
    """The GGUF a trial quantizes from (the primary input unless a source is named)."""
    if source is None or source == "bf16":
        return Path(st["reference"])
    return Path(st["sources"][source]["path"])


def imatrix_path(store, calibration, source=None):
    key = calibration if source in (None, "bf16") else f"{source}--{calibration}"
    return Path(store) / "artifacts" / "imatrix" / f"{key}.imatrix"


def run_imatrix(runner, store, st, trial):
    calibration = trial["payload"]["calibration"]
    source = trial["payload"].get("source")
    output = imatrix_path(store, calibration, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    corpus = st["calibration_corpora"][calibration]
    partial = output.with_suffix(".partial")
    scoring = st.get("scoring_reference") if source in (None, "bf16") and st["spec"].get(
        "calibrate_on_scoring_reference") else None
    reference = scoring["path"] if scoring else source_path(st, source)
    # Fully offloaded, at the calibration's own context and exact token budget.
    command = ["llama-imatrix.bin", "-m", reference, "-f", corpus["path"], "-o", partial,
               "-c", str(corpus["ctx"]), "--chunks", str(corpus["chunks"]), *runner.gpu_args]
    runner.execute(command, Path(store) / "trials" / trial["id"] / "imatrix.log")
    os.replace(partial, output)
    return {"schema": 1, "calibration": calibration, "source": source or "bf16", "imatrix": str(output),
            **({"calibration_reference": scoring["id"]} if scoring else {}),
            **identity(output)}


def evaluate_trial(runner, store, st, trial, model, label):
    payload = trial["payload"]
    evaluation = st["spec"]["eval"]
    fidelity = payload["fidelity"]
    long = None
    if fidelity == "full" and evaluation.get("long_ctx"):
        long = {**evaluation["long_ctx"], "bases": kld_bases(store, st, evaluation["long_ctx"]["ctx"], fidelity=fidelity)}
    return evaluate.evaluate(runner, model, kld_bases(store, st, fidelity=fidelity),
                             chunks=chunks_for(st["spec"], fidelity),
                             speed=evaluation["speed"], cache=st["cache"], ctx=evaluation["ctx"], long=long,
                             quality_cache=st.get("quality_cache"),
                             directory=Path(store) / "trials" / trial["id"], with_speed=payload["speed"], label=label)


def run_reference(runner, store, st, trial):
    ref = st["references"][trial["payload"]["reference"]]
    receipt = evaluate_trial(runner, store, st, trial, Path(ref["path"]), trial["payload"]["reference"])
    return {**receipt, "reference": trial["payload"]["reference"], "kind": ref["kind"]}


def quantize_to(runner, store, st, payload, directory):
    """Quantize one recipe into ``directory``; returns (first shard, rules file)."""
    directory.mkdir(parents=True, exist_ok=True)
    rules = directory / "rules.types"
    rules.write_text(payload["rules"], encoding="utf-8", newline="\n")
    imatrix = imatrix_path(store, payload["calibration"], payload.get("source"))
    model_in = source_path(st, payload.get("source"))
    count = len(shards(model_in))
    command = ["llama-quantize.bin", "--imatrix", imatrix, "--tensor-type-file", rules]
    if st["spec"].get("allow_requantize"):
        command.append("--allow-requantize")
    if count > 1:
        # Split outputs take a stem and are named <stem>-0000N-of-0000M.gguf, as in calibrate.sh.
        command.append("--keep-split")
        output, first = directory / "model", directory / f"model-00001-of-{count:05d}.gguf"
    else:
        output = first = directory / "model.gguf"
    command += [model_in, output, payload["base"].upper(), str(st.get("threads", os.cpu_count() or 8))]
    runner.execute(command, directory / "quantize.log")
    return first, rules


def quantized_path(store, tid):
    return Path(store) / "artifacts" / "gguf" / tid


def run_quantize(runner, store, st, trial):
    """CPU-only step: write a candidate GGUF to the store for a GPU node to score."""
    directory = quantized_path(store, trial["id"])
    first, rules = quantize_to(runner, store, st, trial["payload"], directory)
    return {"schema": 1, "model": str(first), "bytes": evaluate.model_bytes(first),
            "rules_sha256": identity(rules)["sha256"]}


def run_candidate(runner, store, st, trial):
    payload = trial["payload"]
    directory = Path(store) / "trials" / trial["id"]
    directory.mkdir(parents=True, exist_ok=True)
    prepared = trial.get("meta", {}).get("quantize")
    first = None
    if prepared:
        candidate = quantized_path(store, prepared)
        found = sorted(candidate.glob("model*.gguf"))
        if found and all(path.is_file() for path in shards(found[0])):
            first = found[0]
            rules = candidate / "rules.types"
        elif trial["meta"].get("split_quantize"):
            raise ValueError(f"CPU trial {prepared} has no complete GGUF")
    if first is None:
        # Older stores could share a CPU artifact across multiple scoring trials.
        first, rules = quantize_to(runner, store, st, payload, directory)
    rules_sha256 = identity(rules)["sha256"]
    receipt = evaluate_trial(runner, store, st, trial, first, trial["id"])
    return {**receipt, "assignment": payload.get("assignment"), "base": payload["base"],
            "calibration": payload["calibration"], "source": payload.get("source", "bf16"),
            "origin": trial.get("meta", {}).get("origin"),
            "fidelity": payload["fidelity"], "rules_sha256": rules_sha256}


HANDLERS = {"kld-base": run_kld_base, "imatrix": run_imatrix, "reference": run_reference, "candidate": run_candidate,
            "quantize": run_quantize}
# Native tools each capability uses; a CPU-only node needs only the quantizer.
CAPABILITY_TOOLS = {"cpu": ("llama-quantize.bin",), "gpu": evaluate.TOOLS}


def heartbeat(queue, trial, owner, stop):
    while not stop.wait(LEASE_SECONDS / 5):
        queue.touch(trial["id"], owner, trial["claim_token"])


@contextmanager
def node_lock(path, exclusive):
    """Speed measurements hold the node exclusively; other trials share it."""
    if not path:
        yield
        return
    import fcntl
    with open(path, "a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def parse_capabilities(value):
    capabilities = tuple(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))
    require(capabilities and set(capabilities) <= set(CAPABILITY_TOOLS),
            f"capabilities must be drawn from {', '.join(CAPABILITY_TOOLS)}")
    return capabilities


def check_tools(st, capabilities):
    names = sorted({name for capability in capabilities for name in CAPABILITY_TOOLS[capability]})
    observed = evaluate.tool_identity(names)
    require(all(st["tools"].get(name) == digest for name, digest in observed.items()),
            "this node's native tools differ from the search's pinned tools")


def claim_next(stores, nodes, owner, capabilities):
    """Claim from stores in priority order (the order given on the command line)."""
    for store, queue, st in stores:
        trial = queue.claim(nodes=nodes, owner=owner, capabilities=capabilities)
        if trial is not None:
            return store, queue, st, trial
    return None


def work(args):
    require(sys.platform == "linux", "trials run on Linux nodes with the pinned ROCm tools")
    capabilities = parse_capabilities(getattr(args, "capabilities", "gpu,cpu"))
    store_args = args.store if isinstance(args.store, list) else [args.store]
    stores = []
    for path in store_args:
        store = path.resolve(strict=True)
        st = state(store)
        check_tools(st, capabilities)
        stores.append((store, Queue(store), st))
    runner = evaluate.Runner(gpu_args=shlex.split(args.gpu_args), timeout=args.timeout)
    owner = f"{socket.gethostname()}:{os.getpid()}"
    lock = getattr(args, "node_lock", None)
    completed, idle_since = [], time.monotonic()
    while True:
        claimed = claim_next(stores, args.nodes, owner, capabilities)
        if claimed is None:
            if args.once or time.monotonic() - idle_since > args.idle_exit:
                return {"owner": owner, "completed": completed}
            time.sleep(30)
            continue
        store, queue, st, trial = claimed
        stop = threading.Event()
        beat = threading.Thread(target=heartbeat, args=(queue, trial, owner, stop), daemon=True)
        beat.start()
        try:
            exclusive = trial.get("needs", "gpu") == "gpu" and bool(trial["payload"].get("speed"))
            with node_lock(lock, exclusive):
                receipt = HANDLERS[trial["kind"]](runner, store, st, trial)
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            queue.fail(trial, error)
        else:
            if queue.finish(trial, {**receipt, "trial": trial["id"], "owner": owner}):
                completed.append(trial["id"])
                if trial["kind"] == "candidate" and not trial["payload"].get("keep"):
                    try:
                        for path in shards(Path(receipt["model"])):
                            path.unlink(missing_ok=True)
                    except OSError as error:
                        print(f"{trial['id']}: could not remove the scored GGUF: {error}", file=sys.stderr)
        finally:
            stop.set()
        idle_since = time.monotonic()
