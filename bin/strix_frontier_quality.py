#!/usr/bin/env python3
"""Replay sealed, ordered KLD packs using bounded native log-probability files."""

import argparse
import hashlib
from pathlib import Path
import struct

from unsown_llm.common import identity, read_json, require, save_json
from unsown_llm.quantsearch.confirmation import load_kld_blocks
from unsown_llm.quantsearch.evaluate import artifact_identity, cache_options
from strix_frontier import CACHE, RUNTIME, check_space, compare_layout, host_monitor, inspect_gguf, native_identity, trial_label
from strix_frontier_blocks import TimedRunner, arm_environment, cool


def verify_base(path, context, chunks, vocabulary):
    header = struct.pack("<8sIII", b"_logits_", context, vocabulary, chunks)
    stride = 2 * ((vocabulary + 1) // 2) + 4
    payload = len(header) + chunks * (4 * context + 2 * stride * (context - 1 - context // 2))
    require(path.stat().st_size == payload, f"{path}: unexpected native log-probability length")
    with path.open("rb") as handle:
        require(handle.read(len(header)) == header, f"{path}: native log-probability header differs")
        return [hashlib.sha256(handle.read(4 * context)).hexdigest() for _ in range(chunks)]


def score(protocol, output, scratch):
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    require(output.resolve() != scratch.resolve(), "use separate quality evidence and log-probability scratch")
    for label in protocol["artifacts"]:
        trial_label(label)
    reference = Path(protocol["reference"]["path"])
    ref_gguf = inspect_gguf(reference)
    vocabulary = ref_gguf.tensor_shapes["token_embd.weight"][0][1]
    artifacts = {name: Path(row["path"]) for name, row in protocol["artifacts"].items()}
    lock = output / "protocol.json"
    require(not lock.exists() or read_json(lock) == protocol, "sealed quality protocol changed")
    save_json(lock, protocol)
    for label, model in (("reference", reference), *artifacts.items()):
        expected = protocol["reference"] if label == "reference" else protocol["artifacts"][label]
        require(artifact_identity(model) == {key: expected[key] for key in ("bytes", "sha256")},
                f"{label}: artifact differs from the sealed protocol")
        layout = compare_layout(ref_gguf, inspect_gguf(model))
        require(not {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"} & set(layout["changed_tokenizer_metadata"]),
                f"{label}: tokenizer differs from the scoring reference")
    summaries = {name: {} for name in artifacts}
    with arm_environment({"LLAMA_KLD_PARSE_SPECIAL": "1", "LLAMA_KLD_STREAM_ROWS": "1"}):
        tools = native_identity()
        tools_path = output / "tools.json"
        require(not tools_path.exists() or read_json(tools_path) == tools, "sealed quality tools changed")
        save_json(tools_path, tools)
        for domain, packs in protocol["domains"].items():
            trial_label(domain)
            used = set()
            for pack in packs:
                label = trial_label(pack["label"])
                context = pack["context"]
                ids = pack["block_ids"]
                require(len(ids) == len(set(ids)) and not used.intersection(ids),
                        f"{domain}: repeated document or pack ID")
                used.update(ids)
                corpus = Path(pack["text"])
                require(ids and (context != 32768 or len(ids) == 1),
                        f"{domain}/{label}: use one independent window per 32K pack")
                require(identity(corpus) == pack["input"], f"{domain}/{label}: sealed text changed")
                directory = output / domain / label
                directory.mkdir(parents=True, exist_ok=True)
                base = scratch / f"{domain}-{label}.kld"
                batch = min(2048, context)
                runtime = (*RUNTIME[:-4], "-b", str(batch), "-ub", "256")
                runner = TimedRunner(runtime)
                # Keep the native file only until all arms for this pack finish.
                if not all((directory / f"{name}.json").exists() for name in artifacts):
                    if not base.exists():
                        stride = 2 * ((vocabulary + 1) // 2) + 4
                        check_space(scratch, len(ids) * (4*context + 2*stride*(context - 1 - context//2)) + 20)
                        partial = base.with_suffix(".partial")
                        require(not partial.exists(), f"reconcile the failed log-probability file {partial}")
                        cool()
                        with host_monitor(directory / "base.host.json"):
                            runner.kld_base(reference, corpus, context, partial, directory / "base.log",
                                            cache_options(CACHE), len(ids))
                        verify_base(partial, context, len(ids), vocabulary)
                        partial.replace(base)
                    token_hashes = verify_base(base, context, len(ids), vocabulary)
                    basis = {"artifact": identity(base), "token_sha256": dict(zip(ids, token_hashes))}
                    basis_path = directory / "basis.json"
                    require(not basis_path.exists() or read_json(basis_path) == basis, "BF16 replay basis changed")
                    save_json(basis_path, basis)
                    for name, model in artifacts.items():
                        receipt = directory / f"{name}.json"
                        if receipt.exists():
                            continue
                        cool()
                        binary = directory / f"{name}.f32"
                        # Publish an export only after the native row count and the ordered block IDs agree.
                        partial = binary.with_suffix(".partial")
                        require(not partial.exists(), f"reconcile the failed KLD export {partial}")
                        with (host_monitor(directory / f"{name}.host.json"),
                              arm_environment({"LLAMA_KLD_BLOCKS": str(partial.resolve())})):
                            values = runner.kld(model, base, len(ids), directory / f"{name}.log",
                                                cache_options(CACHE), context)
                        load_kld_blocks(partial, ids)
                        partial.replace(binary)
                        save_json(receipt, {"metrics": values, "export": identity(binary)})
                    base.unlink()
                for name in artifacts:
                    binary = directory / f"{name}.f32"
                    require(read_json(directory / f"{name}.json")["export"] == identity(binary),
                            f"{domain}/{label}/{name}: KLD export differs from its receipt")
                    summaries[name].setdefault(f"{domain}/mean-kld", {}).update(load_kld_blocks(binary, ids))
                if base.exists():
                    base.unlink()
    for name, summary in summaries.items():
        metrics = {**summary, **{key.replace("/mean-kld", "/p99-kld"): value for key, value in summary.items()}}
        save_json(output / f"{name}.json", {"artifact": protocol["artifacts"][name], "samples": metrics})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    score(read_json(args.protocol), args.output, args.scratch)


if __name__ == "__main__":
    main()
