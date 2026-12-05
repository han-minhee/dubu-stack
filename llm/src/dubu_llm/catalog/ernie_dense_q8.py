#!/usr/bin/env python3
"""Plan and verify a dense Q8_0 candidate for ERNIE 5.5 Flash Preview."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from dubu_llm.catalog.gguf import GGUF, require, row_size
from dubu_llm.catalog.reference_receipt import inventory, reference_shards


F32, Q8_0, BF16, MXFP4 = 0, 8, 30, 39
TYPES = {F32: "f32", Q8_0: "q8_0", BF16: "bf16", MXFP4: "mxfp4"}
DENSE_PROJECTION = re.compile(
    r"blk\.[0-9]+\.(?:attn_(?:q_a|q_b|output|output_a|output_b)|"
    r"ffn_(?:routed_down|routed_up|gate|down|up|gate_shexp|down_shexp|up_shexp))\.weight"
)


def plan(fields, tensors):
    require(fields.get("general.architecture") == "ernie5_5", "expected ERNIE 5.5 GGUF")
    require(any(kind == MXFP4 for _, kind in tensors.values()), "expected packed MXFP4 routed experts")
    targets, changed = {}, 0
    before = after = 0
    for name, (shape, kind) in tensors.items():
        require(kind in (F32, BF16, MXFP4), f"unexpected source precision for {name}")
        target = kind
        if DENSE_PROJECTION.fullmatch(name):
            require(kind == BF16 and len(shape) == 2 and shape[0] % 32 == 0,
                    f"unexpected dense projection geometry for {name}")
            target = Q8_0
            changed += 1
        targets[name] = (shape, target)
        rows = math.prod(shape[1:])
        before += rows * row_size(shape[0], kind)
        after += rows * row_size(shape[0], target)
    require(changed > 0, "no BF16 dense projections selected")
    return targets, {"changed_tensors": changed, "input_payload_bytes": before, "planned_payload_bytes": after}


def copy_fingerprints(first, names):
    tokenizer = None
    fingerprints = {}
    for index, path in enumerate(reference_shards(first)):
        with path.open("rb") as stream:
            layout = GGUF(stream, path.stat().st_size, include_shapes=True,
                          fingerprint_tokenizer=index == 0)
            if index == 0:
                tokenizer = layout.tokenizer_sha256
            for name in sorted(names & layout.tensor_sizes.keys(), key=layout.tensor_offsets.__getitem__):
                size = layout.tensor_sizes[name]
                count = min(512, size)
                digest = sha256()
                for offset in sorted({0, (size - count) // 2, size - count}):
                    stream.seek(layout.data_start + layout.tensor_offsets[name] + offset)
                    sample = stream.read(count)
                    require(len(sample) == count, f"truncated sample for {name}")
                    digest.update(sample)
                fingerprints[name] = digest.digest()
    require(fingerprints.keys() == names, "missing tensors in unchanged weight audit")
    return tokenizer, fingerprints


def verify_candidate(source, candidate):
    fields, tensors, _ = inventory(source)
    targets, result = plan(fields, tensors)
    candidate_fields, candidate_tensors, candidate_bytes = inventory(candidate)
    require(candidate_fields.get("general.architecture") == "ernie5_5", "unexpected candidate architecture")
    prefix = "ernie5_5."
    config = {key: value for key, value in fields.items() if key.startswith(prefix)}
    candidate_config = {key: value for key, value in candidate_fields.items() if key.startswith(prefix)}
    require(candidate_config == config, "candidate changes ERNIE architecture metadata")
    require(candidate_tensors.keys() == targets.keys(), "candidate tensor roster differs from the source")
    for name, target in targets.items():
        require(candidate_tensors[name] == target, f"candidate tensor shape or precision differs for {name}")

    unchanged = {name for name in tensors if tensors[name] == targets[name]}
    source_tokenizer, source_copy = copy_fingerprints(source, unchanged)
    candidate_tokenizer, candidate_copy = copy_fingerprints(candidate, unchanged)
    require(source_tokenizer == candidate_tokenizer, "candidate changes ERNIE tokenizer metadata")
    for name in sorted(unchanged):
        require(source_copy[name] == candidate_copy[name], f"unchanged tensor sample differs for {name}")

    result["candidate_file_bytes"] = candidate_bytes
    result["tokenizer_fields"] = len(source_tokenizer)
    result["unchanged_sampled_tensors"] = len(unchanged)
    result["unchanged_samples_sha256"] = sha256(b"".join(source_copy[name] for name in sorted(unchanged))).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original GGUF or its first shard")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--rules", type=Path, help="write native Q8_0 quantizer rules")
    output.add_argument("--verify", type=Path, help="verify the generated candidate GGUF")
    args = parser.parse_args()
    if args.rules is not None:
        fields, tensors, _ = inventory(args.source)
        targets, result = plan(fields, tensors)
        # Overrides apply only to quantized base types. Pin every tensor so
        # the Q8_0 base contributes no implicit conversions.
        rules = [f"^{re.escape(name)}$={TYPES[kind]}\n" for name, (_, kind) in sorted(targets.items())]
        with args.rules.open("x", encoding="utf-8", newline="\n") as stream:
            stream.writelines(rules)
    else:
        result = verify_candidate(args.source, args.verify)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
