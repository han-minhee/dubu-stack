"""The dubu-llm command line interface."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile

from . import hub, images, model, qualification
from .common import ASSETS, object_digest, require, save_json, script_command


def bounded(minimum, maximum):
    def parse(value):
        value = int(value)
        if not minimum <= value <= maximum:
            raise argparse.ArgumentTypeError(f"expected {minimum} through {maximum}")
        return value
    return parse


def command(group, name, help_text, action):
    parser = group.add_parser(name, help=help_text, description=help_text)
    parser.set_defaults(action=action)
    return parser


def model_commands(parser):
    group = parser.add_subparsers(required=True)
    plan = command(group, "plan", "Estimate disk use and, with a reference, native tier fit.", model.plan)
    build = command(group, "build", "Stage, convert, calibrate and validate a publisher checkpoint.", model.build)
    for action in (plan, build):
        action.add_argument("recipe", help="shipped recipe ID or recipe JSON file")
        action.add_argument("--tier", type=int, choices=model.TIERS, action="append",
                            help="select a tier, repeat for multiple tiers (default: all tiers in the recipe)")
        action.add_argument("--kv-layout", type=Path, help="backend-measured KV profile for the recipe settings")
        action.add_argument("--tier-kv-layout", action="append", metavar="TIER=FILE",
                            help="override the measured KV profile for one selected tier (repeatable)")
        action.add_argument("--context", type=bounded(256, 1048576), help="context tokens per serving slot")
        action.add_argument("--slots", type=bounded(1, 32), help="serving slots for the candidate config")
    plan.add_argument("--reference", type=Path, help="first shard of a converted reference GGUF")
    plan.add_argument("--native-dry-run", action="store_true",
                      help="size fixed tiers with llama-quantize.bin using the reference and tensor rules")
    build.add_argument("work_dir", type=Path, help="dedicated writable job directory outside Git")
    build.add_argument("--converter", type=Path, help="override the tools image's pinned llama.cpp checkout")
    build.add_argument("--offline", action="store_true", help="verify already staged source without network downloads")
    build.add_argument("--aria2", action="store_true", help="resume public checkpoint downloads with aria2c")
    build.add_argument("--rate-limit", default="0", help="aria2 transfer cap, for example 12M")
    build.add_argument("--scratch", type=Path, help="separate staging volume for aria2 partials")
    build.add_argument("--corpus", type=Path, help="optional calibration corpus instead of the deterministic starter corpus")
    build.add_argument("--imatrix", type=Path, help="importance matrix a search-promoted recipe pins by SHA-256")
    build.add_argument("--calibration-reference", type=Path, help="first shard of the recipe's pinned calibration GGUF")
    build.add_argument("--source-gguf", type=Path,
                       help="first shard of the converted alternative source a search-promoted recipe pins")
    build.add_argument("--calibration", choices=("partial", "tcp", "usb4"), default="partial")
    build.add_argument("--gpu-layers", type=bounded(0, 999), default=25)
    build.add_argument("--load-mode", choices=("mmap", "none"), default="mmap")
    build.add_argument("--buffer-mib", type=bounded(1, 9999), default=1024)
    build.add_argument("--rpc-peers")
    build.add_argument("--tensor-split")
    verify = command(group, "verify", "Rehash and validate completed candidate GGUFs.", verify_model)
    verify.add_argument("work_dir", type=Path)


def verify_model(args):
    report = model.verify(args.work_dir.resolve())
    return {**report, "build_sha256": object_digest(report)}


def quant_commands(parser):
    from .quantsearch import gsq, promote, rco, search, worker

    group = parser.add_subparsers(required=True)
    gsq_parser = command(group, "gsq", "Refine a Q2_K or Q3_K GGUF seed at the same size.", gsq.run)
    gsq_parser.add_argument("reference", type=Path, help="first shard of the high-precision GGUF")
    gsq_parser.add_argument("gguf_seed", type=Path, help="first shard of the quantized GGUF")
    gsq_parser.add_argument("imatrix", type=Path, help="matching GGUF importance matrix")
    gsq_parser.add_argument("output", type=Path, help="new directory for refined shards and their receipt")
    gsq_parser.add_argument("--tensor", default=r"^blk\.", help="regex selecting quantized tensor names")
    gsq_parser.add_argument("--device", default="cuda", help="PyTorch device (cuda for ROCm)")
    gsq_parser.add_argument("--steps", type=bounded(1, 256), default=32)
    gsq_parser.add_argument("--blocks", type=bounded(1, 65536), default=8192)
    gsq_parser.add_argument("--seed", type=int, default=0)
    rco_parser = command(group, "rco", "Allocate GGUF types with budget-constrained native logit probes.", rco.run)
    rco_parser.add_argument("store", type=Path, help="initialized search store with tensor group inventory")
    rco_parser.add_argument("probes", type=Path, help="matched llama-perplexity logit export manifest")
    rco_parser.add_argument("output", type=Path, help="new JSON receipt with exact tensor rules")
    rco_parser.add_argument("--budget-bytes", type=int, required=True)
    rco_parser.add_argument("--device", default="cuda", help="PyTorch device (cuda for ROCm)")
    rco_parser.add_argument("--steps", type=bounded(2, 4096), default=96)
    rco_parser.add_argument("--rows", type=bounded(1, 4096), default=8)
    rco_parser.add_argument("--seed", type=int, default=0)
    fetch = command(group, "fetch-refs", "Download and verify a search spec's reference GGUFs.", promote.fetch_refs)
    fetch.add_argument("spec", help="shipped search ID or search spec JSON")
    fetch.add_argument("--output", type=Path, required=True, help="reference directory, one subdirectory per reference")
    fetch.add_argument("--only", action="append", help="fetch only this reference ID (repeatable)")
    fetch.add_argument("--aria2", action="store_true")
    fetch.add_argument("--rate-limit", default="12M")
    fetch.add_argument("--scratch", type=Path)
    corpora_parser = command(group, "fetch-corpora", "Download and verify the pinned datasets a search spec uses.",
                             promote.fetch_corpora)
    corpora_parser.add_argument("spec", help="shipped search ID or search spec JSON")
    corpora_parser.add_argument("--output", type=Path, required=True, help="dataset directory, one subdirectory per corpus")
    corpora_parser.add_argument("--aria2", action="store_true")
    corpora_parser.add_argument("--rate-limit", default="12M")
    corpora_parser.add_argument("--scratch", type=Path)
    init = command(group, "init", "Probe a quantization input, group its tensors and enqueue setup and seed trials.",
                   search.init)
    init.add_argument("spec")
    init.add_argument("store", type=Path, help="shared search store outside Git, visible to every worker node")
    init.add_argument("--reference", type=Path, required=True, help="first shard of the converted quantization input")
    init.add_argument("--references", type=Path, help="fetch-refs output directory (default: STORE/references)")
    init.add_argument("--corpus", action="append", metavar="ID=PATH|generated:VARIANT",
                      help="local evaluation text for a spec corpus outside catalog/corpora-lock.json")
    init.add_argument("--corpora", type=Path, help="fetch-corpora output directory (default: STORE/corpora-src)")
    init.add_argument("--source", action="append", metavar="ID=GGUF",
                      help="first shard of a spec source (for example QAT weights) converted to BF16 GGUF")
    init.add_argument("--imatrix", action="append", metavar="CALIBRATION=PATH",
                      help="reuse a verified importance matrix instead of computing one")
    init.add_argument("--threads", type=bounded(1, 256), default=16)
    init.add_argument("--hash-reference", action="store_true", help="record SHA-256 of every reference shard")
    work = command(group, "worker", "Claim and run trials from search stores (in priority order) until idle.",
                   worker.work)
    work.add_argument("store", type=Path, nargs="+", help="one or more search stores, highest priority first")
    work.add_argument("--capabilities", default="gpu,cpu",
                      help="gpu (score, imatrix, speed) and/or cpu (quantize); a CPU-only node passes cpu")
    work.add_argument("--node-lock", default="/tmp/dubu-quant-node.lock",
                      help="node-local lock file: speed runs hold it exclusively (empty to disable)")
    work.add_argument("--nodes", type=int, choices=(1, 2, 4), default=1, help="node count this worker controls")
    work.add_argument("--gpu-args", default="-ngl 999 -fa on -dev ROCm0",
                      help="device arguments for llama-perplexity and llama-imatrix (add --rpc for pooled workers)")
    work.add_argument("--timeout", type=bounded(60, 7 * 86400), default=6 * 3600)
    work.add_argument("--once", action="store_true", help="exit when no trial is claimable")
    work.add_argument("--idle-exit", type=bounded(60, 7 * 86400), default=3600)
    step = command(group, "advance", "Requeue expired trials and enqueue the next search phase.", search.advance)
    step.add_argument("store", type=Path)
    step.add_argument("--watch", action="store_true", help="keep advancing until the search completes")
    step.add_argument("--interval", type=bounded(10, 3600), default=120)
    status = command(group, "status", "Summarize phases, queue states and failures.", search.status)
    status.add_argument("store", type=Path)
    status.add_argument("--retry-failed", action="store_true")
    report = command(group, "report", "Write the Pareto report against every reference.", search.report)
    report.add_argument("store", type=Path)
    report.add_argument("--fidelity", choices=("screen", "full"))
    promote_parser = command(group, "promote", "Write a trial's rules into catalog/ and point recipe tiers at it.",
                             promote.promote)
    promote_parser.add_argument("store", type=Path)
    promote_parser.add_argument("trial")
    promote_parser.add_argument("--tier", type=int, choices=model.TIERS, action="append")
    promote_parser.add_argument("--rules-name", help="catalog rules file name (default: derived from the contents)")
    promote_parser.add_argument("--checkout", type=Path, default=Path.cwd(), help="Dubu checkout root or its llm directory to update")
    promote_parser.add_argument("--allow-screen", action="store_true")
    promote_parser.add_argument("--imatrix-output", type=Path,
                                help="directory outside Git for the pinned importance matrix (default: STORE/promoted)")


def catalog_commands(parser):
    group = parser.add_subparsers(required=True)
    assemble = command(group, "assemble", "Assemble catalog profiles from staged model publication receipts.", hub.assemble)
    assemble.add_argument("--publication", type=Path, action="append", required=True)
    assemble.add_argument("--embedding-catalog", type=Path, required=True,
                          help="catalog directory with owned embedding pins under configs/")
    assemble.add_argument("--default", default="gemma-4-31b", help="default generation recipe ID")
    assemble.add_argument("--output", type=Path, required=True)
    assemble.add_argument("--token-file", type=Path, required=True)
    download = command(group, "materialize", "Stage and verify a catalog's pinned files on one filesystem.", hub.materialize)
    download.add_argument("catalog", type=Path, help="catalog directory containing configs/")
    download.add_argument("--models", type=Path, required=True)
    download.add_argument("--cache", type=Path, help="Hub cache on the same filesystem as --models")
    download.add_argument("--token-file", type=Path, help="optional Hub token for private candidate repositories")
    validate = command(group, "validate", "Check materialized catalogs and every model file.", hub.validate_catalog)
    validate.add_argument("--configs", type=Path, default=ASSETS / "configs")
    validate.add_argument("--models", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--tier", type=int, choices=model.TIERS, action="append",
                          help="build a local catalog for selected tiers (repeatable)")
    validate.add_argument("--variant", action="append", metavar="MODEL=MANIFEST",
                          help="replace or add a profile from a local pipeline output (repeatable)")
    validate.add_argument("--offline-cache", type=Path,
                          help="hard-link verified artifacts into a private appliance cache on the same filesystem")


def archive_args(parser):
    parser.add_argument("--runtime", type=Path, required=True, help="serving OCI archive")
    parser.add_argument("--tools", type=Path, required=True, help="toolbox OCI archive")


def archives(args):
    return {"runtime": args.runtime.resolve(strict=True), "tools": args.tools.resolve(strict=True)}


def verified_report(args):
    return qualification.qualify(args.descriptor, archives(args))


def release_commands(parser):
    group = parser.add_subparsers(required=True)
    matrix = command(group, "matrix", "List every required release evidence cell.",
                     lambda args: qualification.cells(args.hy4_tier, ernie_two_node=args.ernie_two_node))
    matrix.add_argument("--hy4-tier", type=int, choices=qualification.HY4_TIERS, action="append", default=[],
                        help="include Strix Halo evidence for an advertised HY4 Flash tier")
    matrix.add_argument("--ernie-two-node", action="store_true",
                        help="include Strix Halo evidence for two-node ERNIE 5.5 Flash Preview")
    verify = command(group, "verify", "Check a complete physical release descriptor and both OCI archives.", verified_report)
    verify.add_argument("descriptor", type=Path)
    archive_args(verify)


def publisher_commands(parser):
    from . import release

    group = parser.add_subparsers(required=True)
    stage = command(group, "model", "Stage reviewed GGUF weights on Hugging Face and verify the revision.", hub.publish_model)
    stage.add_argument("work_dir", type=Path)
    stage.add_argument("--repo", required=True)
    stage.add_argument("--version", required=True)
    stage.add_argument("--source-commit", required=True)
    stage.add_argument("--review", type=Path, required=True)
    stage.add_argument("--license-file", type=Path, required=True)
    stage.add_argument("--measurements", type=Path, required=True, help="reviewed model-card measurements in Markdown")
    stage.add_argument("--token-file", type=Path, required=True)
    catalog = command(group, "catalog", "Stage the final pinned catalog in its private Hugging Face repository.", hub.publish_catalog)
    catalog.add_argument("catalog", type=Path)
    catalog.add_argument("--version", required=True)
    catalog.add_argument("--expected-parent", help="exact current catalog commit when updating existing tiers")
    catalog.add_argument("--token-file", type=Path, required=True)
    candidates = command(group, "candidates", "Sign and stage the exact OCI archives in private GHCR.", release.candidates)
    archive_args(candidates)
    candidates.add_argument("--source-commit", required=True)
    candidates.add_argument("--key", type=Path, required=True)
    images_parser = command(group, "images", "Promote verified image digests to the release GHCR packages.", release.images_release)
    images_parser.add_argument("descriptor", type=Path)
    archive_args(images_parser)
    images_parser.add_argument("--key", type=Path, required=True)
    images_parser.add_argument("--token-file", type=Path, required=True)
    github = command(group, "github", "Publish a signed-tag GitHub release after anonymous readback checks.", release.github)
    github.add_argument("descriptor", type=Path)
    archive_args(github)
    github.add_argument("--wheel", type=Path, required=True, help="Dubu LLM wheel")
    github.add_argument("--image-wheel", type=Path, required=True, help="Dubu Image wheel")
    github.add_argument("--checkout", type=Path, default=Path.cwd())


def image_commands(parser):
    group = parser.add_subparsers(required=True)
    build = command(group, "build", "Build, attest, and verify a Linux amd64 OCI archive.", images.build)
    build.add_argument("--checkout", type=Path, default=Path.cwd())
    build.add_argument("--target", choices=images.PACKAGES, default="runtime")
    build.add_argument("--output", type=Path, required=True)
    inspect = command(group, "verify", "Inspect archive digests, labels, SBOM, and provenance.",
                      lambda args: images.inspect_archive(args.archive, args.source_commit, args.target))
    inspect.add_argument("archive", type=Path)
    inspect.add_argument("--source-commit", required=True)
    inspect.add_argument("--target", choices=images.PACKAGES, default="runtime")


def training_commands(parser):
    from . import benign_sft

    group = parser.add_subparsers(required=True)
    prepare = command(group, "prepare", "Prepare a deduplicated corpus and a held-out conversation suite.", benign_sft.prepare)
    prepare.add_argument("--output", type=Path, required=True, help="new job directory outside Git")
    prepare.add_argument("--reviewed", type=Path, action="append", default=[], help="reviewed training JSONL")
    prepare.add_argument("--held-out", type=Path, action="append", default=[], help="reviewed evaluation JSONL")
    train = command(group, "sft", "Fine-tune all parameters on prepared benign conversations.", benign_sft.train)
    train.add_argument("--checkpoint", type=Path, required=True, help="staged stock Safetensors checkpoint")
    train.add_argument("--dataset", type=Path, required=True, help="directory from training prepare")
    train.add_argument("--output", type=Path, required=True, help="new checkpoint directory outside Git")
    train.add_argument("--steps", type=bounded(1, 100_000), default=100)
    train.add_argument("--max-length", type=bounded(8, 16_384), default=512)
    train.add_argument("--examples-per-category", type=bounded(1, 64), default=2)
    train.add_argument("--learning-rate", type=training_rate, default=2e-5)
    train.add_argument("--seed", type=bounded(0, 2**32 - 1), default=42)
    train.add_argument("--threads", type=bounded(1, 128), default=4)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="cuda also selects a PyTorch ROCm GPU")
    train.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")


def training_rate(value):
    rate = float(value)
    if not math.isfinite(rate) or not 0 < rate <= 1:
        raise argparse.ArgumentTypeError("expected a learning rate greater than zero and at most one")
    return rate


def evidence_commands(parser):
    group = parser.add_subparsers(required=True)
    # Delegate all arguments through main so the legacy CLI stays the source of truth.
    for name in ("bench_matrix", "bench_api", "bench_gfx1151", "check_sdk", "check_worker_recovery", "collect_qualification",
                 "compare_matrix", "check_overrefusal", "minimax_matrix"):
        sub = group.add_parser(name.replace("_", "-"), add_help=False)
        sub.set_defaults(script=f"bin/{name}.py")


def main(argv=None):
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="dubu-llm", description=__doc__)
    parser.add_argument("--receipt-file", type=Path, help="save the JSON result atomically instead of printing it")
    group = parser.add_subparsers(required=True)
    model_commands(group.add_parser("model", help="plan, build, and verify model variants"))
    quant_commands(group.add_parser("quant", help="search quantization recipes against reference GGUFs"))
    catalog_commands(group.add_parser("catalog", help="assemble and validate serving catalogs"))
    image_commands(group.add_parser("image", help="build and inspect separate OCI images"))
    training_commands(group.add_parser("training", help="prepare benign data and fine-tune a local checkpoint"))
    behavior = group.add_parser("behavior", help="run local model behavior experiments")
    try:
        from behavior_pipeline import cli as behavior_cli
    except ModuleNotFoundError as exc:
        if exc.name != "behavior_pipeline":
            raise
        behavior_cli = None
        behavior.description = "Install dubu-llm[behavior] to run local model behavior experiments."
    else:
        behavior_cli.add_commands(behavior)
    behavior.set_defaults(run_behavior=True)
    release_commands(group.add_parser("release", help="enumerate and qualify the hardware matrix"))
    publisher_commands(group.add_parser("publish", help="stage and publish verified artifacts"))
    evidence_commands(group.add_parser("evidence", help="run authenticated API, benchmark, and transport evidence tools"))
    if len(argv) >= 2 and argv[0] == "evidence" and not argv[1].startswith("-"):
        args = parser.parse_args(argv[:2])
        return subprocess.run([*script_command(args.script), *argv[2:]]).returncode
    args = parser.parse_args(argv)
    if getattr(args, "run_behavior", False):
        if behavior_cli is None:
            behavior.error("install dubu-llm[behavior] to run local model behavior experiments")
        if not args.receipt_file:
            return behavior_cli.execute(args, behavior)
        if args.command in ("sft", "dpo"):
            behavior.error("--receipt-file applies to commands that produce JSON results")
        if not args.receipt_file.parent.is_dir():
            behavior.error("create the receipt directory first")
        return behavior_cli.execute(args, behavior, write_result=lambda result: save_json(args.receipt_file, result))
    try:
        if args.receipt_file:
            require(args.receipt_file.parent.is_dir(), "create the receipt directory first")
        result = args.action(args)
        if args.receipt_file:
            save_json(args.receipt_file, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, tarfile.TarError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"dubu-llm: {exc}\n")
    return 0
