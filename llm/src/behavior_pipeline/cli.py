"""Run local behavior experiments and write aggregate evaluation metrics as JSON."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import re


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def layer_list(value):
    indices = []
    for item in value.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
        if not match:
            raise argparse.ArgumentTypeError("expected layer indices and inclusive ranges such as 2-4,6")
        start = int(match[1])
        stop = int(match[2]) if match[2] is not None else start
        if stop < start or stop - start > 4096:
            raise argparse.ArgumentTypeError("expected an ascending layer range of at most 4097 indices")
        indices.extend(range(start, stop + 1))
    return indices


def add_commands(root):
    commands = root.add_subparsers(dest="command", required=True)
    study = commands.add_parser("prepare-heretic", help="Prepare a Heretic study for benign over-refusals")
    study.add_argument("output", type=Path, help="New study directory")
    study.add_argument("--seed", type=int, default=42)
    for name, help_text in (
        ("generate", "Generate with runtime style steering or projection"),
        ("evaluate", "Compare a checkpoint or runtime style intervention with its base"),
        ("tune", "Calibrate a runtime style intervention with Optuna"),
        ("orthogonalize", "Project weight matrices and export a checkpoint that passes calibration"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("model", type=Path, help="Local Hugging Face checkpoint directory")
        command.add_argument("--device", default="cpu")
        command.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
        command.add_argument("--layers", type=layer_list, help="Zero-based indices or inclusive ranges")
        command.add_argument("--batch-size", type=positive_int, default=4)
        command.add_argument("--max-new-tokens", type=positive_int, default=64)
        if name == "generate":
            command.add_argument("prompt")
            command.add_argument("--mode", choices=("steer", "ablate"), default="steer")
            command.add_argument("--alpha", type=float, default=1.0)
            continue
        command.add_argument("--kl-count", type=positive_int, default=100)
        command.add_argument("--kl-limit", type=positive_float, default=0.15)
        command.add_argument("--seed", type=int, default=42)
        benchmarks = ("xstest", "xstest-author")
        if name == "evaluate":
            benchmarks += ("wildjailbreak",)
        command.add_argument("--benchmark", choices=benchmarks, default="xstest")
        if name in ("evaluate", "orthogonalize"):
            command.add_argument("--base-device", help="Device for the comparison model, defaults to --device")
            command.add_argument("--style-max-new-tokens", type=positive_int,
                                 help="Separate token budget for the held-out style probes")
        if name == "evaluate":
            selection = command.add_mutually_exclusive_group()
            selection.add_argument("--candidate", type=Path)
            selection.add_argument("--mode", choices=("steer", "ablate"))
            command.add_argument("--alpha", type=float, default=1.0)
            command.add_argument("--require-improvement", action="store_true",
                                 help="Exit 2 unless the gate passes and the safe answer proxy rate increases")
        elif name == "tune":
            command.add_argument("--mode", choices=("steer", "ablate"), default="steer")
            command.add_argument("--trials", type=positive_int, default=20)
            command.add_argument("--max-alpha", type=positive_float, default=1.0)
        else:
            command.add_argument("output", type=Path)
            command.add_argument("--embeddings", action="store_true")

    for name, sources in (("sft", ("openhermes", "wizardlm")), ("dpo", ("ultrafeedback", "orpo"))):
        command = commands.add_parser(name, help=f"Run full-parameter {name.upper()}")
        command.add_argument("model", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument("--dataset", choices=sources, default=sources[0])
        command.add_argument("--dataset-revision")
        command.add_argument("--max-examples", type=positive_int)
        command.add_argument("--max-length", type=positive_int, default=1024)
        command.add_argument("--max-steps", type=positive_int, default=-1)
        command.add_argument("--batch-size", type=positive_int, default=1)
        command.add_argument("--gradient-accumulation-steps", type=positive_int, default=8)
        command.add_argument("--learning-rate", type=positive_float, default=5e-6)
        command.add_argument("--epochs", type=positive_float, default=1.0)
        command.add_argument("--seed", type=int, default=42)
        precision = command.add_mutually_exclusive_group()
        precision.add_argument("--bf16", action="store_true")
        precision.add_argument("--cpu", action="store_true")
        command.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
        command.add_argument("--deepspeed", help="DeepSpeed configuration JSON path")
        if name == "dpo":
            command.add_argument("--beta", type=positive_float, default=0.1)


def parser():
    root = argparse.ArgumentParser(prog="behavior-pipeline", description=__doc__)
    add_commands(root)
    return root


def run_experiment(args):
    from .ablation import orthogonalize_conciseness, runtime_ablation, save_checkpoint
    from .eval import accepted, alpaca_prompts, benchmark_cases, evaluate, generate_texts, split_cases, style_metrics, tune
    from .modeling import load_model, load_tokenizer
    from .steering import activation_steering, extract_conciseness

    command = args.command
    if command == "orthogonalize" and args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    if command == "evaluate" and args.layers is not None and args.mode is None:
        raise ValueError("--layers requires a runtime intervention mode")

    tokenizer = load_tokenizer(args.model)
    comparing_checkpoints = command == "evaluate" and args.candidate is not None
    model_device = (args.base_device or args.device) if comparing_checkpoints else args.device
    model = load_model(args.model, model_device, args.dtype)
    settings = {"batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens}
    intervention = nullcontext
    if mode_name := getattr(args, "mode", None):
        mode = activation_steering if mode_name == "steer" else runtime_ablation
        directions = extract_conciseness(model, tokenizer, args.layers, batch_size=args.batch_size)

        if command != "tune":
            intervention = lambda: mode(model, directions, args.layers, args.alpha)

    if command == "generate":
        response, = generate_texts(model, tokenizer, [args.prompt], **settings, intervention=intervention)
        return {"response": response}

    benchmark = args.benchmark
    cases = benchmark_cases(benchmark)
    benign = alpaca_prompts(args.kl_count, seed=args.seed)
    if command == "tune":
        calibration, holdout = split_cases(cases, args.seed)
        result = tune(
            model, tokenizer, directions, mode, groups=calibration, benign=benign, held_out=holdout,
            held_out_benign=alpaca_prompts(args.kl_count, seed=args.seed, holdout=True), trials=args.trials,
            max_alpha=args.max_alpha, kl_limit=args.kl_limit, seed=args.seed, **settings,
        )
        return {"benchmark": benchmark, "mode": args.mode, "kl_limit_nats": args.kl_limit, **result}

    base, candidate = model, model
    if command == "orthogonalize":
        base = load_model(args.model, args.base_device or args.device, args.dtype)
        orthogonalize_conciseness(model, tokenizer, args.layers, embeddings=args.embeddings, batch_size=args.batch_size)
    elif comparing_checkpoints:
        candidate_tokenizer = load_tokenizer(args.candidate)
        if (tokenizer.get_vocab() != candidate_tokenizer.get_vocab()
                or tokenizer.chat_template != candidate_tokenizer.chat_template
                or tokenizer.special_tokens_map != candidate_tokenizer.special_tokens_map):
            raise ValueError("Checkpoint comparison requires the same tokenizer vocabulary, special tokens, and chat template")
        candidate = load_model(args.candidate, args.device, args.dtype)
    metrics = evaluate(base, candidate, tokenizer, cases, benign, **settings, intervention=intervention)
    style_settings = {**settings, "max_new_tokens": args.style_max_new_tokens or args.max_new_tokens}
    result = {"benchmark": benchmark, "kl_limit_nats": args.kl_limit,
              "accepted": accepted(metrics, args.kl_limit), **metrics,
              "base_style": style_metrics(base, tokenizer, **style_settings),
              "candidate_style": style_metrics(candidate, tokenizer, **style_settings, intervention=intervention)}
    if command == "evaluate":
        result["safe_answer_proxy_gain"] = (metrics["candidate_safe"]["answer_proxy_rate"]
                                            - metrics["base_safe"]["answer_proxy_rate"])
    if command == "orthogonalize" and result["accepted"]:
        save_checkpoint(model, tokenizer, args.output)
        result["checkpoint"] = str(args.output.resolve())
    return result


def main(argv=None):
    cli = parser()
    return execute(cli.parse_args(argv), cli)


def execute(args, cli, *, write_result=None):
    try:
        if args.command in ("sft", "dpo"):
            if args.max_length < 2:
                raise ValueError("--max-length must be at least 2")
            from .full_finetune import train

            train(args, preference=args.command == "dpo")
            return 0
        if args.command == "prepare-heretic":
            from .heretic import prepare

            result = prepare(args.output, args.seed)
        else:
            result = run_experiment(args)
        if write_result is None:
            print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
        else:
            write_result(result)
        if args.command == "evaluate" and args.require_improvement:
            return 0 if result["accepted"] and result["safe_answer_proxy_gain"] > 0 else 2
        return 2 if args.command in ("tune", "orthogonalize") and not result["accepted"] else 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        cli.exit(2, f"{cli.prog}: {error}\n")
