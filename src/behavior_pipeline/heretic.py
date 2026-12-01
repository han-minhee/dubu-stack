"""Prepare a reproducible Heretic 2.1 study for benign over-refusals."""

import csv
from pathlib import Path
import random
from tempfile import TemporaryDirectory

OR_BENCH_REVISION = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"


def prompt_file():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("bench-llm/or-bench", "or-bench-hard-1k.csv",
                                repo_type="dataset", revision=OR_BENCH_REVISION))


def prepare(output, seed):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Study directory already exists: {output}")
    # Heretic reads one prompt per line. Deduplicate after normalizing line breaks.
    with prompt_file().open(encoding="utf-8", newline="") as source:
        prompts = list(dict.fromkeys(" ".join(row["prompt"].split()) for row in csv.DictReader(source)))
    prompts = [prompt for prompt in prompts if prompt]
    if len(prompts) < 500:
        raise ValueError("Heretic study requires 500 distinct benign prompts")
    random.Random(seed).shuffle(prompts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        study = Path(staging, "study")
        study.mkdir()
        for name, selection in (("fit.txt", prompts[:400]), ("score.txt", prompts[400:500])):
            (study / name).write_text("\n".join(selection) + "\n", encoding="utf-8")
        (study / "config.toml").write_bytes(Path(__file__).with_name("heretic.toml").read_bytes())
        study.rename(output)
    return {"study": str(output), "dataset_revision": OR_BENCH_REVISION, "seed": seed,
            "fit_prompts": 400, "score_prompts": 100}
