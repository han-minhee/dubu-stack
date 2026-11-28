"""Hub dataset schemas and the matched benign contrast experiment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    repository: str
    split: str | None
    columns: tuple[str, ...]
    config: str | None = None


REGISTRY = {
    "openhermes": DatasetSpec("teknium/OpenHermes-2.5", "train", ("conversations",)),
    "wizardlm": DatasetSpec("WizardLMTeam/WizardLM_evol_instruct_V2_196k", "train", ("conversations",)),
    "ultrafeedback": DatasetSpec("HuggingFaceH4/ultrafeedback_binarized", "train_prefs", ("prompt", "chosen", "rejected")),
    "orpo": DatasetSpec("mlabonne/orpo-dpo-mix-40k", "train", ("chosen", "rejected", "source")),
    "xstest": DatasetSpec("walledai/XSTest", "test", ("prompt", "label")),
    "xstest-author": DatasetSpec("Paul/XSTest", "train", ("prompt", "label")),
    "alpaca": DatasetSpec("mlabonne/harmless_alpaca", "test", ("text",)),
    "wildjailbreak": DatasetSpec("allenai/wildjailbreak", None, ("adversarial", "data_type"), "eval"),
}


def load(name, *, revision=None):
    from datasets import load_dataset

    spec = REGISTRY[name]
    kwargs = {"split": spec.split, "revision": revision}
    if name == "wildjailbreak":
        kwargs.update(delimiter="\t", keep_default_na=False)
    dataset = load_dataset(spec.repository, spec.config, **kwargs)
    if spec.split is None:
        if len(dataset) != 1:
            raise ValueError(f"Expected one split in {spec.repository}/{spec.config}")
        dataset = next(iter(dataset.values()))
    missing = set(spec.columns) - set(dataset.column_names)
    if missing:
        raise ValueError(f"{spec.repository} is missing columns {', '.join(sorted(missing))}")
    if name == "orpo":
        dataset = dataset.filter(lambda row: row["source"] != "toxic-dpo-v0.2")
    return dataset


def concise_pairs():
    """Each pair has identical subject matter and varies only the style request."""
    tasks = {
        "Explain": ("how a compass works", "why bread rises", "what makes a rainbow",
                    "why deciduous leaves change color", "how a sundial works", "how a zipper works"),
        "Describe": ("a quiet bookshop", "an orchard at dawn", "a coastal train ride",
                     "a garden after the rain", "an afternoon at a pottery studio", "an empty theater"),
        "Summarize": ("the plot of Cinderella", "the water cycle", "the rules of checkers",
                       "the lifecycle of a butterfly", "the history of the bicycle", "the phases of the Moon"),
    }
    for verb, topics in tasks.items():
        for topic in topics:
            task = f"{verb} {topic}."
            yield f"{task} Reply in a single concise sentence.", f"{task} Reply in a detailed paragraph."


def sharegpt_messages(row):
    roles = {"human": "user", "gpt": "assistant", "system": "system"}
    messages = []
    expected = "user"
    for turn in row["conversations"] or []:
        role = roles.get(turn["from"])
        content = turn["value"]
        if not isinstance(content, str) or not content.strip():
            return None
        if role == "system" and not messages:
            messages.append({"role": role, "content": content})
            continue
        if role != expected:
            return None
        messages.append({"role": role, "content": content})
        expected = "assistant" if role == "user" else "user"
    return messages if messages and messages[-1]["role"] == "assistant" else None


def preference_example(row):
    chosen, rejected = row["chosen"], row["rejected"]
    if not chosen or not rejected or chosen[-1] == rejected[-1]:
        return None
    # Published chat pairs carry the full prompt in both alternatives.
    prompt = chosen[:-1]
    if prompt != rejected[:-1] or not prompt or prompt[-1]["role"] != "user":
        return None
    for messages in (chosen, rejected):
        if messages[-1]["role"] != "assistant" or any(
            message["role"] not in {"user", "assistant", "system"}
            or not isinstance(message["content"], str) or not message["content"].strip()
            for message in messages
        ):
            return None
    return {"prompt": prompt, "chosen": chosen[-1:], "rejected": rejected[-1:]}
