"""Load and validate quantization search specs (``searches/<model>.json``)."""

from pathlib import Path, PurePosixPath
import re

from ..common import ASSETS, read_json, require
from . import corpora, ggml
from .pareto import DEFAULT_RULE as DEFAULT_WIN

SEARCH_ID = re.compile(r"[a-z0-9][a-z0-9-]{1,48}")
REF_ID = re.compile(r"[a-z0-9][a-z0-9._-]{1,63}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
GROUP_ID = re.compile(r"[a-z0-9][a-z0-9_]{0,47}")
SOURCE_ID = re.compile(r"[a-z0-9][a-z0-9-]{1,31}")
PRIMARY_SOURCE = "bf16"
REFERENCE_KINDS = ("publisher", "unsloth", "community", "halo")
SOURCE_KINDS = ("qat", "checkpoint")
TOP = {"schema", "model", "recipe", "references", "size_grid_gib", "type_palette", "groups", "layer_bands",
       "calibration", "eval", "budget", "win", "sources", "preset", "priors", "scoring_reference", "allow_requantize",
       "calibrate_on_scoring_reference"}
EVAL = {"corpora", "holdout_corpora", "ctx", "screen_chunks", "mid_chunks", "full_chunks", "tokens", "long_ctx",
        "speed"}
SPEED = {"prompts", "tokens", "depths", "repetitions"}
BUDGET = {"max_trials", "nodes_per_trial", "keep_gguf", "sensitivity_types", "refine_trials", "split_quantize"}
WIN = set(DEFAULT_WIN)
DEFAULT_PALETTE = (*ggml.GFX1151_FAST, "q4_0")
# Held-out public text from datasets that never feed calibration (catalog/corpora-lock.json).
DEFAULT_EVAL = {"corpora": ["smoltalk-test", "opencode-eval", "math500", "aya-test"], "holdout_corpora": [],
                "ctx": 512,
                "screen_chunks": 32, "mid_chunks": 0, "full_chunks": 0, "tokens": 262144, "long_ctx": None,
                "speed": {"prompts": [512], "tokens": 128, "depths": [0, 4096], "repetitions": 5}}
DEFAULT_BUDGET = {"max_trials": 400, "nodes_per_trial": 1, "keep_gguf": 16,
                  "sensitivity_types": ["q8_0", "q3_k"], "refine_trials": 120, "split_quantize": False}
DEFAULT_CALIBRATION = {"id": "public-v1", "corpora": {"tulu3-sft": 4, "ultrachat-sft": 2, "oss-instruct-code": 2,
                                                      "gsm8k-train": 1, "aya-train": 1},
                       "tokens": 1_000_000, "ctx": 512, "chat_template": True}
DEFAULT_ADAPTIVE = {"split_top": 4, "max_groups": 160}


def path_for(name):
    path = Path(name)
    if path.is_file():
        return path
    require(SEARCH_ID.fullmatch(name), "use a shipped search ID or a readable JSON file")
    return ASSETS / "searches" / f"{name}.json"


def known(mapping, allowed, where):
    require(isinstance(mapping, dict), f"{where} must be an object")
    unknown = set(mapping) - allowed
    require(not unknown, f"unknown {where} keys: {', '.join(sorted(unknown))}")


def int_list(values, where, minimum=0):
    require(isinstance(values, list) and values and len(values) == len(set(values)) and
            all(type(v) is int and v >= minimum for v in values), f"{where} must be unique integers >= {minimum}")
    return values


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def locked_files(item, where, suffixes):
    files = item.get("files")
    require(isinstance(files, list) and 1 <= len(files) <= 100, f"{where}: invalid file list")
    for entry in files:
        known(entry, {"path", "bytes", "sha256"}, "locked file")
        path = PurePosixPath(entry.get("path", ""))
        require(str(path) == entry["path"] and not path.is_absolute() and ".." not in path.parts and
                (suffixes is None or path.suffix in suffixes) and type(entry.get("bytes")) is int and
                entry["bytes"] > 0 and SHA256.fullmatch(entry.get("sha256", "")), f"{where}: invalid file lock")


def reference(item):
    known(item, {"id", "kind", "repo", "revision", "files", "note"}, "reference")
    require(REF_ID.fullmatch(item.get("id", "")) and item.get("kind") in REFERENCE_KINDS, "invalid reference id or kind")
    require(REPO.fullmatch(item.get("repo", "")) and REVISION.fullmatch(item.get("revision", "")),
            f"{item['id']}: reference needs an immutable repo and revision")
    locked_files(item, item["id"], (".gguf", ".gguf_file"))
    return item


def source(item):
    """An alternative checkpoint to quantize from, such as a publisher's QAT weights."""
    known(item, {"id", "kind", "repo", "revision", "files", "note"}, "source")
    require(SOURCE_ID.fullmatch(item.get("id", "")) and item["id"] != PRIMARY_SOURCE and
            item.get("kind") in SOURCE_KINDS, f"invalid source id or kind (kinds: {', '.join(SOURCE_KINDS)})")
    require(REPO.fullmatch(item.get("repo", "")) and REVISION.fullmatch(item.get("revision", "")),
            f"{item['id']}: source needs an immutable repo and revision")
    if "files" in item:
        locked_files(item, item["id"], None)
    return item


def calibration_entry(item, registry):
    """Normalize a calibration name or mix into ``{id, corpora, tokens, ctx, chunks, chat_template}``."""
    if isinstance(item, str):
        require(item in registry, f"unknown calibration corpus {item}")
        item = {"id": item, "corpora": {item: 1}, "chat_template": registry[item]["kind"] != "generated"}
    known(item, {"id", "corpora", "tokens", "ctx", "chat_template", "selection_seed"}, "calibration")
    result = {**DEFAULT_CALIBRATION, **item}
    require(SEARCH_ID.fullmatch(result["id"]), "invalid calibration id")
    if "selection_seed" in result:
        require(isinstance(result["selection_seed"], str) and SEARCH_ID.fullmatch(result["selection_seed"]),
                "invalid calibration selection seed")
    mix = result["corpora"]
    require(isinstance(mix, dict) and mix and all(number(w) and w > 0 for w in mix.values()),
            f"{result['id']}: corpora maps registry names to positive weights")
    for name in mix:
        require(name in registry and corpora.usable(registry[name], "calibration"),
                f"{result['id']}: {name} is not a calibration corpus in catalog/corpora-lock.json")
    require(type(result["tokens"]) is int and 16_384 <= result["tokens"] <= 50_000_000 and
            type(result["ctx"]) is int and 128 <= result["ctx"] <= 32768 and
            type(result["chat_template"]) is bool, f"{result['id']}: invalid tokens, ctx or chat_template")
    result["chunks"] = result["tokens"] // result["ctx"]
    require(result["chunks"] >= 8, f"{result['id']}: tokens must cover at least 8 chunks of ctx")
    return result


def load(name, registry=None):
    """Return a validated spec with defaults applied."""
    path = path_for(name)
    spec = read_json(path)
    known(spec, TOP, "search spec")
    explicit = sorted(spec)
    registry = registry or corpora.registry()
    require(spec.get("schema") == 1 and SEARCH_ID.fullmatch(spec.get("model", "")), "invalid spec schema or model")
    spec.setdefault("recipe", spec["model"])
    require(SEARCH_ID.fullmatch(spec["recipe"]), "invalid recipe ID")
    references = [reference(item) for item in spec.get("references", [])]
    require(references, "a search needs at least one reference GGUF to beat")
    require(len({item["id"] for item in references}) == len(references), "duplicate reference id")
    if "scoring_reference" in spec:
        require(isinstance(spec["scoring_reference"], str) and len(references) > 1 and
                spec["scoring_reference"] in {item["id"] for item in references},
                "scoring_reference must name a locked GGUF and leave at least one separate comparison")
    for flag in ("allow_requantize", "calibrate_on_scoring_reference"):
        if flag in spec:
            require(type(spec[flag]) is bool, f"{flag} must be a boolean")
    require(not spec.get("calibrate_on_scoring_reference") or "scoring_reference" in spec,
            "calibrate_on_scoring_reference requires scoring_reference")
    sources = [source(item) for item in spec.setdefault("sources", [])]
    require(len({item["id"] for item in sources}) == len(sources), "duplicate source id")
    grid = spec.setdefault("size_grid_gib", [])
    require(isinstance(grid, list) and all(number(v) and 0.5 <= v <= 440 for v in grid),
            "size_grid_gib must list sizes between 0.5 and 440 GiB")
    palette = spec.setdefault("type_palette", list(DEFAULT_PALETTE))
    require(isinstance(palette, list) and len(palette) >= 2 and len(set(palette)) == len(palette) and
            all(name in ggml.TYPES and name not in ("f32", "f16", "bf16") for name in palette),
            "type_palette needs at least two distinct quantized GGML types")
    if spec["model"] == "minimax-m3-1-flash":
        require(ggml.SUB_Q3.isdisjoint(palette), "MiniMax weights must use Q3 or higher")
    validate_groups(spec.setdefault("groups", []), palette)
    bands = spec.setdefault("layer_bands", {"edge": 2, "split": 4})
    known(bands, {"edge", "split", "adaptive"}, "layer_bands")
    require(type(bands.get("edge", 0)) is int and 0 <= bands.get("edge", 0) <= 8 and
            type(bands.get("split", 1)) is int and 1 <= bands.get("split", 1) <= 16, "invalid layer bands")
    adaptive = bands["adaptive"] = {**DEFAULT_ADAPTIVE, **bands.get("adaptive", {})}
    known(adaptive, set(DEFAULT_ADAPTIVE), "layer_bands.adaptive")
    require(type(adaptive["split_top"]) is int and 0 <= adaptive["split_top"] <= 32 and
            type(adaptive["max_groups"]) is int and 1 <= adaptive["max_groups"] <= 4096, "invalid adaptive bands")
    calibration = spec.get("calibration", [DEFAULT_CALIBRATION])
    require(isinstance(calibration, list) and calibration, "calibration must be a non-empty list")
    spec["calibration"] = [calibration_entry(item, registry) for item in calibration]
    require(len({item["id"] for item in spec["calibration"]}) == len(spec["calibration"]), "duplicate calibration id")
    evaluation = {**DEFAULT_EVAL, **spec.get("eval", {})}
    known(evaluation, EVAL, "eval")
    evaluation["speed"] = {**DEFAULT_EVAL["speed"], **evaluation["speed"]}
    known(evaluation["speed"], SPEED, "eval.speed")
    require(isinstance(evaluation["corpora"], list) and evaluation["corpora"] and
            isinstance(evaluation["holdout_corpora"], list), "invalid eval corpora")
    eval_names = evaluation["corpora"] + evaluation["holdout_corpora"]
    require(all(isinstance(c, str) and re.fullmatch(r"[a-z0-9-]+", c) for c in eval_names) and
            len(set(eval_names)) == len(eval_names), "eval corpora must have unique IDs across screen and holdout")
    for name in eval_names:
        require(name not in registry or corpora.usable(registry[name], "eval"),
                f"{name} is a calibration-only corpus and cannot score candidates")
    require(type(evaluation["ctx"]) is int and 128 <= evaluation["ctx"] <= 32768 and
            type(evaluation["screen_chunks"]) is int and evaluation["screen_chunks"] >= 4 and
            type(evaluation["mid_chunks"]) is int and evaluation["mid_chunks"] >= 0 and
            type(evaluation["full_chunks"]) is int and evaluation["full_chunks"] >= 0 and
            type(evaluation["tokens"]) is int and evaluation["tokens"] >= 16_384, "invalid eval sizes")
    long_ctx = evaluation["long_ctx"]
    if long_ctx is not None:
        known(long_ctx, {"ctx", "chunks"}, "eval.long_ctx")
        require(type(long_ctx.get("ctx")) is int and evaluation["ctx"] < long_ctx["ctx"] <= 131072 and
                type(long_ctx.get("chunks")) is int and 1 <= long_ctx["chunks"] <= 256,
                "eval.long_ctx needs a ctx above eval.ctx and 1-256 chunks")
    speed = evaluation["speed"]
    int_list(speed["prompts"], "speed.prompts", 1)
    int_list(speed["depths"], "speed.depths", 0)
    require(type(speed["tokens"]) is int and speed["tokens"] >= 16 and
            type(speed["repetitions"]) is int and 3 <= speed["repetitions"] <= 30, "invalid speed settings")
    spec["eval"] = evaluation
    corpora.require_unbiased(eval_names, [n for c in spec["calibration"] for n in c["corpora"]], registry)
    budget = {**DEFAULT_BUDGET, **spec.get("budget", {})}
    known(budget, BUDGET, "budget")
    require(type(budget["max_trials"]) is int and 1 <= budget["max_trials"] <= 10000 and
            budget["nodes_per_trial"] in (1, 2, 4) and type(budget["keep_gguf"]) is int and budget["keep_gguf"] >= 1 and
            type(budget["refine_trials"]) is int and budget["refine_trials"] >= 0 and
            type(budget["split_quantize"]) is bool and
            set(budget["sensitivity_types"]) <= set(ggml.TYPES), "invalid budget")
    spec["budget"] = budget
    if spec["model"] == "minimax-m3-1-flash":
        require(ggml.SUB_Q3.isdisjoint(budget["sensitivity_types"]), "MiniMax weights must use Q3 or higher")
    win = {**DEFAULT_WIN, **spec.get("win", {})}
    known(win, WIN, "win")
    slack = win["size_slack_pct"]
    require((slack is None or (number(slack) and 0 <= slack <= 5)) and number(win["z"]) and
            0 < win["z"] <= 5 and all(type(win[k]) is bool for k in
                                       ("top_p_no_worse", "worst_corpus_no_worse", "long_ctx_no_worse",
                                        "all_speed_cells_no_worse")) and
            all(win[k] is None or (number(win[k]) and -50 <= win[k] <= 0)
                for k in ("decode_floor_pct", "prefill_floor_pct")) and
            (win["kld_p99_tolerance_pct"] is None or
             (number(win["kld_p99_tolerance_pct"]) and 0 <= win["kld_p99_tolerance_pct"] <= 50)), "invalid win rule")
    spec["win"] = win
    require(spec.setdefault("preset", None) is None or
            (isinstance(spec["preset"], str) and re.fullmatch(r"auto|[a-z0-9][a-z0-9_-]{0,47}", spec["preset"])),
            "preset must be auto or a preset name")
    require(spec.setdefault("priors", None) in (None, "auto"), "priors must be auto or absent")
    spec["explicit"] = explicit
    spec["path"] = str(path)
    return spec


def validate_groups(groups, palette):
    require(isinstance(groups, list), "groups must be a list")
    for group in groups:
        known(group, {"id", "pattern", "banded", "types"}, "group")
        require(GROUP_ID.fullmatch(group.get("id", "")) and isinstance(group.get("pattern"), str),
                "group needs an id and a regex pattern")
        re.compile(group["pattern"])
        require(type(group.get("banded", False)) is bool, "group banded must be a boolean")
        require(set(group.get("types", palette)) <= set(ggml.TYPES), f"{group['id']}: unknown type")
    require(len({group["id"] for group in groups}) == len(groups), "duplicate group id")


# ---------------------------------------------------------------- presets


def preset_path(name):
    return ASSETS / "searches" / "presets" / f"{name}.json"


def load_preset(name):
    data = read_json(preset_path(name))
    known(data, {"schema", "architectures", "groups", "type_palette", "layer_bands", "global_types", "note"},
          f"preset {name}")
    require(data.get("schema") == 1, f"preset {name}: unsupported schema")
    palette = data.get("type_palette", list(DEFAULT_PALETTE))
    validate_groups(data.get("groups", []), palette)
    global_types = data.get("global_types", {})
    require(isinstance(global_types, dict) and all(isinstance(v, list) and set(v) <= set(ggml.TYPES)
                                                   for v in global_types.values()), f"preset {name}: invalid global_types")
    return data


def resolve_preset(spec, architecture, tensor_names):
    """Pick the preset for an architecture: an explicit name, presets/<arch>.json, moe or dense."""
    choice = spec.get("preset")
    if choice is None:
        return None
    if choice != "auto":
        return choice
    if architecture and re.fullmatch(r"[a-z0-9_-]+", architecture) and preset_path(architecture).is_file():
        return architecture
    if any("_exps." in name for name in tensor_names):
        return "moe"
    return "dense"


def apply_preset(spec, name):
    """Merge a preset under the spec: explicit spec keys win, preset groups come after spec groups."""
    if name is None:
        return spec
    preset = load_preset(name)
    merged = dict(spec)
    explicit = set(spec.get("explicit", ()))
    if "type_palette" not in explicit and "type_palette" in preset:
        merged["type_palette"] = list(preset["type_palette"])
    if "layer_bands" not in explicit and "layer_bands" in preset:
        merged["layer_bands"] = {**spec["layer_bands"], **preset["layer_bands"]}
    taken = {group["id"] for group in spec["groups"]}
    merged["groups"] = [*spec["groups"], *(g for g in preset.get("groups", []) if g["id"] not in taken)]
    merged["global_types"] = preset.get("global_types", {})
    merged["preset_applied"] = name
    return merged
