"""Load and validate quantization search specs (``searches/<model>.json``)."""

from pathlib import Path, PurePosixPath
import re

from ..common import ASSETS, read_json, require
from . import ggml

SEARCH_ID = re.compile(r"[a-z0-9][a-z0-9-]{1,48}")
REF_ID = re.compile(r"[a-z0-9][a-z0-9._-]{1,63}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
GROUP_ID = re.compile(r"[a-z0-9][a-z0-9_]{0,47}")
REFERENCE_KINDS = ("publisher", "unsloth", "community", "halo")
CALIBRATIONS = ("synthetic-v1", "chat-v1", "mixed-v1")
TOP = {"schema", "model", "recipe", "references", "size_grid_gib", "type_palette", "groups",
       "layer_bands", "calibration", "eval", "budget"}
EVAL = {"corpora", "ctx", "screen_chunks", "full_chunks", "speed"}
SPEED = {"prompts", "tokens", "depths", "repetitions"}
BUDGET = {"max_trials", "nodes_per_trial", "keep_gguf", "sensitivity_types", "refine_trials"}
DEFAULT_EVAL = {"corpora": ["wikipedia-en", "wikipedia-ko", "code", "chat"], "ctx": 512,
                "screen_chunks": 32, "full_chunks": 0,
                "speed": {"prompts": [512], "tokens": 128, "depths": [0, 4096], "repetitions": 5}}
DEFAULT_BUDGET = {"max_trials": 400, "nodes_per_trial": 1, "keep_gguf": 16,
                  "sensitivity_types": ["q8_0", "q3_k"], "refine_trials": 120}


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


def reference(item):
    known(item, {"id", "kind", "repo", "revision", "files", "note"}, "reference")
    require(REF_ID.fullmatch(item.get("id", "")) and item.get("kind") in REFERENCE_KINDS, "invalid reference id or kind")
    require(REPO.fullmatch(item.get("repo", "")) and REVISION.fullmatch(item.get("revision", "")),
            f"{item['id']}: reference needs an immutable repo and revision")
    files = item.get("files")
    require(isinstance(files, list) and 1 <= len(files) <= 100, f"{item['id']}: invalid file list")
    for entry in files:
        known(entry, {"path", "bytes", "sha256"}, "reference file")
        path = PurePosixPath(entry.get("path", ""))
        require(str(path) == entry["path"] and not path.is_absolute() and ".." not in path.parts and
                path.suffix in (".gguf", ".gguf_file") and type(entry.get("bytes")) is int and entry["bytes"] > 0 and
                SHA256.fullmatch(entry.get("sha256", "")), f"{item['id']}: invalid file lock")
    return item


def load(name):
    """Return a validated spec with defaults applied."""
    path = path_for(name)
    spec = read_json(path)
    known(spec, TOP, "search spec")
    require(spec.get("schema") == 1 and SEARCH_ID.fullmatch(spec.get("model", "")), "invalid spec schema or model")
    spec.setdefault("recipe", spec["model"])
    require(SEARCH_ID.fullmatch(spec["recipe"]), "invalid recipe ID")
    references = [reference(item) for item in spec.get("references", [])]
    require(references, "a search needs at least one reference GGUF to beat")
    require(len({item["id"] for item in references}) == len(references), "duplicate reference id")
    grid = spec.setdefault("size_grid_gib", [])
    require(isinstance(grid, list) and all(isinstance(v, (int, float)) and 0.5 <= v <= 440 for v in grid),
            "size_grid_gib must list sizes between 0.5 and 440 GiB")
    palette = spec.setdefault("type_palette", list(ggml.GFX1151_FAST))
    require(isinstance(palette, list) and len(palette) >= 2 and len(set(palette)) == len(palette) and
            all(name in ggml.TYPES and name not in ("f32", "f16", "bf16") for name in palette),
            "type_palette needs at least two distinct quantized GGML types")
    groups = spec.setdefault("groups", [])
    require(isinstance(groups, list), "groups must be a list")
    for group in groups:
        known(group, {"id", "pattern", "banded", "types"}, "group")
        require(GROUP_ID.fullmatch(group.get("id", "")) and isinstance(group.get("pattern"), str),
                "group needs an id and a regex pattern")
        re.compile(group["pattern"])
        require(type(group.get("banded", False)) is bool, "group banded must be a boolean")
        require(set(group.get("types", palette)) <= set(ggml.TYPES), f"{group['id']}: unknown type")
    require(len({group["id"] for group in groups}) == len(groups), "duplicate group id")
    bands = spec.setdefault("layer_bands", {"edge": 2, "split": 4})
    known(bands, {"edge", "split"}, "layer_bands")
    require(type(bands.get("edge", 0)) is int and 0 <= bands.get("edge", 0) <= 8 and
            type(bands.get("split", 1)) is int and 1 <= bands.get("split", 1) <= 16, "invalid layer bands")
    calibration = spec.setdefault("calibration", ["synthetic-v1"])
    require(isinstance(calibration, list) and calibration and set(calibration) <= set(CALIBRATIONS) and
            len(set(calibration)) == len(calibration), f"calibration must be drawn from {', '.join(CALIBRATIONS)}")
    evaluation = {**DEFAULT_EVAL, **spec.get("eval", {})}
    known(evaluation, EVAL, "eval")
    evaluation["speed"] = {**DEFAULT_EVAL["speed"], **evaluation["speed"]}
    known(evaluation["speed"], SPEED, "eval.speed")
    require(isinstance(evaluation["corpora"], list) and evaluation["corpora"] and
            all(re.fullmatch(r"[a-z0-9-]+", c) for c in evaluation["corpora"]), "invalid eval corpora")
    require(type(evaluation["ctx"]) is int and 128 <= evaluation["ctx"] <= 32768 and
            type(evaluation["screen_chunks"]) is int and evaluation["screen_chunks"] >= 4 and
            type(evaluation["full_chunks"]) is int and evaluation["full_chunks"] >= 0, "invalid eval sizes")
    speed = evaluation["speed"]
    int_list(speed["prompts"], "speed.prompts", 1)
    int_list(speed["depths"], "speed.depths", 0)
    require(type(speed["tokens"]) is int and speed["tokens"] >= 16 and
            type(speed["repetitions"]) is int and 3 <= speed["repetitions"] <= 30, "invalid speed settings")
    spec["eval"] = evaluation
    budget = {**DEFAULT_BUDGET, **spec.get("budget", {})}
    known(budget, BUDGET, "budget")
    require(type(budget["max_trials"]) is int and 1 <= budget["max_trials"] <= 10000 and
            budget["nodes_per_trial"] in (1, 2, 4) and type(budget["keep_gguf"]) is int and budget["keep_gguf"] >= 1 and
            type(budget["refine_trials"]) is int and budget["refine_trials"] >= 0 and
            set(budget["sensitivity_types"]) <= set(ggml.TYPES), "invalid budget")
    spec["budget"] = budget
    spec["path"] = str(path)
    return spec
