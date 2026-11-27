"""Validate catalog inputs and stage immutable model files for the appliance."""
import hashlib
import json
import math
import mmap
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

GIB = 1024 ** 3
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
MODEL_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,79}")
QWEN3_EMBEDDING_DIMENSIONS = {
    "qwen3-embedding-0.6b": 1024,
    "qwen3-embedding-4b": 2560,
    "qwen3-embedding-8b": 4096,
}
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
LAZY_ARCHITECTURES = {"qwen4exp", "deepseek41"}
LAZY_TABLE = "per_layer_token_embd.weight"
# GGML block geometry from the pinned llama.cpp GGUF constants.
BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
    11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8),
    28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54),
    35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18),
    42: (64, 18), 43: (1, 1),
}
FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def aligned(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def row_size(columns, kind):
    block, size = BLOCKS[kind]
    require(columns >= 0 and columns % block == 0, "invalid GGML block geometry")
    return columns // block * size


class GGUF:
    def __init__(self, stream, size, *, include_shapes=False):
        self.stream = stream
        self.limit = min(size, 128 * 1024 * 1024)
        require(self.read(4) == b"GGUF" and self.number("I") == 3, "expected little-endian GGUF v3")
        tensor_count, field_count = self.number("Q"), self.number("Q")
        require(tensor_count <= 200_000 and field_count <= 100_000, "GGUF header counts out of range")
        self.fields = {}
        keys = set()
        for _ in range(field_count):
            key = self.string()
            require(key not in keys, f"duplicate GGUF field {key}")
            keys.add(key)
            value_type = self.number("I")
            self.fields[key] = self.value(value_type, keep=not (
                key.startswith("tokenizer.") or key == "deepseek41.engram.token_map"))
        require(tensor_count or (self.fields.get("split.no") == 0 and
                                self.fields.get("split.count", 0) > 1), "GGUF has no tensors")
        alignment = self.fields.get("general.alignment", 32)
        require(positive(alignment) and alignment <= 16384 and not alignment & (alignment - 1), "invalid GGUF alignment")
        tensors = {}
        self.tensor_shapes = {}
        ranges = []
        for _ in range(tensor_count):
            name = self.string()
            dimensions = self.number("I")
            require(name not in tensors and 0 < dimensions <= 4, "invalid or duplicate GGUF tensor")
            shape = [self.number("Q") for _ in range(dimensions)]
            kind, offset = self.number("I"), self.number("Q")
            require(all(shape) and kind in BLOCKS and offset % alignment == 0, f"invalid GGUF tensor {name}")
            length = row_size(shape[0], kind) * math.prod(shape[1:])
            tensors[name] = length
            if include_shapes:
                self.tensor_shapes[name] = shape, kind
            ranges.append((offset, offset + length))
        data_start = aligned(stream.tell(), alignment)
        end = 0
        for start, stop in sorted(ranges):
            require(start >= end and data_start + stop <= size, "overlapping or truncated GGUF tensor payload")
            end = stop
        self.tensor_sizes = tensors

    def read(self, count):
        require(0 <= count <= self.limit - self.stream.tell(), "GGUF header exceeds bounds")
        raw = self.stream.read(count)
        require(len(raw) == count, "truncated GGUF header")
        return raw

    def skip(self, count):
        require(0 <= count <= self.limit - self.stream.tell(), "GGUF field exceeds bounds")
        self.stream.seek(count, 1)

    def number(self, form):
        return struct.unpack("<" + form, self.read(struct.calcsize("<" + form)))[0]

    def string(self, keep=True):
        size = self.number("Q")
        if keep:
            require(size <= 1024 * 1024, "GGUF string exceeds bounds")
            return self.read(size).decode("utf-8")
        self.skip(size)
        return None

    def value(self, value_type, keep=True):
        if value_type in FORMATS:
            return self.number(FORMATS[value_type])
        if value_type == 8:
            return self.string(keep)
        require(value_type == 9, "unsupported GGUF metadata type")
        kind, count = self.number("I"), self.number("Q")
        require(kind in FORMATS or kind == 8, "unsupported GGUF array type")
        require(count <= 4_000_000, "GGUF array count exceeds bounds")
        if kind in FORMATS and not keep:
            self.skip(count * struct.calcsize("<" + FORMATS[kind]))
            return None
        if not keep:
            for _ in range(count):
                self.value(kind, keep=False)
            return None
        require(count <= 32_768, "GGUF metadata array too large")
        return [self.value(kind) for _ in range(count)]


def normalize_path(value, *, suffixes=(".gguf",)):
    require(isinstance(value, str) and value and not any(ord(c) < 32 for c in value), "invalid artifact path")
    path = PurePosixPath(value)
    require(not path.is_absolute() and ".." not in path.parts and str(path) == value and
            path.suffix in suffixes and "\\" not in value, "invalid GGUF artifact path")
    return path


def validate(manifest, nodes, allow_candidate=False):
    require(isinstance(manifest, dict) and nodes in (1, 2, 3, 4) and
            type(manifest.get("schema")) is int and manifest["schema"] == 1 and
            type(manifest.get("nodes")) is int and manifest["nodes"] == nodes,
            "unknown manifest schema or node tier")
    models = manifest.get("models")
    require(isinstance(models, list) and 1 <= len(models) <= 32 and
            all(isinstance(model, dict) for model in models) and
            any(model.get("kind") == "generation" for model in models),
            "expected at least one generation profile and up to three Qwen3 embedding profiles")
    names = set()
    generation = set()
    for model in models:
        name = model.get("id")
        require(isinstance(name, str) and name not in names, "invalid or duplicate model ID")
        names.add(name)
        if model.get("kind") == "generation":
            require(MODEL_ID.fullmatch(name) and name not in QWEN3_EMBEDDING_DIMENSIONS,
                    "invalid generation model ID")
            require(model.get("optional", False) is False, "generation profile must load by default")
            require(model.get("placement", "pooled") in ("head", "pooled"), "invalid generation placement")
            require(model.get("reasoning", "auto") in ("auto", "on", "off"), "invalid generation reasoning mode")
            generation.add(name)
        else:
            require(model.get("kind") == "embedding" and name in QWEN3_EMBEDDING_DIMENSIONS,
                    "unsupported model profile. Select a catalog revision with only generation and Qwen3 embeddings")
            require(type(model.get("dimensions")) is int and model["dimensions"] == QWEN3_EMBEDDING_DIMENSIONS[name],
                    f"{name}: invalid embedding dimensions")
            require(type(model.get("slots")) is int and model["slots"] == 1,
                    f"{name}: embedding models require one head-local slot")
            optional = name != "qwen3-embedding-0.6b"
            require(model.get("optional", False) is optional,
                    f"{name}: only the 0.6B embedding profile loads by default")
            require("kv_layout" not in model, f"{name}: Qwen3 embedding KV must use GGUF geometry")
            require(not any(key in model for key in ("placement", "lazy_table", "lazy_table_bytes", "reasoning")),
                    f"{name}: embeddings use head-local resident weights")
    if len(generation) > 1 or "default_generation" in manifest:
        default = manifest.get("default_generation")
        require(isinstance(default, str) and default in generation, "default_generation must name a generation profile")
    require(manifest.get("status") == "qualified" or
            (allow_candidate and manifest.get("status") == "candidate"), "catalog tier is not qualified")
    reserves = manifest.get("reserve_gib")
    require(isinstance(reserves, list) and len(reserves) == nodes and all(positive(n) for n in reserves),
            "missing per-node runtime reserves")
    for model in models:
        validate_model_lock(model)
    return manifest


def verify_tier_roster(path, proposed, name):
    with path.open("rb") as stream:
        raw = stream.read(1_048_577)
    require(0 < len(raw) <= 1_048_576, f"{name}: invalid published tier size")
    current = validate(json.loads(raw), proposed["nodes"], allow_candidate=True)
    removed = {model["id"] for model in current["models"]} - {model["id"] for model in proposed["models"]}
    require(not removed, f"{name}: update would remove published models: {', '.join(sorted(removed))}; "
            "start from the manifests at the pinned catalog parent")


def validate_model_lock(model):
    require(positive(model.get("context")) and model["context"] % 256 == 0 and
            positive(model.get("slots")) and model["slots"] <= 32, "invalid context or slot count")
    if "reasoning_budget_tokens" in model:
        budget = model["reasoning_budget_tokens"]
        require(model.get("kind") == "generation" and type(budget) is int and 0 <= budget < model["context"],
                "reasoning token budget must be a nonnegative integer below the generation context")
    if "prompt_cache_ram_mib" in model:
        budget = model["prompt_cache_ram_mib"]
        require(model.get("kind") == "generation" and type(budget) is int and budget == 0,
                "prompt_cache_ram_mib must be the integer 0 on a generation profile")
    require(model.get("cache") in ("f16", "q8_0"), "unsupported KV cache type")
    kv = model.get("kv_bytes")
    require(kv is None or positive(kv), "invalid model KV budget")
    files = model.get("files")
    require(isinstance(files, list) and files and len(files) <= 100, "invalid file count")
    for item in files:
        require(isinstance(item, dict), "invalid file lock")
        normalize_path(item.get("path"))
        digest = item.get("sha256")
        require(positive(item.get("bytes")) and isinstance(digest, str) and SHA256.fullmatch(digest),
                "invalid file lock")
        if "repo" in item or "revision" in item:
            repo, revision = item.get("repo"), item.get("revision")
            require(isinstance(repo, str) and REPO.fullmatch(repo) and
                    isinstance(revision, str) and REVISION.fullmatch(revision),
                    "upstream weights need an immutable lock")
            if "source_path" in item:
                normalize_path(item["source_path"], suffixes=(".gguf", ".gguf_file"))
        else:
            require("source_path" not in item, "source_path requires an immutable upstream repo and revision")
            require(item["path"].startswith("weights/"), "catalog weights must be under weights/")
    names = [PurePosixPath(item["path"]).name for item in files]
    if len(names) > 1 or SHARD.fullmatch(names[0]):
        first = SHARD.fullmatch(names[0])
        require(first and names == [f"{first[1]}-{i:05d}-of-{len(names):05d}.gguf"
                                    for i in range(1, len(names) + 1)], "incomplete, unordered or mixed GGUF shards")
    require(all(re.fullmatch(r"[A-Za-z0-9_.-]+\.gguf", filename) for filename in names), "invalid local filename")
    lazy = model.get("lazy_table", False)
    require(type(lazy) is bool and ((lazy and positive(model.get("lazy_table_bytes")) and
            model["lazy_table_bytes"] < sum(item["bytes"] for item in files)) or
            (not lazy and "lazy_table_bytes" not in model)), "invalid lazy lookup table budget")


def select_models(manifest, optional_embeddings, generation_id="", generation_ids=""):
    requested = optional_embeddings.split(",") if optional_embeddings else []
    require(len(requested) == len(set(requested)), "duplicate ID in HALO_OPTIONAL_EMBEDDINGS")
    optional_ids = {model["id"] for model in manifest["models"] if model.get("optional")}
    unknown = set(requested) - optional_ids
    require(not unknown, "HALO_OPTIONAL_EMBEDDINGS must contain only optional model IDs from the active catalog. "
            f"Invalid IDs: {', '.join(map(repr, sorted(unknown)))}")
    generations = [model["id"] for model in manifest["models"] if model["kind"] == "generation"]
    if generation_ids:
        selected = generation_ids.split(",")
        require(len(selected) == len(set(selected)), "duplicate ID in HALO_GENERATION_MODELS")
        default = generation_id or selected[0]
        require(default in selected, "HALO_GENERATION_MODEL must be in HALO_GENERATION_MODELS")
    else:
        default = generation_id or manifest.get("default_generation", generations[0])
        selected = [default]
    unknown_generations = set(selected) - set(generations)
    require(not unknown_generations, "generation selection contains IDs outside the active catalog: "
            + ", ".join(map(repr, sorted(unknown_generations))))
    active = set(selected) | set(requested)
    models = [model for model in manifest["models"] if model["id"] in active or
              (model["kind"] == "embedding" and not model.get("optional"))]
    result = {**manifest, "models": models}
    if "default_generation" in result:
        result["default_generation"] = default
    return result


def resident_model_bytes(model):
    """Count locked weight bytes charged against the GPU memory budget."""
    return sum(item["bytes"] for item in model["files"]) - model.get("lazy_table_bytes", 0)


def generation_split_gib(node_gib, reserve_gib, embedding_bytes):
    """Return the weight and KV budget per node, in deployment order."""
    require(node_gib and len(node_gib) == len(reserve_gib) and all(positive(size) for size in node_gib)
            and node_gib[0] == max(node_gib), "GTT capacity must be head-first and match the node tier")
    budgets = [capacity - reserve for capacity, reserve in zip(node_gib, reserve_gib)]
    require(min(budgets) > 0, "no usable GTT after runtime reserves")
    budgets[0] -= aligned(embedding_bytes, GIB) // GIB
    require(budgets[0] > 0, "insufficient head GTT after reserving selected embedding weights and KV")
    return budgets


class HFRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("artifact redirect must use HTTPS")
        next_request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if next_request:
            next_request.remove_header("Authorization")
            authorization = req.get_header("Authorization")
            if authorization and _hf_origin(req.full_url) and _hf_origin(next_request.full_url):
                next_request.add_unredirected_header("Authorization", authorization)
        return next_request


def _hf_origin(url):
    parts = urlsplit(url)
    return (parts.scheme == "https" and parts.hostname == "huggingface.co" and
            parts.port in (None, 443) and parts.username is None and parts.password is None)


def remote_file(repo, revision, name, token="", *, offset=0):
    require(REPO.fullmatch(repo) and REVISION.fullmatch(revision), "invalid Hugging Face repo or immutable revision")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(name)}"
    request = Request(url, headers={"Accept-Encoding": "identity"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return build_opener(HFRedirect()).open(request, timeout=60)
    except HTTPError as exc:
        raise ValueError(f"Hugging Face returned HTTP {exc.code} for {repo}/{name}") from None


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest_file_direct(path, *, expected=None):
    require(hasattr(os, "O_DIRECT") and hasattr(os, "preadv"), "direct cache verification requires Linux direct I/O")
    try:
        flags = os.O_RDONLY | os.O_DIRECT
        if expected is not None:
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags)
        try:
            before = os.fstat(fd)
            if expected is not None:
                require(os.path.samestat(before, expected) and before.st_size == expected.st_size and
                        before.st_ctime_ns == expected.st_ctime_ns, f"{path.name}: partial changed before verification")
            size = before.st_size
            digest = hashlib.sha256()
            block = 4 * 1024**2
            # A shared mmap gives preadv a page-aligned buffer, including at EOF.
            with mmap.mmap(-1, block, flags=mmap.MAP_SHARED) as buffer, memoryview(buffer) as view:
                for offset in range(0, size, block):
                    count = os.preadv(fd, [view], offset)
                    require(count == min(block, size - offset), f"{path.name}: short read during direct verification")
                    digest.update(view[:count])
            after = os.fstat(fd)
            require((after.st_size, after.st_ctime_ns) == (size, before.st_ctime_ns),
                    f"{path.name}: cached blob changed during direct verification")
            return digest.hexdigest()
        finally:
            os.close(fd)
    except OSError as exc:
        raise ValueError(f"{path.name}: direct cache verification failed: {exc.strerror or exc}") from exc


def _download_header(response, name):
    values = response.headers.get_all(name, [])
    require(len(values) <= 1, f"duplicate artifact {name} header")
    return values[0].strip() if values else None


def _download_tail(response, stream, offset, size, filename):
    encoding = _download_header(response, "Content-Encoding")
    require(encoding is None or encoding.lower() == "identity", "encoded artifact response")
    content_range = _download_header(response, "Content-Range")
    if response.status == 200:
        require(content_range is None, "unexpected Content-Range for full artifact")
        start = 0
    else:
        require(response.status == 206 and offset > 0 and
                content_range == f"bytes {offset}-{size - 1}/{size}", "invalid artifact Content-Range")
        start = offset
    remaining = size - start
    content_length = _download_header(response, "Content-Length")
    require(content_length is None or
            (re.fullmatch(r"[0-9]+", content_length) and int(content_length) == remaining),
            "artifact Content-Length does not match locked range")

    stream.seek(start)
    if start == 0:
        stream.truncate()
    try:
        while remaining:
            chunk = response.read(min(8 * 1024 * 1024, remaining))
            require(chunk, f"truncated download {filename}")
            if len(chunk) > remaining:
                stream.truncate(start)
                raise ValueError(f"download exceeded locked size {filename}")
            stream.write(chunk)
            remaining -= len(chunk)
        if response.read(1):
            stream.truncate(start)
            raise ValueError(f"download exceeded locked size {filename}")
    finally:
        stream.flush()
        os.fsync(stream.fileno())


def _stage_blob(blob, item, repo, revision, token, offline, *, verify_mode):
    temp = blob.with_suffix(".part")
    filename = PurePosixPath(item["path"]).name
    size = item["bytes"]
    try:
        partial = temp.lstat()
    except FileNotFoundError:
        partial = None
        offset = 0
    else:
        require(stat.S_ISREG(partial.st_mode) and partial.st_nlink == 1,
                f"invalid partial artifact {filename}")
        offset = partial.st_size
        if offset > size:
            require(not offline, f"missing offline artifact {filename}")
            temp.unlink()
            partial = None
            offset = 0
    if offset < size:
        require(not offline, f"missing offline artifact {filename}")
        require(shutil.disk_usage(blob.parent).free >= size - offset + 20 * GIB,
                "insufficient model cache disk space")

    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if partial is None:
        flags |= os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(temp, flags, 0o600), "r+b") as stream:
        current = os.fstat(stream.fileno())
        require(stat.S_ISREG(current.st_mode) and current.st_nlink == 1 and current.st_size == offset and
                (partial is None or os.path.samestat(current, partial)),
                f"partial artifact {filename} changed during staging")
        if offset < size:
            with remote_file(item.get("repo", repo), item.get("revision", revision),
                             item.get("source_path", item["path"]), token, offset=offset) as response:
                _download_tail(response, stream, offset, size, filename)
        finished = os.fstat(stream.fileno())
        require(finished.st_size == size, f"download size mismatch {filename}")
        if verify_mode == "direct":
            digest = _digest_file_direct(temp, expected=finished)
        else:
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        valid = digest == item["sha256"]
        if valid and offset == size:
            os.fsync(stream.fileno())
        observed = temp.lstat()
        require(os.path.samestat(observed, finished) and observed.st_size == size and
                (os.name == "nt" or observed.st_ctime_ns == finished.st_ctime_ns),
                f"partial artifact {filename} changed during verification")
    if not valid:
        temp.unlink()
        raise ValueError(f"download hash mismatch {filename}")
    temp.replace(blob)


def inspect_model(model, root, verify_hash=True):
    fields = None
    tensor_names = set()
    expected_total = None
    lazy_bytes = None
    for index, item in enumerate(model["files"]):
        file = root / PurePosixPath(item["path"]).name
        require(file.stat().st_size == item["bytes"], f"{file.name}: size mismatch")
        if verify_hash:
            require(digest_file(file) == item["sha256"], f"{file.name}: SHA-256 mismatch")
        with file.open("rb") as stream:
            gguf = GGUF(stream, item["bytes"])
        if fields is None:
            fields = gguf.fields
            expected_total = fields.get("split.tensors.count")
        count = len(model["files"])
        if count > 1:
            require(gguf.fields.get("split.no") == index and gguf.fields.get("split.count") == count,
                    f"{file.name}: GGUF split metadata mismatch")
        else:
            require(not SHARD.fullmatch(file.name) or gguf.fields.get("split.count") == 1,
                    f"{file.name}: GGUF split metadata mismatch")
        require(not tensor_names.intersection(gguf.tensor_sizes), f"{file.name}: duplicate tensor across shards")
        if LAZY_TABLE in gguf.tensor_sizes:
            lazy_bytes = gguf.tensor_sizes[LAZY_TABLE]
        tensor_names.update(gguf.tensor_sizes)
    if len(model["files"]) > 1:
        require(expected_total == len(tensor_names), "GGUF shard tensor count mismatch")
    if model.get("lazy_table"):
        require(fields.get("general.architecture") in LAZY_ARCHITECTURES and
                lazy_bytes == model["lazy_table_bytes"], f"{model['id']}: lazy lookup table size or architecture mismatch")
    return kv_bytes(model, fields)


def kv_bytes(model, fields):
    arch = fields.get("general.architecture", "")
    require(isinstance(arch, str) and arch, "GGUF architecture missing")
    if model["kind"] == "embedding":
        require(arch == "qwen3", f"{model['id']}: expected a Qwen3 embedding GGUF")
        dimensions = fields.get("qwen3.embedding_length")
        output = fields.get("qwen3.embedding_length_out", 0)
        require(type(dimensions) is int and dimensions == model["dimensions"] and
                type(output) is int and output in (0, dimensions),
                f"{model['id']}: GGUF embedding output dimensions do not match the profile")
        pooling = fields.get("qwen3.pooling_type")
        require(type(pooling) is int and pooling == 3 and fields.get("qwen3.attention.causal", True) is True,
                f"{model['id']}: expected causal attention and LAST pooling")
    prefix = arch + "."
    layers = fields.get(prefix + "block_count")
    limit = fields.get(prefix + "context_length")
    require(positive(layers) and positive(limit) and model["context"] <= limit, "invalid GGUF layer or context geometry")
    kind = 8 if model["cache"] == "q8_0" else 1
    # Complex architectures use per-layer widths and allocated cell counts from
    # the pinned backend receipt. Entries cover only layers owning KV tensors.
    if model["kind"] == "generation" and "kv_layout" in model:
        layout = model["kv_layout"]
        require(isinstance(layout, list) and len(layout) <= layers and layout, "invalid explicit KV layout")
        seen = set()
        total = 0
        for entry in layout:
            layer = entry["layer"]
            cells, k, v = (entry[key] for key in ("cells", "k", "v"))
            require(type(layer) is int and 0 <= layer < layers and layer not in seen and positive(cells) and
                    (positive(k) or positive(v)) and
                    type(k) is int and type(v) is int and min(k, v) >= 0, "invalid KV layer")
            seen.add(layer)
            total += cells * (row_size(k, kind) + row_size(v, kind))
        return total
    if arch == "gemma4":
        attention = prefix + "attention."
        shared = fields.get(attention + "shared_kv_layers", 0)
        window = fields.get(attention + "sliding_window")
        pattern = fields.get(attention + "sliding_window_pattern")
        heads = fields.get(attention + "head_count_kv")
        if positive(heads):
            heads = [heads] * layers
        require(type(shared) is int and 0 <= shared <= layers - 2 and positive(window) and
                isinstance(pattern, list) and len(pattern) == layers and all(type(x) is bool for x in pattern) and
                isinstance(heads, list) and len(heads) == layers and all(map(positive, heads)),
                "invalid Gemma 4 KV geometry")
        total = 0
        for layer in range(layers - shared):
            suffix = "_swa" if pattern[layer] else ""
            k = fields.get(attention + "key_length" + suffix)
            v = fields.get(attention + "value_length" + suffix)
            require(positive(k) and positive(v), "missing Gemma 4 head dimensions")
            # Match the pinned non-unified sliding-window allocator and
            # the wrapper's 256-token microbatch, for every active slot.
            cells = aligned(min(model["context"], window + 256), 256) if suffix else model["context"]
            total += cells * (row_size(k * heads[layer], kind) + row_size(v * heads[layer], kind))
        return total * model["slots"]
    if arch == "inkling2_loop":
        attention = prefix + "attention."
        loop = prefix + "loop."
        start, end, passes = (fields.get(loop + key) for key in ("start", "end", "count"))
        varying = fields.get(loop + "varying", False)
        block = fields.get(prefix + "attn_res.block_size")
        require(type(varying) is bool and all(map(positive, (start, end, passes, block, fields.get(loop + "gate_rank"))))
                and (varying or passes >= 2) and start < end <= layers and start % block == end % block == 0
                and layers + (passes - 1) * (end - start) <= 512 and not fields.get(prefix + "nextn_predict_layers"),
                "invalid Inkling loop geometry")
        window = fields.get(attention + "sliding_window")
        pattern = fields.get(attention + "sliding_window_pattern")
        heads = fields.get(attention + "head_count_kv")
        if positive(heads):
            heads = [heads] * layers
        require(positive(window) and isinstance(pattern, list) and len(pattern) == layers
                and all(type(value) is bool for value in pattern) and isinstance(heads, list)
                and len(heads) == layers and all(map(positive, heads)), "invalid Inkling KV geometry")
        k, v = (fields.get(attention + key) for key in ("key_length", "value_length"))
        k_swa, v_swa = (fields.get(attention + key, fallback)
                        for key, fallback in (("key_length_swa", k), ("value_length_swa", v)))
        require(all(map(positive, (k, v, k_swa, v_swa))), "invalid Inkling head dimensions")
        full = aligned(model["context"], 256)
        sliding = aligned(min(full, window + 256), 256)
        per_layer = [
            (sliding * (row_size(k_swa * count, kind) + row_size(v_swa * count, kind)) if use_swa
             else full * (row_size(k * count, kind) + row_size(v * count, kind)))
            for use_swa, count in zip(pattern, heads, strict=True)
        ]
        # Each loop visit shares weights and allocates its own KV slots. The
        # short-convolution state is covered by the separate runtime reserve.
        return model["slots"] * (sum(per_layer) + (passes - 1) * sum(per_layer[start:end]))
    if arch == "minimax-m3":
        attention = prefix + "attention."
        require(not fields.get(attention + "sliding_window") and
                not fields.get(attention + "kv_lora_rank"),
                "MiniMax M3 cache variants require explicit KV geometry")
        heads = fields.get(attention + "head_count_kv")
        if positive(heads):
            heads = [heads] * layers
        k = fields.get(attention + "key_length")
        v = fields.get(attention + "value_length")
        width = fields.get(attention + "indexer.key_length")
        require(all(map(positive, (k, v, width))) and isinstance(heads, list) and
                len(heads) == layers and all(map(positive, heads)),
                "invalid MiniMax M3 head dimensions")
        sparse = fields.get(attention + "indexer.types")
        if sparse is None:
            dense = fields.get(prefix + "leading_dense_block_count", 0)
            require(type(dense) is int and 0 <= dense <= layers, "invalid MiniMax M3 leading layer count")
            sparse = [index >= dense for index in range(layers)]
        if type(sparse) is bool:
            sparse = [sparse] * layers
        require(isinstance(sparse, list) and len(sparse) == layers and all(type(value) is bool for value in sparse),
                "invalid MiniMax M3 indexer mask")
        main = sum(row_size(k * count, kind) + row_size(v * count, kind) for count in heads)
        # The pinned MSA allocator uses one key head and still allocates a value
        # tensor for each indexed layer, even though the sparse graph reads only K.
        index = sum(sparse) * (row_size(width, kind) + row_size(v, kind))
        return aligned(model["context"], 256) * model["slots"] * (main + index)
    if arch in {"qwen35", "qwen4exp"}:
        nextn = fields.get(prefix + "nextn_predict_layers", 0)
        require(type(nextn) is int and 0 <= nextn < layers, "invalid Qwen draft layer count")
        trunk = layers - nextn
        recurrent = fields.get(prefix + "attention.recurrent_layers")
        if type(recurrent) is bool:
            recurrent = [recurrent] * layers
        if recurrent is None:
            interval = fields.get(prefix + "full_attention_interval", 4)
            require(positive(interval), "invalid Qwen full-attention interval")
            recurrent = [(index + 1) % interval != 0 for index in range(layers)]
        require(isinstance(recurrent, list) and len(recurrent) == layers and all(type(x) is bool for x in recurrent),
                "invalid Qwen recurrent-layer mask")
        heads = fields.get(prefix + "attention.head_count_kv")
        if positive(heads):
            heads = [heads] * layers
        k = fields.get(prefix + "attention.key_length")
        v = fields.get(prefix + "attention.value_length")
        require(positive(k) and positive(v) and isinstance(heads, list) and len(heads) == layers and
                all(positive(heads[index]) for index in range(trunk) if not recurrent[index]),
                "invalid Qwen KV head dimensions")
        # The generation context holds attention KV for the trunk's dense layers.
        # Recurrent buffers and an optional MTP context have separate reservations.
        dense = [index for index in range(trunk) if not recurrent[index]]
        per_cell = sum(row_size(k * heads[index], kind) + row_size(v * heads[index], kind) for index in dense)
        if arch == "qwen4exp":
            require(not fields.get(prefix + "attention.sliding_window") and
                    not fields.get(prefix + "attention.kv_lora_rank"),
                    "Qwen Flash Next cache variants require explicit KV geometry")
            width = fields.get(prefix + "attention.indexer.key_length")
            ratios = fields.get(prefix + "attention.compress_ratios", [0] * layers)
            require(positive(width) and isinstance(ratios, list) and len(ratios) == layers and
                    all(type(ratio) is int and ratio >= 0 for ratio in ratios), "invalid Qwen QSA cache geometry")
            # Native QSA allocates its own K-only rows at the same cell count
            # as the dense trunk KV, including two index rows with compression.
            per_cell += len(dense) * row_size(width * (2 if any(ratios) else 1), kind)
        return aligned(model["context"], 256) * model["slots"] * per_cell
    require(not fields.get(prefix + "attention.sliding_window") and
            not fields.get(prefix + "attention.kv_lora_rank") and arch in {"llama", "qwen2", "qwen3", "qwen3moe"},
            "shared, hybrid, sliding-window and MLA layouts require explicit KV geometry")
    heads = fields.get(prefix + "attention.head_count")
    kv_heads = fields.get(prefix + "attention.head_count_kv", heads)
    size = fields.get(prefix + "embedding_length")
    require(all(map(positive, (heads, kv_heads, size))) and size % heads == 0, "invalid GQA geometry")
    k = fields.get(prefix + "attention.key_length", size // heads)
    v = fields.get(prefix + "attention.value_length", size // heads)
    return layers * aligned(model["context"], 256) * model["slots"] * (
        row_size(k * kv_heads, kind) + row_size(v * kv_heads, kind))


def stage(manifest, root, repo, revision, token, offline=False, *, verify_mode="buffered"):
    try:
        import fcntl
    except ImportError:
        fcntl = None

    require(verify_mode in {"buffered", "direct"}, "HALO_CACHE_VERIFY_MODE must be buffered or direct")
    verify_digest = _digest_file_direct if verify_mode == "direct" else digest_file
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths = {}
    manifest_digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    release = root / "releases" / manifest_digest
    release.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        for model in manifest["models"]:
            for item in model["files"]:
                filename = PurePosixPath(item["path"]).name
                model_root = release / model["id"]
                model_root.mkdir(mode=0o700, exist_ok=True)
                blob = root / item["sha256"]
                if blob.exists():
                    require(blob.stat().st_size == item["bytes"] and verify_digest(blob) == item["sha256"],
                            f"cached artifact {filename} failed integrity")
                else:
                    _stage_blob(blob, item, repo, revision, token, offline, verify_mode=verify_mode)
                dest = model_root / filename
                if dest.exists():
                    require(dest.samefile(blob), f"stale staged artifact {dest.name}; use a new cache revision")
                else:
                    os.link(blob, dest)
            calculated = inspect_model(model, model_root, verify_hash=False)
            require(model.get("kv_bytes") == calculated or
                    (manifest["status"] == "candidate" and model.get("kv_bytes") is None),
                    f"{model['id']}: catalog KV byte count does not match GGUF geometry")
            paths[model["id"]] = (model_root, calculated)
    return paths


def load_manifest(nodes):
    repo, revision = os.getenv("HF_REPO", ""), os.getenv("HF_REVISION", "")
    token_path = os.getenv("HF_TOKEN_FILE")
    token = Path(token_path).read_text().strip() if token_path else ""
    path = os.getenv("HALO_MANIFEST_FILE")
    if path:
        raw = Path(path).read_bytes()
    else:
        with remote_file(repo, revision, f"configs/{nodes}-node.json", token) as response:
            raw = response.read(1_048_577)
    require(len(raw) <= 1_048_576, "manifest exceeds 1 MiB")
    manifest = validate(json.loads(raw), nodes, os.getenv("HALO_ALLOW_CANDIDATE") == "1")
    return manifest, repo, revision, token
