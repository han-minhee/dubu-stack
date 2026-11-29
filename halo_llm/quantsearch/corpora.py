"""Pinned calibration and evaluation corpora (``catalog/corpora-lock.json``).

Each registry entry is a public dataset file pinned by revision and SHA-256,
or one of the generators in ``catalog/generate_calibration.py``. Documents
are rendered with the model's own chat template, selected deterministically,
and fingerprinted, so a search can prove that no evaluation document or prompt
also appears in a calibration corpus.
"""

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from ..common import ASSETS, IN_WHEEL, identity, read_json, require

if IN_WHEEL:
    from .._assets.catalog import generate_calibration
else:
    from catalog import generate_calibration

LOCK = ASSETS / "catalog" / "corpora-lock.json"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{1,48}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
ROLES = ("calibration", "eval", "both")
FORMATS = ("parquet", "jsonl", "text")
GENERATED = ("synthetic-v1", "chat-v1", "mixed-v1")
# Text is over-provisioned by this many characters per token; the native
# tools then stop at an exact token count (--chunks).
CHARS_PER_TOKEN = 4.5
SEPARATOR = "\n\n"


def known(mapping, allowed, where):
    require(isinstance(mapping, dict), f"{where} must be an object")
    unknown = set(mapping) - allowed
    require(not unknown, f"unknown {where} keys: {', '.join(sorted(unknown))}")


def validate_entry(name, item):
    require(NAME.fullmatch(name), f"invalid corpus name {name!r}")
    kind = item.get("kind")
    require(kind in ("hf-dataset", "generated"), f"{name}: kind must be hf-dataset or generated")
    require(item.get("role") in ROLES and isinstance(item.get("license"), str) and item["license"],
            f"{name}: needs a role ({', '.join(ROLES)}) and a license")
    tags = item.get("tags", [])
    require(isinstance(tags, list) and all(isinstance(tag, str) for tag in tags), f"{name}: tags must be strings")
    if kind == "generated":
        known(item, {"kind", "role", "variant", "license", "tags"}, f"corpus {name}")
        require(item.get("variant") in GENERATED, f"{name}: unknown generator variant")
        return item
    known(item, {"kind", "role", "repo", "revision", "license", "tags", "format", "fields", "files", "where",
                 "eval_percent", "note"}, f"corpus {name}")
    require(REPO.fullmatch(item.get("repo", "")) and REVISION.fullmatch(item.get("revision", "")),
            f"{name}: needs an immutable dataset repo and revision")
    require(item.get("format") in FORMATS, f"{name}: format must be one of {', '.join(FORMATS)}")
    fields = item.get("fields")
    require(isinstance(fields, dict) and fields and all(isinstance(v, str) for v in fields.values()) and
            (set(fields) in ({"messages"}, {"text"}, {"prompt", "response"})),
            f"{name}: fields must map messages, text, or prompt and response")
    files = item.get("files")
    require(isinstance(files, list) and 1 <= len(files) <= 64, f"{name}: invalid file list")
    for entry in files:
        known(entry, {"path", "bytes", "sha256"}, "corpus file")
        path = PurePosixPath(entry.get("path", ""))
        require(str(path) == entry["path"] and not path.is_absolute() and ".." not in path.parts and
                type(entry.get("bytes")) is int and entry["bytes"] > 0 and SHA256.fullmatch(entry.get("sha256", "")),
                f"{name}: invalid file lock")
    where = item.get("where", {})
    require(isinstance(where, dict) and all(isinstance(v, list) and v for v in where.values()),
            f"{name}: where maps a column to the allowed values")
    if item["role"] == "both":
        percent = item.get("eval_percent")
        require(type(percent) is int and 1 <= percent <= 50, f"{name}: a shared dataset needs eval_percent 1-50")
    return item


def registry(path=None):
    """Return the validated registry: ``{name: entry}``."""
    data = read_json(Path(path or LOCK))
    known(data, {"schema", "corpora"}, "corpora lock")
    require(data.get("schema") == 1 and isinstance(data.get("corpora"), dict), "unsupported corpora lock")
    return {name: validate_entry(name, item) for name, item in data["corpora"].items()}


def usable(entry, role):
    """Whether a registry entry may feed ``role`` (calibration or eval)."""
    return entry["role"] in (role, "both")


# ---------------------------------------------------------------- documents


def canonical_messages(value):
    """Normalize a messages list; None when it is not plain role/content text."""
    if not isinstance(value, list) or not value:
        return None
    result = []
    for message in value:
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content.strip():
            return None
        result.append({"role": role, "content": content})
    return result if any(m["role"] == "assistant" for m in result) else None


def to_document(row, fields):
    if "messages" in fields:
        messages = canonical_messages(row.get(fields["messages"]))
        return None if messages is None else {"messages": messages}
    if "text" in fields:
        text = row.get(fields["text"])
        return {"text": text.strip()} if isinstance(text, str) and text.strip() else None
    prompt, response = row.get(fields["prompt"]), row.get(fields["response"])
    if not (isinstance(prompt, str) and prompt.strip() and isinstance(response, str) and response.strip()):
        return None
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]}


def keys(document):
    """Document and first-prompt fingerprints used for the disjointness proof."""
    if "text" in document:
        body = " ".join(document["text"].split())
        return {"d:" + hashlib.sha256(body.encode()).hexdigest()}
    canonical = json.dumps(document["messages"], ensure_ascii=False, sort_keys=True)
    result = {"d:" + hashlib.sha256(canonical.encode()).hexdigest()}
    prompt = next((m["content"] for m in document["messages"] if m["role"] == "user"), None)
    if prompt is not None:
        result.add("p:" + hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest())
    return result


def doc_id(document):
    return min(key for key in keys(document) if key.startswith("d:"))[2:]


def length(document):
    if "text" in document:
        return len(document["text"])
    return sum(len(m["content"]) + 16 for m in document["messages"])


def read_rows(path, form, columns):
    if form == "parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise ValueError("parquet corpora need pyarrow (pip install 'halo-llm[quant]')") from error
        handle = parquet.ParquetFile(path)
        present = [c for c in columns if c in handle.schema_arrow.names]
        require(set(present) == set(columns), f"{path.name}: missing columns {sorted(set(columns) - set(present))}")
        for batch in handle.iter_batches(columns=present, batch_size=1024):
            yield from batch.to_pylist()
    elif form == "jsonl":
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    else:
        text = path.read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            if paragraph.strip():
                yield {"text": paragraph}


def dataset_documents(name, entry, root):
    """Yield ``(index, document)`` for one pinned dataset, after filters."""
    fields = entry["fields"]
    where = entry.get("where", {})
    columns = sorted({*fields.values(), *where})
    index = 0
    for file in entry["files"]:
        path = Path(root) / name / file["path"]
        require(path.is_file() and path.stat().st_size == file["bytes"],
                f"{name}: missing {file['path']}; run quant fetch-corpora")
        for row in read_rows(path, entry["format"], columns):
            if all(row.get(column) in allowed for column, allowed in where.items()):
                document = to_document(row, fields)
                if document is not None:
                    yield index, document
            index += 1


def partition(entry, document):
    """Shared datasets split by document hash; single-role datasets keep their role."""
    if entry["role"] != "both":
        return entry["role"]
    return "eval" if int(doc_id(document)[:8], 16) % 100 < entry["eval_percent"] else "calibration"


def select(name, entry, root, role, char_budget, seed):
    """Deterministic sample of whole documents up to a character budget."""
    ranked = []
    for index, document in dataset_documents(name, entry, root):
        if partition(entry, document) == role:
            rank = hashlib.sha256(f"{seed}:{doc_id(document)}".encode()).hexdigest()
            ranked.append((rank, index, length(document)))
    ranked.sort()
    chosen, used = set(), 0
    for _, index, size in ranked:
        if used >= char_budget:
            break
        chosen.add(index)
        used += size
    require(chosen, f"{name}: no {role} documents")
    order = {index: rank for rank, index, _ in ranked if index in chosen}
    documents = [(order[index], document) for index, document in dataset_documents(name, entry, root)
                 if index in chosen]
    return [document for _, document in sorted(documents, key=lambda pair: pair[0])]


# ---------------------------------------------------------------- rendering


class Renderer:
    """Render documents with a model chat template; fall back to role tags per document."""

    def __init__(self, template_text=None):
        self.template = None
        self.fallbacks = 0
        self.rendered = 0
        if template_text:
            try:
                from jinja2 import nodes
                from jinja2.ext import Extension
                from jinja2.sandbox import ImmutableSandboxedEnvironment
            except ImportError as error:
                raise ValueError("chat-template rendering needs jinja2 (pip install 'halo-llm[quant]')") from error

            def raise_exception(message):
                raise ValueError(message)

            class GenerationBlock(Extension):
                # Model templates mark assistant spans for token masks. Corpus rendering only needs their text.
                tags = {"generation"}

                def parse(self, parser):
                    line = next(parser.stream).lineno
                    body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                    return nodes.Scope(body).set_lineno(line)

            environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                        extensions=[GenerationBlock])
            environment.globals.update(raise_exception=raise_exception, strftime_now=lambda _: "2026-01-01")
            self.template = environment.from_string(template_text)

    def __call__(self, document):
        self.rendered += 1
        if "text" in document:
            return document["text"]
        turns = [(m["role"], m["content"]) for m in document["messages"]]
        if self.template is not None:
            try:
                return generate_calibration.render(turns, self.template)
            except Exception:  # noqa: BLE001 - templates reject some role orders; count and fall back
                self.fallbacks += 1
        return generate_calibration.render(turns)

    def summary(self):
        return {"template": self.template is not None, "rendered": self.rendered, "fallbacks": self.fallbacks}


def generated_documents(variant, offset, rounds):
    for index in range(offset, offset + rounds):
        if variant == "synthetic-v1" or (variant == "mixed-v1" and index % 2):
            yield {"text": generate_calibration.variant_records(variant, index).rstrip("\n")}
        else:
            yield {"messages": [{"role": role, "content": text}
                                for role, text in generate_calibration.conversation(index)]}


def write(output, documents, renderer, sources):
    """Write rendered text plus a fingerprint file; return the corpus manifest."""
    output = Path(output)
    fingerprints = set()
    partial = output.with_suffix(".partial")
    count = 0
    with partial.open("w", encoding="utf-8", newline="\n") as stream:
        for document in documents:
            stream.write(renderer(document).rstrip("\n") + SEPARATOR)
            fingerprints |= keys(document)
            count += 1
    require(count, f"{output.name}: no documents")
    partial.replace(output)
    key_file = output.with_suffix(".keys")
    key_file.write_text("\n".join(sorted(fingerprints)) + "\n", encoding="utf-8", newline="\n")
    return {"path": str(output), **identity(output), "documents": count, "keys": str(key_file),
            "sources": sources, "render": renderer.summary()}


def interleave(streams):
    """Merge per-corpus document lists so any prefix keeps the mix weights."""
    emitted = {name: 0 for name in streams}
    cursors = {name: 0 for name in streams}
    while True:
        open_streams = [name for name, (weight, docs) in streams.items() if cursors[name] < len(docs)]
        if not open_streams:
            return
        name = min(open_streams, key=lambda n: (emitted[n] / streams[n][0], n))
        document = streams[name][1][cursors[name]]
        cursors[name] += 1
        emitted[name] += length(document)
        yield document


def materialize_calibration(calibration, reg, root, output, template_text=None):
    """Build one calibration mix: ``{id, corpora: {name: weight}, tokens, ctx, chat_template}``."""
    renderer = Renderer(template_text if calibration["chat_template"] else None)
    total = sum(calibration["corpora"].values())
    streams, sources = {}, {}
    for name, weight in sorted(calibration["corpora"].items()):
        entry = reg[name]
        require(usable(entry, "calibration"), f"{name} is not a calibration corpus")
        if entry["kind"] == "generated":
            docs = list(generated_documents(entry["variant"], 0, 256))
        else:
            budget = calibration["tokens"] * CHARS_PER_TOKEN * weight / total
            docs = select(name, entry, root, "calibration", budget,
                          calibration.get("selection_seed", calibration["id"]))
        streams[name] = (weight, docs)
        sources[name] = source_identity(entry)
    return write(output, interleave(streams), renderer, sources)


def materialize_eval(name, entry, root, output, tokens, template_text=None):
    renderer = Renderer(template_text)
    if entry["kind"] == "generated":
        # Held-out rounds start far beyond any calibration round.
        docs = generated_documents(entry["variant"], 1_000_000, 512)
    else:
        docs = select(name, entry, root, "eval", tokens * CHARS_PER_TOKEN, f"eval:{name}")
    return write(output, docs, renderer, {name: source_identity(entry)})


def local_eval(path, output_keys):
    """Fingerprint a user-supplied evaluation text file (one document per paragraph)."""
    path = Path(path).resolve(strict=True)
    fingerprints = set()
    for row in read_rows(path, "text", ["text"]):
        fingerprints |= keys({"text": row["text"].strip()})
    Path(output_keys).write_text("\n".join(sorted(fingerprints)) + "\n", encoding="utf-8", newline="\n")
    return {"path": str(path), **identity(path), "documents": len(fingerprints), "keys": str(output_keys),
            "sources": {"local": {"path": str(path)}}}


def source_identity(entry):
    if entry["kind"] == "generated":
        return {"kind": "generated", "variant": entry["variant"]}
    return {"kind": "hf-dataset", "repo": entry["repo"], "revision": entry["revision"], "license": entry["license"],
            "files": [file["sha256"] for file in entry["files"]]}


def read_keys(manifest):
    return set(Path(manifest["keys"]).read_text(encoding="utf-8").split())


def require_disjoint(eval_manifests, other_manifests, *, other_role="calibration"):
    """Fail if an evaluation document or prompt also appears in the other partition."""
    other = {name: read_keys(item) for name, item in other_manifests.items()}
    for eval_name, item in eval_manifests.items():
        observed = read_keys(item)
        for name, fingerprints in other.items():
            shared = observed & fingerprints
            require(not shared, f"evaluation corpus {eval_name} shares {len(shared)} documents or prompts "
                                  f"with {other_role} {name}")


def generators(names, reg):
    return {reg[name]["variant"] for name in names if name in reg and reg[name]["kind"] == "generated"}


def require_unbiased(eval_names, calibration_corpora, reg):
    """Generated corpora share one template set; never score with one while calibrating with another."""
    eval_generated = generators(eval_names, reg)
    cal_generated = generators(calibration_corpora, reg)
    require(not (eval_generated and cal_generated),
            f"evaluation corpora {sorted(eval_generated)} come from the same templates as calibration "
            f"{sorted(cal_generated)}; evaluate on held-out public or local text instead")


# ---------------------------------------------------------------- fetching


def fetch(names, root, *, aria2=False, rate_limit="12M", scratch=None, reg=None):
    """Download every pinned dataset file for ``names`` and verify size and SHA-256."""
    if IN_WHEEL:
        from .._assets.catalog import checkpoint
    else:
        from catalog import checkpoint
    reg = reg or registry()
    fetched = {}
    for name in names:
        require(name in reg, f"unknown corpus {name}")
        entry = reg[name]
        if entry["kind"] == "generated":
            continue
        target = Path(root) / name
        target.mkdir(parents=True, exist_ok=True)
        # Dataset files resolve under huggingface.co/datasets/<repo>.
        model = {"repo": f"datasets/{entry['repo']}", "revision": entry["revision"]}
        for file in entry["files"]:
            path = target / file["path"]
            if not path.exists():
                if aria2:
                    checkpoint.download_aria2(model, file, target, rate_limit, scratch)
                else:
                    from huggingface_hub import hf_hub_download
                    hf_hub_download(entry["repo"], file["path"], revision=entry["revision"], repo_type="dataset",
                                    local_dir=target)
            checkpoint.verify_file(path, file, None)
        fetched[name] = str(target)
    return fetched
