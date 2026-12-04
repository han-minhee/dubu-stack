#!/usr/bin/env python3
"""Prepare Qwen calibration, search and confirmation corpus manifests."""

import argparse
import hashlib
from pathlib import Path
import re

from unsown_llm.common import require, save_json
from unsown_llm.quantsearch import corpora, spec, taxonomy


PROSE = {
    "repo": "Salesforce/wikitext",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "license": "cc-by-sa-3.0",
    "file": "wikitext-103-raw-v1/train-00000-of-00002.parquet",
    "sha256": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
}
ARTICLE = re.compile(r"^\s*=\s+[^=].*?\s+=\s*$")


def articles(path):
    article = []
    for row in corpora.read_rows(path, "parquet", ["text"]):
        text = row["text"].strip()
        if ARTICLE.fullmatch(text) and article:
            yield {"text": "\n".join(article)}
            article = []
        if text:
            article.append(text)
    if article:
        yield {"text": "\n".join(article)}


def document_rank(document):
    fingerprints = corpora.keys(document)
    key = min(fingerprints, key=lambda value: (not value.startswith("p:"), value))
    return hashlib.sha256(f"strix-frontier-v1:{key}".encode()).hexdigest()


def partitions(documents, excluded, budgets):
    """Pick ordered whole documents. Split by normalized first prompt when present."""
    selected = {name: [] for name in budgets}
    tallies = dict.fromkeys(budgets, 0)
    known = set(excluded)
    ranked = sorted(((document_rank(doc), doc) for doc in documents), key=lambda item: item[0])
    for rank, document in ranked:
        bucket = int(rank[:8], 16) % 100
        part = "calibration" if bucket < 50 else "search" if bucket < 70 else "confirmation"
        if part not in budgets or tallies[part] >= budgets[part]:
            continue
        fingerprints = corpora.keys(document)
        if fingerprints & known:
            continue
        selected[part].append(document)
        tallies[part] += corpora.length(document)
        known.update(fingerprints)
    for name, count in tallies.items():
        require(count >= budgets[name], f"only {count} characters available in {name} partition")
    return selected


def prepare(reference, sources, root, excluded):
    registry = corpora.registry()
    source, _ = taxonomy.read_inventory(reference)
    template = source["tokenizer.chat_template"]
    manifests = {name: {} for name in ("calibration", "search", "confirmation")}
    for part in manifests:
        (root / part).mkdir(parents=True, exist_ok=True)

    official = spec.load("qwen3-8-27b")["calibration"][0]
    plain = root / "calibration" / "public.txt"
    manifests["calibration"]["public"] = corpora.materialize_calibration(official, registry, sources, plain, template)
    used = excluded | corpora.read_keys(manifests["calibration"]["public"])

    for name in ("smoltalk-test", "opencode-eval", "aya-test", "math500"):
        entry = registry[name]
        docs = (document for _, document in corpora.dataset_documents(name, entry, sources))
        sizes = {"search": 48_000, "confirmation": 160_000}
        if name == "aya-test":
            sizes = {"search": 18_000, "confirmation": 64_000}
        elif name == "math500":
            sizes = {"search": 36_000, "confirmation": 70_000}
        docs_by_part = partitions(docs, used, sizes)
        for part, docs in docs_by_part.items():
            result = corpora.write(root / part / f"{name}.txt", docs, corpora.Renderer(template),
                                   {name: corpora.source_identity(entry)})
            manifests[part][name] = result
            used |= corpora.read_keys(result)

    prose_path = sources / "wikitext-train" / PROSE["file"]
    with prose_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    require(digest == PROSE["sha256"], "WikiText source differs from its lock")
    prose = partitions(articles(prose_path), used, {"calibration": 240_000, "search": 64_000, "confirmation": 300_000})
    for part in ("search", "confirmation"):
        manifests[part]["prose"] = corpora.write(root / part / "prose.txt", prose[part], corpora.Renderer(),
                                                 {"wikitext-train": PROSE})
        used |= corpora.read_keys(manifests[part]["prose"])

    streams = {"prose": (2, prose["calibration"])}
    mix = official["corpora"]
    for name, weight in mix.items():
        budget = int(official["tokens"] * corpora.CHARS_PER_TOKEN * weight / sum(mix.values()))
        documents = corpora.select(name, registry[name], sources, "calibration", budget, official["selection_seed"])
        streams[name] = (weight, documents)
    enriched = corpora.write(root / "calibration" / "prose-enriched.txt", corpora.interleave(streams),
                             corpora.Renderer(template),
                             {**manifests["calibration"]["public"]["sources"], "wikitext-train": PROSE})
    manifests["calibration"]["prose-enriched"] = enriched
    corpora.require_disjoint(manifests["search"], manifests["calibration"])
    corpora.require_disjoint(manifests["confirmation"], manifests["calibration"])
    corpora.require_disjoint(manifests["confirmation"], manifests["search"], other_role="search")
    for part, manifest in manifests.items():
        save_json(root / part / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-keys", action="append", type=Path, default=[])
    args = parser.parse_args()
    excluded = {key for path in args.exclude_keys for key in path.read_text(encoding="utf-8").split()}
    prepare(args.reference, args.sources, args.output, excluded)


if __name__ == "__main__":
    main()
