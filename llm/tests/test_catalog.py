import copy
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

from dubu_llm.common import ASSETS
from dubu_llm.catalog.gguf import (GGUF, LAZY_TABLE, aligned, digest_file, inspect_model,
                          kv_bytes, resident_model_bytes, row_size, select_models, validate)


def tensor_file(tensor="weight", offset=0, architecture="llama", *, tensor_type=8, columns=32, **metadata):
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    scalars = {
        f"{architecture}.block_count": 2,
        f"{architecture}.context_length": 4096,
        f"{architecture}.attention.head_count": 16,
        f"{architecture}.attention.head_count_kv": 4,
        f"{architecture}.embedding_length": 2048,
        **metadata,
    }
    fields = string("general.architecture") + struct.pack("<I", 8) + string(architecture)
    fields += b"".join(string(key) + struct.pack("<II", 4, value) for key, value in scalars.items())
    header = b"GGUF" + struct.pack("<IQQ", 3, int(tensor is not None), len(scalars) + 1) + fields
    if tensor is not None:
        header += string(tensor) + struct.pack("<IQIQ", 1, columns, tensor_type, offset)
    return header.ljust(aligned(len(header), 32), b"\0") + bytes(row_size(columns, tensor_type) if tensor is not None else 0)


def candidate():
    return json.loads((ASSETS / "configs/1-node.json").read_text())


class CatalogTest(unittest.TestCase):
    def test_hy4_engram_token_map_is_not_loaded_by_the_header_reader(self):
        key = b"hy_v4_flash.engram.token_map"
        base = tensor_file(architecture="hy_v4_flash")
        metadata = struct.pack("<Q", len(key)) + key + struct.pack("<IIQ", 9, 4, 33_000) + bytes(33_000 * 4)
        # Add a field before the tensor table and preserve the tensor payload.
        field_count = struct.unpack_from("<Q", base, 16)[0]
        tensor_table = base.index(struct.pack("<Q", len("weight")) + b"weight")
        header = base[:16] + struct.pack("<Q", field_count + 1) + base[24:tensor_table] + metadata + base[tensor_table:]
        data = header[:len(header) - 34].ljust(aligned(len(header) - 34, 32), b"\0") + base[-34:]
        parsed = GGUF(io.BytesIO(data), len(data))
        self.assertIsNone(parsed.fields["hy_v4_flash.engram.token_map"])

    def test_manifest_binds_generation_tuning_to_valid_placement(self):
        manifest = json.loads((ASSETS / "configs/2-node.json").read_text())
        profile = manifest["models"][0]
        profile.update(microbatch=128, tensor_split=[30, 31], placement="pooled")
        self.assertEqual(validate(manifest, 2, allow_candidate=True), manifest)
        profile["tensor_split"] = [0, 31]
        with self.assertRaisesRegex(ValueError, "pooled shares"):
            validate(manifest, 2, allow_candidate=True)
        profile.update(tensor_split=[31, 30], placement="head")
        with self.assertRaisesRegex(ValueError, "pooled shares"):
            validate(manifest, 2, allow_candidate=True)
        del profile["tensor_split"]
        profile["microbatch"] = 512.0
        with self.assertRaisesRegex(ValueError, "microbatch"):
            validate(manifest, 2, allow_candidate=True)

    def test_direct_io_load_mode_applies_to_generation(self):
        manifest = candidate()
        generation = next(profile for profile in manifest["models"] if profile["kind"] == "generation")
        generation["load_mode"] = "dio"
        self.assertEqual(validate(manifest, 1, allow_candidate=True), manifest)
        for value in (None, "mmap", True):
            generation["load_mode"] = value
            with self.assertRaisesRegex(ValueError, "load_mode"):
                validate(manifest, 1, allow_candidate=True)
        del generation["load_mode"]
        embedding = next(profile for profile in manifest["models"] if profile["kind"] == "embedding")
        embedding["load_mode"] = "dio"
        with self.assertRaisesRegex(ValueError, "load_mode"):
            validate(manifest, 1, allow_candidate=True)

    def test_minimax_rejects_sub_q3_tensor_in_a_later_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = {"kind": "generation", "files": []}
            for index, kind in enumerate((18, 19)):
                name = f"test-{index + 1:05d}-of-00002.gguf"
                raw = tensor_file(f"weight{index}", architecture="minimax-m3" if index == 0 else "llama",
                                  tensor_type=kind, columns=256,
                                  **{"split.no": index, "split.count": 2, "split.tensors.count": 2})
                (root / name).write_bytes(raw)
                profile["files"].append({"path": name, "bytes": len(raw)})
            with self.assertRaisesRegex(ValueError, "MiniMax weights must use Q3 or higher"):
                inspect_model(profile, root, verify_hash=False)

    def test_tier_requires_qualification(self):
        for count in (1, 2, 4):
            manifest = json.loads((ASSETS / f"configs/{count}-node.json").read_text())
            self.assertEqual(validate(manifest, count, allow_candidate=True), manifest)
            with self.assertRaisesRegex(ValueError, "not qualified"):
                validate(manifest, count)

    def test_strix_tier_rosters_automatically_bind_single_optimized_quant(self):
        one = validate(json.loads((ASSETS / "configs/1-node.json").read_text()), 1, allow_candidate=True)
        two = validate(json.loads((ASSETS / "configs/2-node.json").read_text()), 2, allow_candidate=True)
        one_gens = [m for m in one["models"] if m["kind"] == "generation"]
        two_gens = [m for m in two["models"] if m["kind"] == "generation"]
        self.assertEqual([m["id"] for m in one_gens],
                         ["gemma-4-31b", "qwen3-8-27b", "inkling-2-mini", "qwen3-8-flash-next"])
        self.assertEqual(one.get("minimum_nodes"), {"minimax-m3-1-flash": 2})
        self.assertEqual([m["id"] for m in two_gens],
                         ["gemma-4-31b", "qwen3-8-27b", "inkling-2-mini", "qwen3-8-flash-next", "minimax-m3-1-flash"])
        for single, paired in zip(one_gens, two_gens):
            self.assertEqual(paired, {**single, "placement": "head"})
            self.assertEqual((single["context"], single["slots"]), (32768, 1))
        minimax = next(m for m in two_gens if m["id"] == "minimax-m3-1-flash")
        self.assertEqual(minimax["placement"], "pooled")
        self.assertEqual(minimax["tensor_split"], [30, 31])

    def test_requires_one_generation_profile(self):
        model = candidate()["models"][0]
        embedding = {**model, "kind": "embedding", "id": "legacy-embedding"}
        for models in ([], [embedding], [None], {"0": model}):
            with self.subTest(models=models):
                manifest = {**candidate(), "models": models}
                with self.assertRaisesRegex(ValueError, "expected at least one generation profile"):
                    validate(manifest, 1)
        manifest = {**candidate(), "models": [model, embedding]}
        with self.assertRaisesRegex(ValueError, "Select a catalog revision"):
            validate(manifest, 1)
        manifest["models"] = [model]
        self.assertEqual(validate(manifest, 1, allow_candidate=True), manifest)

    def test_multi_generation_requires_default_and_explicit_activation(self):
        manifest = candidate()
        default_model = manifest["models"][0]
        default = default_model["id"]
        manifest = {
            **manifest,
            "models": [default_model] + [m for m in manifest["models"] if m["kind"] == "embedding"],
        }
        manifest.pop("default_generation", None)
        other = {**default_model, "id": "alt-generation", "placement": "head"}
        manifest["models"].append(other)
        with self.assertRaisesRegex(ValueError, "default_generation"):
            validate(manifest, 1, allow_candidate=True)
        manifest["default_generation"] = default
        validate(manifest, 1, allow_candidate=True)
        self.assertEqual([m["id"] for m in select_models(manifest, "")["models"]], [default, "qwen3-embedding-0.6b"])
        self.assertEqual(select_models(manifest, "", other["id"])["default_generation"], other["id"])
        selected = select_models(manifest, "", generation_ids=f"{other['id']},{default}")
        self.assertEqual(selected["default_generation"], other["id"])
        self.assertEqual([m["id"] for m in selected["models"] if m["kind"] == "generation"], [default, other["id"]])
        with self.assertRaisesRegex(ValueError, "must be in DUBU_GENERATION_MODELS"):
            select_models(manifest, "", default, other["id"])
        with self.assertRaisesRegex(ValueError, "outside the active catalog"):
            select_models(manifest, "", "qwen3-embedding-0.6b")
        manifest["models"].append(copy.deepcopy(other))
        with self.assertRaisesRegex(ValueError, "duplicate model ID"):
            validate(manifest, 1, allow_candidate=True)

    def test_malformed_manifest_fields(self):
        with self.assertRaisesRegex(ValueError, "unknown manifest schema"):
            validate([candidate()], 1)
        with self.assertRaisesRegex(ValueError, "missing per-node runtime reserves"):
            validate({**candidate(), "reserve_gib": None}, 1, allow_candidate=True)
        for key, value, message in (
            ("id", 123, "invalid or duplicate model ID"),
            ("files", [None], "invalid file lock"),
            ("kv_bytes", 4.0, "invalid model KV budget"),
            ("reasoning", "sometimes", "invalid generation reasoning mode"),
        ):
            with self.subTest(key=key):
                manifest = candidate()
                manifest["models"][0][key] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate(manifest, 1, allow_candidate=True)

    def test_generation_reasoning_budget_validation(self):
        manifest = candidate()
        generation = next(m for m in manifest["models"] if m["kind"] == "generation")
        embedding = next(m for m in manifest["models"] if m["kind"] == "embedding")
        for budget in (-1, True, None, "96", generation["context"]):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "reasoning token budget"):
                generation["reasoning_budget_tokens"] = budget
                validate(manifest, 1, allow_candidate=True)
        generation["reasoning_budget_tokens"] = 0
        validate(manifest, 1, allow_candidate=True)
        embedding["reasoning_budget_tokens"] = 96
        with self.assertRaisesRegex(ValueError, "reasoning token budget"):
            validate(manifest, 1, allow_candidate=True)
        del embedding["reasoning_budget_tokens"]

    def test_prompt_cache_ram_is_generation_only_and_disable_only(self):
        manifest = candidate()
        generation = next(m for m in manifest["models"] if m["kind"] == "generation")
        embedding = next(m for m in manifest["models"] if m["kind"] == "embedding")
        generation.pop("prompt_cache_ram_mib", None)
        self.assertNotIn("prompt_cache_ram_mib", validate(manifest, 1, allow_candidate=True)["models"][0])
        for budget in (-1, 1, True, False, None, 0.0, "0"):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "prompt_cache_ram_mib"):
                generation["prompt_cache_ram_mib"] = budget
                validate(manifest, 1, allow_candidate=True)
        generation["prompt_cache_ram_mib"] = 0
        self.assertEqual(validate(manifest, 1, allow_candidate=True)["models"][0]["prompt_cache_ram_mib"], 0)
        embedding["prompt_cache_ram_mib"] = 0
        with self.assertRaisesRegex(ValueError, "prompt_cache_ram_mib"):
            validate(manifest, 1, allow_candidate=True)

    def test_selects_default_and_optional_embeddings(self):
        manifest = validate(candidate(), 1, allow_candidate=True)
        generation = manifest.get("default_generation", manifest["models"][0]["id"])
        total_models = len(manifest["models"])
        for optional, expected in (
            ("", [generation, "qwen3-embedding-0.6b"]),
            ("qwen3-embedding-4b", [generation, "qwen3-embedding-0.6b", "qwen3-embedding-4b"]),
            ("qwen3-embedding-8b", [generation, "qwen3-embedding-0.6b", "qwen3-embedding-8b"]),
            ("qwen3-embedding-8b,qwen3-embedding-4b",
             [generation, "qwen3-embedding-0.6b", "qwen3-embedding-4b", "qwen3-embedding-8b"]),
        ):
            with self.subTest(optional=optional):
                selected = select_models(manifest, optional)
                self.assertEqual([model["id"] for model in selected["models"]], expected)
                self.assertEqual(len(manifest["models"]), total_models)
        for optional in ("Qwen3-Embedding-4B", " qwen3-embedding-4b", "qwen3-embedding-0.6b", "abc"):
            with self.subTest(optional=optional), self.assertRaisesRegex(ValueError, "Invalid IDs"):
                select_models(manifest, optional)
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            select_models(manifest, "qwen3-embedding-4b,qwen3-embedding-4b")
        generation_only = {**manifest, "models": [manifest["models"][0]]}
        self.assertEqual(select_models(generation_only, ""), generation_only)
        with self.assertRaisesRegex(ValueError, "Invalid IDs"):
            select_models(generation_only, "qwen3-embedding-4b")

    def test_embedding_declaration_is_validated_before_selection(self):
        for key, value, message in (
            ("id", "qwen3-embedding-0.6b", "invalid or duplicate model ID"),
            ("id", "../qwen3-embedding-4b", "unsupported model profile"),
            ("dimensions", 2560.0, "invalid embedding dimensions"),
            ("slots", 2, "one head-local slot"),
            ("optional", False, "only the 0.6B embedding profile loads by default"),
            ("kv_layout", [], "must use GGUF geometry"),
        ):
            with self.subTest(key=key, value=value):
                manifest = candidate()
                model = next(item for item in manifest["models"] if item["id"] == "qwen3-embedding-4b")
                model[key] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate(manifest, 1, allow_candidate=True)

    def test_embedding_uses_actual_dimensions_pooling_and_causal_kv(self):
        manifest = candidate()
        for variant, layers, heads, dimensions in (("0.6b", 28, 16, 1024),
                                                   ("4b", 36, 32, 2560), ("8b", 36, 32, 4096)):
            model = next(item for item in manifest["models"] if item["id"] == f"qwen3-embedding-{variant}")
            fields = {"general.architecture": "qwen3", "qwen3.block_count": layers,
                      "qwen3.context_length": 32768, "qwen3.attention.head_count": heads,
                      "qwen3.attention.head_count_kv": 8, "qwen3.embedding_length": dimensions,
                      "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128,
                      "qwen3.pooling_type": 3}
            self.assertEqual(kv_bytes(model, fields), model["kv_bytes"])
            for key, value, message in (
                ("general.architecture", "bert", "expected a Qwen3 embedding GGUF"),
                ("qwen3.embedding_length_out", 768, "output dimensions"),
                ("qwen3.pooling_type", 1, "LAST pooling"),
                ("qwen3.attention.causal", False, "causal attention"),
            ):
                with self.subTest(variant=variant, key=key):
                    with self.assertRaisesRegex(ValueError, message):
                        kv_bytes(model, {**fields, key: value})

    def test_unsafe_paths_and_shard_gaps(self):
        manifest = candidate()
        file = manifest["models"][0]["files"][0]
        file["path"] = "../weight.gguf"
        with self.assertRaisesRegex(ValueError, "artifact path"):
            validate(manifest, 1, allow_candidate=True)
        file["path"] = "model-00002-of-00002.gguf"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate(manifest, 1, allow_candidate=True)

    def test_upstream_source_path_requires_an_immutable_lock(self):
        manifest = candidate()
        item = manifest["models"][0]["files"][0]
        item.clear()
        item.update(path="weights/example.gguf", bytes=1, sha256="a" * 64, source_path="upstream/blob.gguf_file")
        with self.assertRaisesRegex(ValueError, "source_path requires"):
            validate(manifest, 1, allow_candidate=True)
        item.update(repo="organization/weights", revision="d" * 40)
        validate(manifest, 1, allow_candidate=True)
        for path in ("../blob.gguf_file", "/blob.gguf_file", "upstream/blob.bin"):
            item["source_path"] = path
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "artifact path"):
                validate(manifest, 1, allow_candidate=True)

    def test_header_bounds_and_alignment(self):
        raw = tensor_file()
        parsed = GGUF(io.BytesIO(raw), len(raw))
        self.assertEqual(parsed.tensor_sizes, {"weight": 34})
        for invalid in (raw[:-1], tensor_file(offset=1), b"X" + raw[1:]):
            with self.assertRaises(ValueError):
                GGUF(io.BytesIO(invalid), len(invalid))

    def test_large_model_metadata_shard_and_exact_lazy_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = {**candidate()["models"][0], "id": "qwen3-8-flash-next", "context": 1024, "slots": 1,
                     "lazy_table": True, "lazy_table_bytes": 34,
                     "kv_layout": [{"layer": 1, "cells": 1024, "k": 32, "v": 0}], "files": []}
            for index, tensor in enumerate((None, LAZY_TABLE)):
                name = f"model-{index + 1:05d}-of-00002.gguf"
                path = root / name
                metadata = {"split.no": index, "split.count": 2, "split.tensors.count": 1}
                path.write_bytes(tensor_file(tensor=tensor, architecture="qwen4exp", **metadata))
                model["files"].append({"path": f"weights/{name}", "bytes": path.stat().st_size,
                                       "sha256": digest_file(path)})
            self.assertEqual(inspect_model(model, root), 1024 * 34)
            self.assertEqual(resident_model_bytes(model), sum(item["bytes"] for item in model["files"]) - 34)
            model["lazy_table_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "lazy lookup table size"):
                inspect_model(model, root)

    def test_kv_uses_gqa_and_mla_geometry(self):
        model = {"kind": "generation", "context": 1024, "slots": 2, "cache": "q8_0"}
        fields = {"general.architecture": "llama", "llama.block_count": 2,
                  "llama.context_length": 4096, "llama.attention.head_count": 16,
                  "llama.attention.head_count_kv": 4, "llama.embedding_length": 2048}
        self.assertEqual(kv_bytes(model, fields), 2 * 2 * 1024 * 2 * 16 * 34)
        fields["general.architecture"] = "deepseek2"
        fields.update({"deepseek2.block_count": 2, "deepseek2.context_length": 4096})
        model["kv_layout"] = [{"layer": 1, "cells": 2048, "k": 576, "v": 0}]
        self.assertEqual(kv_bytes(model, fields), 2048 * 18 * 34)

    def test_gemma_swa_and_shared_cache(self):
        model = {"kind": "generation", "context": 4096, "slots": 4, "cache": "q8_0"}
        fields = {"general.architecture": "gemma4", "gemma4.block_count": 3,
                  "gemma4.context_length": 8192, "gemma4.attention.shared_kv_layers": 1,
                  "gemma4.attention.sliding_window": 1024,
                  "gemma4.attention.sliding_window_pattern": [True, False, True],
                  "gemma4.attention.head_count_kv": [4, 2, 4],
                  "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
                  "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256}
        self.assertEqual(kv_bytes(model, fields), 4 * 2 * (1280 + 4096) * 32 * 34)

    def test_inkling_loop_counts_independent_kv_slots(self):
        model = {"kind": "generation", "context": 4096, "slots": 4, "cache": "q8_0"}
        prefix = "inkling2_loop."
        params = {
            "block_count": 24, "context_length": 1048576, "attn_res.block_size": 6,
            "loop.start": 6, "loop.end": 18, "loop.count": 3, "loop.gate_rank": 64,
            "attention.sliding_window": 1024, "attention.sliding_window_pattern": ([True] * 5 + [False]) * 4,
            "attention.head_count_kv": [8] * 24, "attention.key_length": 128, "attention.value_length": 128,
        }
        fields = {"general.architecture": "inkling2_loop", **{prefix + key: value for key, value in params.items()}}
        self.assertEqual(kv_bytes(model, fields), 697 * 2**20)
        self.assertEqual(kv_bytes({**model, "context": 1024, "slots": 1, "cache": "f16"}, fields),
                         48 * 1024 * 1024 * 4)
        fields[prefix + "loop.end"] = 17
        with self.assertRaisesRegex(ValueError, "invalid Inkling loop geometry"):
            kv_bytes(model, fields)

class SharedGeometryTest(unittest.TestCase):
    def test_runtime_geometry_fixture_matches_publisher(self):
        path = Path(__file__).with_name("fixtures") / "gguf-geometry.json"
        for case in json.loads(path.read_text(encoding="utf-8")):
            with self.subTest(model=case["model"]["id"]):
                self.assertEqual(kv_bytes(case["model"], case["fields"]), case["bytes"])

    def test_minimax_counts_early_indexers_without_an_explicit_mask(self):
        path = Path(__file__).with_name("fixtures") / "gguf-geometry.json"
        case = next(item for item in json.loads(path.read_text(encoding="utf-8"))
                    if item["fields"]["general.architecture"] == "minimax-m3")
        fields = case["fields"]
        early = {f"blk.{index}.indexer.q_proj.weight" for index in range(3)}
        self.assertEqual(kv_bytes(case["model"], fields, tensor_names=early), 1415577600)
        fields["minimax-m3.attention.indexer.types"] = [False] * 3 + [True] * 57
        self.assertEqual(kv_bytes(case["model"], fields, tensor_names=early), case["bytes"])

    def test_ernie_full_checkpoint_and_mla_cache_type(self):
        path = Path(__file__).with_name("fixtures") / "gguf-geometry.json"
        case = next(item for item in json.loads(path.read_text(encoding="utf-8"))
                    if item["fields"]["general.architecture"] == "ernie5_5")
        model, fields = case["model"], case["fields"]
        fields["ernie5_5.block_count"] = 43
        fields["ernie5_5.attention.compress_ratios"] = [128] + ([128] * 6 + [0]) * 6
        self.assertEqual(kv_bytes(model, fields), 305922048)
        self.assertEqual(kv_bytes({**model, "slots": 2}, fields), 2 * 305922048)
        with self.assertRaisesRegex(ValueError, "requires an F16 cache"):
            kv_bytes({**model, "cache": "q8_0"}, fields)
