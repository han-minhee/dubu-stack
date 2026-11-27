import copy
from email.message import Message
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "appliance"))
from catalog import (GIB, GGUF, HFRedirect, LAZY_TABLE, aligned, digest_file, inspect_model, kv_bytes, remote_file,
                     resident_model_bytes, row_size, select_models, stage, validate)
import entrypoint
from router import MODEL_LOAD_TIMEOUT_SECONDS


def tensor_file(tensor="weight", offset=0, architecture="llama", *, tensor_type=8, **metadata):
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
        header += string(tensor) + struct.pack("<IQIQ", 1, 32, tensor_type, offset)
    return header.ljust(aligned(len(header), 32), b"\0") + bytes(row_size(32, tensor_type) if tensor is not None else 0)


def candidate():
    return json.loads(Path("configs/1-node.json").read_text())


class CatalogTest(unittest.TestCase):
    def test_tier_requires_qualification(self):
        for count in (1, 2, 4):
            manifest = json.loads(Path(f"configs/{count}-node.json").read_text())
            self.assertEqual(validate(manifest, count, allow_candidate=True), manifest)
            with self.assertRaisesRegex(ValueError, "not qualified"):
                validate(manifest, count)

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
        default = manifest["models"][0]["id"]
        other = {**manifest["models"][0], "id": "inkling-2-mini", "placement": "head"}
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
        with self.assertRaisesRegex(ValueError, "must be in HALO_GENERATION_MODELS"):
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

    def test_generation_reasoning_budget_validation_and_wrapper_arguments(self):
        manifest = candidate()
        generation, embedding = manifest["models"][:2]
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

        wrapper = Path(entrypoint.__file__).with_name("gpu-wrapper.py")
        with tempfile.TemporaryDirectory() as directory:
            weight = Path(directory) / "control.gguf"
            for budget, expected in ((None, None), (0, "0"), (96, "96")):
                with self.subTest(budget=budget):
                    if budget is None:
                        generation.pop("reasoning_budget_tokens", None)
                    else:
                        generation["reasoning_budget_tokens"] = budget
                    validate(manifest, 1, allow_candidate=True)
                    profile = {**generation, "peers": [], "split": [80]}
                    argv = [str(wrapper), "-m", str(weight), "--ctx-size", "1024"]
                    with patch.object(sys, "argv", argv), patch.object(
                        Path, "read_text", return_value=json.dumps({str(weight.resolve()): profile}),
                    ), patch("os.execv") as launch, patch.dict(os.environ):
                        runpy.run_path(str(wrapper))
                    args = launch.call_args.args[1]
                    if expected is None:
                        self.assertNotIn("--reasoning-budget", args)
                    else:
                        self.assertEqual(args[args.index("--reasoning-budget") + 1], expected)

    def test_prompt_cache_ram_is_generation_only_and_disable_only(self):
        manifest = candidate()
        generation, embedding = manifest["models"][:2]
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

    def test_gpu_wrapper_applies_prompt_cache_ram_only_to_locked_model(self):
        wrapper = Path(entrypoint.__file__).with_name("gpu-wrapper.py")
        profile = {**candidate()["models"][0], "peers": [], "split": [80]}
        with tempfile.TemporaryDirectory() as directory:
            locked = str((Path(directory) / "locked.gguf").resolve())
            legacy = str((Path(directory) / "legacy.gguf").resolve())
            profiles = {
                locked: {**profile, "prompt_cache_ram_mib": 0},
                legacy: {**profile, "id": "inkling-2-mini"},
            }

            def invoke(weight, *upstream):
                argv = [str(wrapper), "-m", weight, "--ctx-size", "1024", *upstream]
                with patch.object(sys, "argv", argv), patch.object(
                    Path, "read_text", return_value=json.dumps(profiles),
                ), patch("os.execv") as launch, patch.dict(os.environ, {"LLAMA_ARG_CACHE_RAM": "8192"}):
                    runpy.run_path(str(wrapper))
                    launch.assert_called_once()
                    self.assertNotIn("LLAMA_ARG_CACHE_RAM", os.environ)
                    return launch.call_args.args[1]

            for weight in (locked, legacy, locked):
                with self.subTest(weight=weight):
                    args = invoke(weight)
                    self.assertEqual(args.count("--cache-ram"), int(weight == locked))
                    if weight == locked:
                        index = args.index("--cache-ram")
                        self.assertEqual(args[index + 1], "0")
            args = invoke(legacy, "--cache-ram", "8192")
            index = args.index("--cache-ram")
            self.assertEqual(args[index + 1], "8192")
            self.assertEqual(args.count("--cache-ram"), 1)

            for flag in ("-cram", "-cram8192", "-cram=8192", "--cache-ram", "--cache-ram=8192",
                         "--cache-ram8192", "--cache_ram", "--cache_ram=8192"):
                with self.subTest(flag=flag), self.assertRaisesRegex(SystemExit, "upstream prompt cache RAM"):
                    invoke(locked, flag)

            profiles[locked]["prompt_cache_ram_mib"] = False
            with self.assertRaisesRegex(SystemExit, "prompt_cache_ram_mib"):
                invoke(locked)

    def test_selects_default_and_optional_embeddings(self):
        manifest = validate(candidate(), 1, allow_candidate=True)
        generation = manifest["models"][0]["id"]
        for optional, expected in (
            ("", [generation, "qwen3-embedding-0.6b"]),
            ("qwen3-embedding-4b", [generation, "qwen3-embedding-0.6b", "qwen3-embedding-4b"]),
            ("qwen3-embedding-8b", [generation, "qwen3-embedding-0.6b", "qwen3-embedding-8b"]),
            ("qwen3-embedding-8b,qwen3-embedding-4b", [model["id"] for model in manifest["models"]]),
        ):
            with self.subTest(optional=optional):
                selected = select_models(manifest, optional)
                self.assertEqual([model["id"] for model in selected["models"]], expected)
                self.assertEqual(len(manifest["models"]), 4)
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

    def test_head_preloads_selected_models_and_reserves_head_local_capacity(self):
        manifest = json.loads(Path("configs/2-node.json").read_text())
        peer = "10.0.0.2:50052"
        for count, opt_in, head_gib in (
            (1, "", 105),
            (2, "", 103),
            (4, "qwen3-embedding-4b,qwen3-embedding-8b", 91),
        ):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                declaration = {**manifest, "models": manifest["models"][:1]} if count == 1 else manifest
                selected = [model["id"] for model in declaration["models"][:count]]
                stage_mock = Mock(return_value={model["id"]: (root / model["id"], model["kv_bytes"])
                                               for model in declaration["models"] if model["id"] in selected})
                request_mock = Mock(return_value=b'{"status":"success"}')
                gateway_mock = Mock()
                verify = "direct" if count == 2 else "buffered"
                from contextlib import nullcontext
                with patch.dict(os.environ, {"NODE_GIB_LIST": "117,112", "HALO_OPTIONAL_EMBEDDINGS": opt_in,
                                             "HALO_CACHE_VERIFY_MODE": verify}), \
                     patch.multiple(entrypoint, RUN=root, CACHE=root, stage=stage_mock,
                                    load_manifest=Mock(return_value=(declaration, "", "", "")),
                                    read_peers=Mock(return_value=[peer]), lemond_request=request_mock,
                                    configure_gateway=gateway_mock, terminate=Mock()), \
                     patch.object(entrypoint.subprocess, "Popen", return_value=Mock(poll=lambda: 0)), \
                     (patch.object(Path, "symlink_to", Mock()) if os.name == "nt" else nullcontext()), \
                     patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "supervised head process exited"):
                    entrypoint.head(117, "usb4")
                self.assertEqual([model["id"] for model in stage_mock.call_args.args[0]["models"]], selected)
                self.assertEqual(stage_mock.call_args.kwargs["verify_mode"], verify)
                self.assertEqual([args[1]["model_name"] for args, _ in request_mock.call_args_list[1:]], selected)
                self.assertEqual([kwargs["timeout"] for _, kwargs in request_mock.call_args_list[1:]],
                                 [MODEL_LOAD_TIMEOUT_SECONDS] * count)
                gateway_mock.assert_called_once_with(allow_embeddings=count > 1)
                profiles = {model["id"]: model for model in json.loads((root / "profiles.json").read_text()).values()}
                self.assertEqual(profiles[selected[0]]["split"], [head_gib, 104])
                self.assertEqual(profiles[selected[0]]["peers"], [peer])
                self.assertTrue(all(not profiles[name]["peers"] for name in selected[1:]))
                configuration = json.loads((root / "lemonade/config.json").read_text())
                self.assertEqual(configuration["max_loaded_models"], max(1, count - 1))

    def test_head_rejects_oversized_manifest_before_staging_weights(self):
        manifest = json.loads(Path("configs/2-node.json").read_text())
        generation = manifest["models"][0]
        generation["files"][0]["bytes"] = 82 * (1024 ** 3)
        generation["placement"] = "head"
        generation["kv_bytes"] = None
        stage_mock = Mock()
        with patch.dict(os.environ, {"NODE_GIB_LIST": "95,95"}, clear=True), \
             patch.multiple(entrypoint, stage=stage_mock, read_peers=Mock(return_value=["10.0.0.2:50052"]),
                            load_manifest=Mock(return_value=(manifest, "", "", ""))), \
             self.assertRaisesRegex(ValueError, "gemma-4-31b: profile exceeds its GTT budget"):
            entrypoint.head(95, "usb4")
        stage_mock.assert_not_called()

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

    def test_offline_cache_refuses_bad_blob(self):
        manifest = candidate()
        model = manifest["models"][0]
        manifest["models"] = [model]
        model.update(context=1024, slots=2, kv_bytes=2 * 2 * 1024 * 2 * 16 * 34)
        file = model["files"][0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "fixture.gguf"
            original.write_bytes(tensor_file())
            file["bytes"] = original.stat().st_size
            file["sha256"] = digest_file(original)
            (root / file["sha256"]).write_bytes(b"X" * file["bytes"])
            with self.assertRaisesRegex(ValueError, "failed integrity"):
                stage(manifest, root, "", "", "", offline=True)
            original.replace(root / file["sha256"])
            staging = stage(manifest, root, "", "", "", offline=True)
            path, kv = staging[model["id"]]
            self.assertEqual(kv, model["kv_bytes"])
            self.assertEqual(inspect_model(model, path), model["kv_bytes"])
            next_manifest = copy.deepcopy(manifest)
            next_manifest["reserve_gib"] = [14]
            next_path, _ = stage(next_manifest, root, "", "", "", offline=True)[model["id"]]
            self.assertNotEqual(path, next_path)


class CatalogDownloadTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = tensor_file()
        self.size = len(self.data)
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.path = "weights/example.gguf"
        self.blob = self.root / self.digest
        self.partial = self.blob.with_suffix(".part")
        self.repo = "organization/weights"
        self.revision = "d" * 40
        self.token = "test-token"
        self.offset = 17
        self.manifest = {
            "status": "qualified",
            "models": [{"id": "example", "kind": "generation", "context": 1024, "slots": 2, "cache": "q8_0",
                        "kv_bytes": 2 * 2 * 1024 * 2 * 16 * 34, "files": [
                            {"path": self.path, "bytes": self.size, "sha256": self.digest}]}],
        }
        disk = patch("catalog.shutil.disk_usage", return_value=Mock(free=20 * GIB + self.size))
        self.disk_usage = disk.start()
        self.addCleanup(disk.stop)

    def fetch(self, *, offline=False, verify_mode="buffered"):
        return stage(self.manifest, self.root, self.repo, self.revision, self.token, offline=offline,
                     verify_mode=verify_mode)

    def check_complete(self, result):
        self.assertFalse(self.partial.exists())
        model_dir, calculated = result["example"]
        self.assertEqual(calculated, self.manifest["models"][0]["kv_bytes"])
        self.assertEqual(self.blob.read_bytes(), self.data)
        self.assertTrue((model_dir / "example.gguf").samefile(self.blob))

    def response(self, status, data, **headers):
        response = io.BytesIO(data)
        response.status = status
        response.headers = Message()
        for name, value in headers.items():
            response.headers.add_header(name, str(value))
        return response

    @unittest.skipUnless(hasattr(os, "O_DIRECT") and hasattr(os, "preadv"), "requires Linux direct I/O")
    def test_direct_cache_verifies_unaligned_blob_content(self):
        self.blob.write_bytes(self.data)
        self.assertNotEqual(self.size % 4096, 0)
        try:
            os.close(os.open(self.blob, os.O_RDONLY | os.O_DIRECT))
        except OSError as exc:
            if exc.errno in {errno.EINVAL, errno.EOPNOTSUPP}:
                self.skipTest("temporary filesystem does not support direct I/O")
            raise
        self.check_complete(self.fetch(offline=True, verify_mode="direct"))
        self.blob.write_bytes(b"x" + self.data[1:])
        with self.assertRaisesRegex(ValueError, "failed integrity"):
            self.fetch(offline=True, verify_mode="direct")

    @unittest.skipUnless(hasattr(os, "O_DIRECT") and hasattr(os, "preadv"), "requires Linux direct I/O")
    def test_direct_verification_finishes_a_resumed_download(self):
        self.partial.write_bytes(self.data[:self.offset])
        try:
            os.close(os.open(self.partial, os.O_RDONLY | os.O_DIRECT))
        except OSError as exc:
            if exc.errno in {errno.EINVAL, errno.EOPNOTSUPP}:
                self.skipTest("temporary filesystem does not support direct I/O")
            raise
        self.disk_usage.return_value.free = 20 * GIB + self.size - self.offset
        response = self.response(206, self.data[self.offset:], **{"Content-Range": self.content_range()})
        with patch("catalog.remote_file", return_value=response) as remote, \
             patch("catalog.hashlib.file_digest", side_effect=AssertionError("unexpected buffered hash")):
            self.check_complete(self.fetch(verify_mode="direct"))
        remote.assert_called_once_with(self.repo, self.revision, self.path, self.token, offset=self.offset)

    @unittest.skipIf(os.name == "nt", "requires POSIX replacement of an open file")
    def test_direct_verification_keeps_replaced_partial_out_of_blob_cache(self):
        self.partial.write_bytes(self.data)

        def replace(path, *, expected):
            replacement = self.root / "replacement"
            replacement.write_bytes(b"x" * expected.st_size)
            replacement.replace(path)
            return self.digest

        with patch("catalog._digest_file_direct", side_effect=replace), patch("catalog.remote_file") as remote:
            with self.assertRaisesRegex(ValueError, "changed during verification"):
                self.fetch(offline=True, verify_mode="direct")
        remote.assert_not_called()
        self.assertFalse(self.blob.exists())

    def content_range(self):
        return f"bytes {self.offset}-{self.size - 1}/{self.size}"

    def test_interrupted_download_resumes_at_saved_offset(self):
        first = self.response(200, self.data[:self.offset], **{"Content-Length": self.size})
        second = self.response(206, self.data[self.offset:], **{
            "Content-Range": self.content_range(), "Content-Length": self.size - self.offset})
        with patch("catalog.remote_file", side_effect=(first, second)) as remote:
            with self.assertRaisesRegex(ValueError, "truncated download"):
                self.fetch()
            self.assertFalse(self.blob.exists())
            self.assertEqual(self.partial.read_bytes(), self.data[:self.offset])
            self.disk_usage.return_value.free = 20 * GIB + self.size - self.offset
            self.check_complete(self.fetch())
        self.assertEqual([call.kwargs["offset"] for call in remote.call_args_list], [0, self.offset])
        self.assertEqual(remote.call_args.args, (self.repo, self.revision, self.path, self.token))

    def test_upstream_source_path_keeps_local_gguf_name(self):
        source_path = "upstream/blob.gguf_file"
        item = self.manifest["models"][0]["files"][0]
        item.update(repo="publisher/weights", revision="e" * 40, source_path=source_path)
        self.partial.write_bytes(self.data[:self.offset])
        response = self.response(206, self.data[self.offset:], **{"Content-Range": self.content_range()})
        with patch("catalog.remote_file", return_value=response) as remote:
            self.check_complete(self.fetch())
        remote.assert_called_once_with(item["repo"], item["revision"], source_path, self.token, offset=self.offset)

    def test_full_response_restarts_without_appending_to_partial(self):
        self.partial.write_bytes(b"x" * self.offset)
        full = self.response(200, self.data, **{"Content-Length": self.size})
        with patch("catalog.remote_file", return_value=full) as remote:
            self.check_complete(self.fetch())
        self.assertEqual(remote.call_args.kwargs["offset"], self.offset)

    def test_download_keeps_the_cache_lock_held(self):
        try:
            import fcntl
        except ImportError:
            self.skipTest("requires POSIX nonblocking flock")

        if not hasattr(fcntl, "LOCK_NB"):
            self.skipTest("requires POSIX nonblocking flock")

        def respond(*_args, **_kwargs):
            with (self.root / ".lock").open("a") as peer:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self.response(200, self.data)

        with patch("catalog.remote_file", side_effect=respond):
            self.check_complete(self.fetch())

    def test_invalid_resume_headers_do_not_modify_partial(self):
        original = self.data[:self.offset]
        expected = self.content_range()
        cases = (
            (206, {"Content-Range": f"bytes 0-{self.size - 1}/{self.size}"}),
            (206, {"Content-Range": f"bytes {self.offset}-{self.size - 1}/*"}),
            (206, {"Content-Range": f"bytes {self.offset}-{self.size - 2}/{self.size}"}),
            (206, {"Content-Range": expected, "Content-Length": self.size}),
            (206, {"Content-Range": expected, "Content-Encoding": "gzip"}),
            (200, {"Content-Range": expected}),
            (200, {"Content-Length": self.size - 1}),
            (204, {}),
        )
        self.partial.write_bytes(original)
        for status, headers in cases:
            with self.subTest(status=status, headers=headers):
                response = self.response(status, self.data[self.offset:], **headers)
                with patch("catalog.remote_file", return_value=response):
                    with self.assertRaisesRegex(ValueError, "artifact"):
                        self.fetch()
                self.assertEqual(self.partial.read_bytes(), original)
                self.assertFalse(self.blob.exists())
        duplicate = self.response(206, self.data[self.offset:], **{"Content-Range": expected})
        duplicate.headers.add_header("Content-Range", expected)
        with patch("catalog.remote_file", return_value=duplicate):
            with self.assertRaisesRegex(ValueError, "duplicate artifact Content-Range"):
                self.fetch()
        self.assertEqual(self.partial.read_bytes(), original)

    def test_overlong_range_rolls_back_to_original_offset(self):
        original = self.data[:self.offset]
        self.partial.write_bytes(original)
        response = self.response(206, self.data[self.offset:] + b"excess", **{"Content-Range": self.content_range()})
        with patch("catalog.remote_file", return_value=response):
            with self.assertRaisesRegex(ValueError, "exceeded locked size"):
                self.fetch()
        self.assertEqual(self.partial.read_bytes(), original)
        self.assertFalse(self.blob.exists())

    def test_complete_partial_offline_recovery_rechecks_sha256(self):
        with patch("catalog.remote_file") as remote:
            self.partial.write_bytes(self.data[:self.offset])
            with self.assertRaisesRegex(ValueError, "missing offline artifact"):
                self.fetch(offline=True)
            self.assertEqual(self.partial.read_bytes(), self.data[:self.offset])
            self.partial.write_bytes(b"x" * self.size)
            with self.assertRaisesRegex(ValueError, "download hash mismatch"):
                self.fetch(offline=True)
            self.assertFalse(self.partial.exists())
            self.assertFalse(self.blob.exists())
            self.partial.write_bytes(self.data)
            self.check_complete(self.fetch(offline=True))
            remote.assert_not_called()

    def test_symlink_partial_is_refused(self):
        target = self.root / "unrelated"
        target.write_bytes(self.data)
        try:
            self.partial.symlink_to(target)
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        with patch("catalog.remote_file") as remote:
            with self.assertRaisesRegex(ValueError, "invalid partial artifact"):
                self.fetch()
            remote.assert_not_called()
        self.assertEqual(target.read_bytes(), self.data)
        self.assertTrue(self.partial.is_symlink())

    def test_hardlinked_partial_is_refused(self):
        target = self.root / "unrelated"
        original = self.data[:self.offset]
        target.write_bytes(original)
        os.link(target, self.partial)
        with patch("catalog.remote_file") as remote:
            with self.assertRaisesRegex(ValueError, "invalid partial artifact"):
                self.fetch()
            remote.assert_not_called()
        self.assertEqual(target.read_bytes(), original)
        self.assertTrue(self.partial.samefile(target))

    def test_remote_file_keeps_legacy_full_fetch_and_adds_range_only_for_resume(self):
        with patch("catalog.build_opener") as make_opener:
            opener = make_opener.return_value
            self.assertIs(remote_file(self.repo, self.revision, self.path, self.token), opener.open.return_value)
            full = opener.open.call_args.args[0]
            self.assertIsNone(full.get_header("Range"))
            remote_file(self.repo, self.revision, self.path, self.token, offset=self.offset)
            resume = opener.open.call_args.args[0]
            self.assertEqual(resume.get_header("Range"), f"bytes={self.offset}-")
            self.assertEqual(resume.get_header("Accept-encoding"), "identity")
            self.assertEqual(resume.get_header("Authorization"), f"Bearer {self.token}")
            self.assertNotIn("Authorization", resume.headers)
            self.assertEqual(resume.full_url, f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.path}")

    def test_private_authorization_stays_with_exact_https_origin(self):
        handler = HFRedirect()
        req = Request("https://huggingface.co/organization/weights", headers={"Range": "bytes=17-"})
        req.add_unredirected_header("Authorization", "Bearer test-token")
        same = handler.redirect_request(req, None, 302, "", {}, "https://huggingface.co:443/normalized")
        self.assertEqual(same.get_header("Authorization"), "Bearer test-token")
        self.assertEqual(same.get_header("Range"), "bytes=17-")
        for target in ("https://cdn.example.test/blob", "https://huggingface.co:444/normalized",
                       "https://huggingface.co@cdn.example.test/blob", "https://alias@huggingface.co/blob"):
            with self.subTest(target=target):
                cross = handler.redirect_request(same, None, 302, "", {}, target)
                self.assertIsNone(cross.get_header("Authorization"))
                self.assertEqual(cross.get_header("Range"), "bytes=17-")
                back = handler.redirect_request(cross, None, 302, "", {}, "https://huggingface.co/next")
                self.assertIsNone(back.get_header("Authorization"))
        with self.assertRaisesRegex(ValueError, "must use HTTPS"):
            handler.redirect_request(req, None, 302, "", {}, "http://huggingface.co/next")


if __name__ == "__main__":
    unittest.main()
