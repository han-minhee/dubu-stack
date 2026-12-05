import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bin"))
from dubu_llm.evidence.check_sdk import DEFAULT_EMBEDDING, EMBEDDING_DIMENSIONS, UNKNOWN_EMBEDDING
from dubu_llm.evidence.verify_release import verify


IMAGE = "sha256:" + "a" * 64
SOURCE = "b" * 40
CATALOG = "c" * 40
EXPECTED = {"image_digest": IMAGE, "source_commit": SOURCE, "catalog_revision": CATALOG}


def passing_receipt():
    counters = dict(pswpin=0, pswpout=0, oom_kill=0)
    ping = dict(sent=20, received=20, mean_rtt_ms=0.45)
    cable = dict(head_tx=14, head_rx=9, worker_tx=9, worker_rx=14)
    return {
        **EXPECTED,
        "runs": {mode: {"c1": 4, "c4": 4} for mode in ("single", "tcp", "direct_one", "bond")},
        "host_deltas": {"head": counters.copy(), "worker": counters.copy()},
        "ethernet": {"head": ping.copy(), "worker": ping.copy()},
        "sdk": {"routes_checked": 5, "embeddings_status": 404,
                "sse": ["chat/completions", "responses", "messages"]},
        "worker_interruption": {"stream_failed": True, "seconds_to_failure": 2.23, "recovered": True},
        "soak": {"seconds": 3611, "concurrency": 4, "completed": 612, "failed": 0},
        "cables": {"direct_one": [cable.copy()], "bond": [cable.copy(), cable.copy()]},
    }


class VerifyReleaseTest(unittest.TestCase):
    def test_accepts_receipt_for_matching_identities(self):
        verify(passing_receipt(), EXPECTED)

    def bound_receipt(self):
        receipt = passing_receipt()
        models = ["gemma-4-31b", "inkling-2-mini"]
        receipt["catalog_manifest"] = {"sha256": "d" * 64, "nodes": 2, "generation_models": list(reversed(models))}
        receipt["sdk"].update(models=models, generation_models=models[:], legacy_completions_sse={
            model: {"done": True, "finish_reason": "stop", "usage": {"prompt_tokens": 8, "completion_tokens": 2}}
            for model in models
        })
        return receipt

    def test_bound_receipt_requires_exact_generation_selection_and_legacy_proof(self):
        receipt = self.bound_receipt()
        verify(receipt, EXPECTED)
        for field, value in (("done", False), ("finish_reason", "unknown"),
                             ("usage", {"prompt_tokens": 8, "completion_tokens": True})):
            with self.subTest(field=field):
                receipt = self.bound_receipt()
                receipt["sdk"]["legacy_completions_sse"]["inkling-2-mini"][field] = value
                with self.assertRaisesRegex(ValueError, r"requires \[DONE\], a finish reason and positive usage"):
                    verify(receipt, EXPECTED)
        receipt = self.bound_receipt()
        receipt["catalog_manifest"]["generation_models"] = ["gemma-4-31b", "another-model"]
        with self.assertRaisesRegex(ValueError, "generation IDs must match"):
            verify(receipt, EXPECTED)

    def test_bound_receipt_rejects_malformed_manifest_identity(self):
        for field, value, message in (
            ("sha256", "abcd", "exact SHA-256"),
            ("nodes", True, "supported node tier"),
            ("generation_models", ["gemma-4-31b", "gemma-4-31b"], "unique selected generation IDs"),
            ("generation_models", ["gemma-4-31b,inkling-2-mini"], "unique selected generation IDs"),
        ):
            with self.subTest(field=field, value=value):
                receipt = self.bound_receipt()
                receipt["catalog_manifest"][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    verify(receipt, EXPECTED)

    def test_accepts_base_embedding_without_optional_models(self):
        receipt = passing_receipt()
        receipt["sdk"].update(
            routes_checked=6,
            embeddings_status=200,
            models=["gemma-4-31b", DEFAULT_EMBEDDING],
            expected_embeddings=[DEFAULT_EMBEDDING],
            embeddings={DEFAULT_EMBEDDING: {"dimensions": 1024, "unit_norm": True, "batch_order": True}},
            rejected_embedding_ids=sorted((set(EMBEDDING_DIMENSIONS) - {DEFAULT_EMBEDDING}) | {UNKNOWN_EMBEDDING}),
        )
        verify(receipt, EXPECTED)
        receipt["sdk"]["embeddings"][DEFAULT_EMBEDDING]["dimensions"] = 768
        with self.assertRaisesRegex(ValueError, "native dimensions"):
            verify(receipt, EXPECTED)

    def test_accepts_both_larger_variants_when_declared_and_tested(self):
        receipt = passing_receipt()
        receipt["sdk"].update(
            routes_checked=6,
            embeddings_status=200,
            models=["gemma-4-31b", *EMBEDDING_DIMENSIONS],
            expected_embeddings=list(EMBEDDING_DIMENSIONS),
            embeddings={model: {"dimensions": size, "unit_norm": True, "batch_order": True}
                        for model, size in EMBEDDING_DIMENSIONS.items()},
            rejected_embedding_ids=[UNKNOWN_EMBEDDING],
        )
        verify(receipt, EXPECTED)
        receipt["sdk"]["expected_embeddings"].remove(DEFAULT_EMBEDDING)
        with self.assertRaisesRegex(ValueError, "requires 0.6B"):
            verify(receipt, EXPECTED)

    def test_rejects_failed_november_guardrails(self):
        receipt = passing_receipt()
        receipt["host_deltas"]["head"]["pswpin"] = 49
        receipt["host_deltas"]["worker"]["pswpin"] = 12
        receipt["ethernet"]["head"]["mean_rtt_ms"] = 0.973
        receipt["ethernet"]["worker"]["mean_rtt_ms"] = 0.975
        with self.assertRaises(ValueError) as refused:
            verify(receipt, EXPECTED)
        for host in ("head", "worker"):
            self.assertIn(f"{host} host-wide pswpin", str(refused.exception))
            self.assertIn(f"{host} Ethernet mean RTT", str(refused.exception))

    def test_rejects_wrong_artifact_and_insufficient_native_evidence(self):
        receipt = passing_receipt()
        receipt["image_digest"] = "sha256:" + "f" * 64
        receipt["runs"]["direct_one"]["c4"] = 3
        receipt["worker_interruption"]["recovered"] = False
        receipt["sdk"]["embeddings_status"] = 200
        receipt["soak"]["seconds"] = 3599
        receipt["cables"]["bond"][1]["worker_rx"] = 13
        with self.assertRaises(ValueError) as refused:
            verify(receipt, EXPECTED)
        for fragment in ("image_digest does not match", "direct_one needs", "followed by successful",
                         "SDK evidence", "at least 3600 seconds", "bond cable 2"):
            self.assertIn(fragment, str(refused.exception))


MOCK = """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

tool = Path(sys.argv[0]).name
args = sys.argv[1:]
scenario = os.environ["MOCK_SCENARIO"]
state = Path(os.environ["MOCK_STATE"])
image = "sha256:" + "a" * 64
source = "b" * 40
runtime = "sha256:" + "d" * 64
attestation = "sha256:" + "e" * 64
spdx = "sha256:" + "1" * 64
slsa = "sha256:" + "2" * 64
manifest_type = "application/vnd.oci.image.manifest.v1+json"
sbom_type = "https://spdx.dev/Document"
provenance_type = "https://slsa.dev/provenance/v1"

def digest(ref):
    return ref.rsplit("@", 1)[-1]

def write(data):
    print(json.dumps(data))

if tool == "gh":
    assert args == ["api", "--hostname", "github.com",
                    "users/han-minhee/packages/container/dubu-llm", "--jq", ".visibility"]
    print("public" if scenario == "public" else "private")
    sys.exit(0)
if tool == "cosign":
    assert args[0] == "verify" and digest(args[-1]) == image
    sys.exit(1 if scenario == "invalid_signature" else 0)

assert tool == "crane"
command, ref, *rest = args
target = ref.endswith(":v0.1.0")
if command == "digest":
    if target:
        assert state.exists() or scenario in {"different_tag", "same_tag"}
        print(("sha256:" + "f" * 64) if scenario == "different_tag" else image)
    else:
        assert ref.endswith(":candidate-" + source)
        print(image)
elif command == "config":
    assert digest(ref) == runtime
    write({"config": {"Labels": {
        "org.opencontainers.image.revision": "f" * 40 if scenario == "wrong_source" else source,
        "org.opencontainers.image.source": "https://github.com/han-minhee/dubu",
    }}})
elif command == "manifest" and target:
    if state.exists() or scenario in {"different_tag", "same_tag"}:
        write({})
    else:
        print("DENIED" if scenario == "denied" else "MANIFEST_UNKNOWN: manifest unknown", file=sys.stderr)
        sys.exit(1)
elif command == "manifest" and digest(ref) == image:
    write({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
           "manifests": [
               {"mediaType": manifest_type, "digest": runtime,
                "platform": {"os": "linux", "architecture": "amd64"}},
               {"mediaType": manifest_type, "digest": attestation,
                "annotations": {"vnd.docker.reference.digest": runtime,
                                "vnd.docker.reference.type": "attestation-manifest"}},
           ]})
elif command == "manifest" and digest(ref) == attestation:
    write({"layers": [{"mediaType": "application/vnd.in-toto+json", "digest": blob,
                       "annotations": {"in-toto.io/predicate-type": kind}}
                      for blob, kind in [(spdx, sbom_type), (slsa, provenance_type)]]})
elif command == "blob":
    blob = digest(ref)
    assert blob in {spdx, slsa}
    kind = sbom_type if blob == spdx else provenance_type
    subject = "f" * 64 if scenario == "wrong_subject" else runtime.removeprefix("sha256:")
    write({"_type": "https://in-toto.io/Statement/v1", "predicateType": kind,
           "subject": [{"digest": {"sha256": subject}}],
           "predicate": {"spdxVersion": "SPDX-2.3", "packages": [{"name": "dubu-llm"}]}
           if blob == spdx else {"buildDefinition": {"buildType": "test-local"}}})
elif command == "tag":
    assert digest(ref) == image and rest == ["v0.1.0"]
    state.touch()
else:
    raise AssertionError(args)
"""


@unittest.skipUnless(shutil.which("jq") and shutil.which("bash"), "requires jq and Bash")
class PromotionTest(unittest.TestCase):
    def promote(self, scenario, *, qualified=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tool in ("gh", "cosign", "crane"):
                path = root / tool
                path.write_text(MOCK)
                path.chmod(0o700)
            receipt = root / "receipt.json"
            evidence = passing_receipt()
            if qualified:
                model = "gemma-4-31b"
                digest = "d" * 64
                evidence["catalog_manifest"] = {"sha256": digest, "nodes": 1, "generation_models": [model]}
                evidence["sdk"].update(models=[model], legacy_completions_sse={
                    model: {"done": True, "finish_reason": "stop",
                            "usage": {"prompt_tokens": 8, "completion_tokens": 2}},
                })
                evidence["catalog_matrix"] = {
                    "sha256": "e" * 64, "manifest_sha256": digest,
                    "models": {model: {"cells": 15, "requests": 105}},
                    "host_deltas": [dict(pswpin=0, pswpout=0, oom_kill=0)],
                    "native_placement": {model: {"sha256": "f" * 64, "placement": "pooled",
                                                  "offloaded_layers": 61, "weight_mib": {"ROCm0": 17459.85}}},
                }
            receipt.write_text(json.dumps(evidence))
            state = root / "tag-created"
            env = {
                **os.environ, "PATH": os.pathsep.join([str(root), os.environ["PATH"]]),
                "TMPDIR": str(root), "MOCK_SCENARIO": scenario, "MOCK_STATE": str(state),
            }
            result = subprocess.run(
                ["bash", ROOT / "bin/promote_candidate.sh", "v0.1.0", receipt, IMAGE, SOURCE, CATALOG],
                capture_output=True, text=True, env=env, check=False, timeout=20,
            )
            return result, state.exists()

    def test_promotes_exact_private_digest_and_reuses_existing_tag(self):
        for scenario, created in (("missing", True), ("same_tag", False)):
            with self.subTest(scenario=scenario):
                result, wrote = self.promote(scenario)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(IMAGE, result.stdout)
                self.assertEqual(wrote, created)

    def test_never_promotes_without_a_full_native_catalog_matrix(self):
        result, wrote = self.promote("missing", qualified=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("catalog_matrix evidence is required", result.stderr)
        self.assertFalse(wrote)

    def test_never_updates_tag_on_mismatch_or_unverified_absence(self):
        for scenario, reason in (
            ("different_tag", "different digest"), ("denied", "version tag is absent"),
            ("wrong_source", "source labels"), ("wrong_subject", "attestation statement"),
            ("public", "private GHCR"), ("invalid_signature", ""),
        ):
            with self.subTest(scenario=scenario):
                result, wrote = self.promote(scenario)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse(wrote)


if __name__ == "__main__":
    unittest.main()
