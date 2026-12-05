import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from dubu_llm.evidence.verify_oci_archive import CONFIG, EMPTY_CONFIG, INDEX, MANIFEST, SOURCE, SPDX, verify_archive


COMMIT = "1" * 40
PROVENANCE = "https://slsa.dev/provenance/v1"


def sha(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def encoded(document):
    return json.dumps(document, separators=(",", ":")).encode()


def make_archive(path, *, wrong_subject=False, missing_sbom=False, bad_inventory=False,
                 corrupt_blob=False, duplicate_path=False, attestation_config=EMPTY_CONFIG,
                 runtime_user="10001:10001"):
    files = {"oci-layout": encoded({"imageLayoutVersion": "1.0.0"})}

    def blob(content, media_type, **extra):
        raw = content if isinstance(content, bytes) else encoded(content)
        digest = sha(raw)
        files["blobs/sha256/" + digest[7:]] = raw
        return {"digest": digest, "size": len(raw), "mediaType": media_type, **extra}

    raw_layer = io.BytesIO()
    with tarfile.open(fileobj=raw_layer, mode="w"):
        pass
    layer = blob(gzip.compress(raw_layer.getvalue(), mtime=0), "application/vnd.oci.image.layer.v1.tar+gzip")
    config = blob({"architecture": "amd64", "os": "linux", "config": {"User": runtime_user, "Labels": {
        "org.opencontainers.image.revision": COMMIT, "org.opencontainers.image.source": SOURCE,
    }}, "rootfs": {"type": "layers", "diff_ids": [sha(raw_layer.getvalue())]}}, CONFIG)
    runtime = blob({"schemaVersion": 2, "mediaType": MANIFEST, "config": config, "layers": [layer]},
                   MANIFEST, platform={"architecture": "amd64", "os": "linux"})
    statements = []
    predicates = {PROVENANCE: {"buildDefinition": {"buildType": "buildkit"}}}
    if not missing_sbom:
        predicates[SPDX] = {"spdxVersion": "SPDX-2.3", "packages": [] if bad_inventory else [{"name": "test"}]}
    for name, predicate in predicates.items():
        subject = "0" * 64 if wrong_subject else runtime["digest"][7:]
        statements.append(blob({"_type": "https://in-toto.io/Statement/v1", "predicateType": name,
                                "predicate": predicate, "subject": [{"digest": {"sha256": subject}}]},
                               "application/vnd.in-toto+json", annotations={"in-toto.io/predicate-type": name}))
    attestation = blob({"schemaVersion": 2, "mediaType": MANIFEST, "config": blob({}, attestation_config),
                        "layers": statements}, MANIFEST, annotations={
        "vnd.docker.reference.digest": runtime["digest"], "vnd.docker.reference.type": "attestation-manifest",
    })
    index = blob({"schemaVersion": 2, "mediaType": INDEX, "manifests": [runtime, attestation]}, INDEX)
    files["index.json"] = encoded({"schemaVersion": 2, "mediaType": INDEX, "manifests": [index]})
    if corrupt_blob:
        key = "blobs/sha256/" + layer["digest"][7:]
        original = files[key]
        files[key] = bytes((original[0] ^ 1,)) + original[1:]
    with tarfile.open(path, "w") as archive:
        entries = list(files.items())
        if duplicate_path:
            entries.append(("index.json", files["index.json"]))
        for name, raw in entries:
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    return index["digest"], runtime["digest"]


class VerifyOCIArchiveTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "image.oci.tar"

    def test_checks_exact_archive_index_labels_and_attestations(self):
        index, runtime = make_archive(self.path)
        receipt = verify_archive(self.path, COMMIT, index, sha(self.path.read_bytes())[7:])
        self.assertEqual(receipt["oci_index"], index)
        self.assertEqual(receipt["oci_runtime"], runtime)
        self.assertEqual(receipt["runtime_user"], "10001:10001")
        self.assertEqual(set(receipt["verified_predicates"]), {SPDX, PROVENANCE})

    def test_rejects_wrong_expected_identity(self):
        make_archive(self.path)
        for args, message in (
            (("2" * 40,), "runtime source labels"),
            ((COMMIT, "sha256:" + "2" * 64), "OCI index digest mismatch"),
            ((COMMIT, None, "2" * 64), "archive SHA-256 mismatch"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                verify_archive(self.path, *args)

    def test_accepts_buildkit_legacy_attestation_config(self):
        index, _ = make_archive(self.path, attestation_config=CONFIG)
        self.assertEqual(verify_archive(self.path, COMMIT)["oci_index"], index)

    def test_rejects_root_runtime_even_with_valid_attestations(self):
        index, _ = make_archive(self.path, runtime_user="0:0")
        with self.assertRaisesRegex(ValueError, "invalid appliance runtime user"):
            verify_archive(self.path, COMMIT, index)

    def test_rejects_invalid_archive_even_when_its_index_can_be_read(self):
        for change, message in (
            ("wrong_subject", "attestation subject"),
            ("missing_sbom", "both SPDX SBOM and SLSA provenance"),
            ("bad_inventory", "no package inventory"),
            ("corrupt_blob", "blob digest mismatch"),
            ("duplicate_path", "duplicate OCI archive paths"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                make_archive(self.path, **{change: True})
                verify_archive(self.path, COMMIT)
