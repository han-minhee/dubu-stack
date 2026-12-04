#!/usr/bin/env python3
"""Verify the unsigned BuildKit OCI archive before copying it to a registry."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile


SHA256 = re.compile(r"[0-9a-f]{64}")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
CONFIG = "application/vnd.oci.image.config.v1+json"
EMPTY_CONFIG = "application/vnd.oci.empty.v1+json"
LAYER_TYPES = {"application/vnd.oci.image.layer.v1.tar" + suffix for suffix in ("", "+gzip", "+zstd")}
SOURCE = "https://github.com/han-minhee/unsown-llm"
RUNTIME_USER = "10001:10001"
SPDX = "https://spdx.dev/Document"
SLSA = {"https://slsa.dev/provenance/v0.2", "https://slsa.dev/provenance/v1"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_statement(statement, predicate_type, runtime):
    require(statement["_type"] in {"https://in-toto.io/Statement/v0.1", "https://in-toto.io/Statement/v1"}
            and statement["predicateType"] == predicate_type,
            "attestation statement does not match its descriptor")
    require(any(subject["digest"].get("sha256") == runtime.removeprefix("sha256:")
                for subject in statement["subject"]), "attestation subject does not match the runtime")
    predicate = statement["predicate"]
    if predicate_type == SPDX:
        require(predicate["spdxVersion"].startswith("SPDX-") and isinstance(predicate["packages"], list)
                and predicate["packages"], "SPDX attestation has no package inventory")
    else:
        build_type = predicate.get("buildDefinition", {}).get("buildType") or predicate.get("buildType")
        require(isinstance(build_type, str) and build_type, "SLSA attestation has no build type")


def verify_archive(path, source_commit, index_digest=None, archive_sha256=None):
    require(REVISION.fullmatch(source_commit), "source commit must be the full lowercase Git SHA")
    require(index_digest is None or DIGEST.fullmatch(index_digest), "invalid expected OCI index digest")
    require(archive_sha256 is None or SHA256.fullmatch(archive_sha256), "invalid expected archive SHA-256")
    with path.open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        require(archive_sha256 is None or archive_sha == archive_sha256, "archive SHA-256 mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            members = archive.getmembers()
            require(len({member.name for member in members}) == len(members), "duplicate OCI archive paths")

            def member_content(name, descriptor=None, document=True):
                member = archive.getmember(name)
                require(member.isfile(), f"{name}: expected a regular file")
                if descriptor is not None:
                    size = descriptor["size"]
                    require(type(size) is int and size == member.size and size > 0, f"{name}: wrong blob size")
                with archive.extractfile(member) as content:
                    if document:
                        require(member.size <= 32 * 1024 * 1024, f"{name}: oversized metadata")
                        data = content.read()
                        sha = hashlib.sha256(data).hexdigest()
                    else:
                        sha = hashlib.file_digest(content, "sha256").hexdigest()
                if descriptor is not None:
                    require(descriptor["digest"] == f"sha256:{sha}", f"{name}: blob digest mismatch")
                return json.loads(data) if document else None

            def blob(descriptor, media_type=None, document=True):
                require(media_type is None or descriptor["mediaType"] == media_type, "unexpected OCI media type")
                digest = descriptor["digest"]
                require(DIGEST.fullmatch(digest), "invalid OCI blob digest")
                name = "blobs/sha256/" + digest.removeprefix("sha256:")
                return member_content(name, descriptor, document)

            require(member_content("oci-layout")["imageLayoutVersion"] == "1.0.0", "invalid OCI layout version")
            outer = member_content("index.json")
            require(outer["schemaVersion"] == 2 and len(outer["manifests"]) == 1,
                    "archive must contain one published image index")
            index_descriptor = outer["manifests"][0]
            index = blob(index_descriptor, INDEX)
            digest = index_descriptor["digest"]
            require(index_digest is None or index_digest == digest, "OCI index digest mismatch")
            require(index["schemaVersion"] == 2 and index["mediaType"] == INDEX, "invalid OCI image index")
            targets = index["manifests"]
            runtimes = [entry for entry in targets if entry.get("platform", {}).get("os") == "linux"
                        and entry.get("platform", {}).get("architecture") == "amd64"]
            require(len(runtimes) == 1, "index requires exactly one Linux amd64 runtime")
            runtime_descriptor = runtimes[0]
            runtime = runtime_descriptor["digest"]
            manifest = blob(runtime_descriptor, MANIFEST)
            require(manifest["schemaVersion"] == 2 and manifest["mediaType"] == MANIFEST,
                    "invalid runtime manifest")
            config = blob(manifest["config"], CONFIG)
            require(config["os"] == "linux" and config["architecture"] == "amd64", "invalid runtime config platform")
            runtime_config = config["config"]
            require(runtime_config.get("User") == RUNTIME_USER, "invalid appliance runtime user")
            labels = runtime_config["Labels"]
            require(labels.get("org.opencontainers.image.revision") == source_commit
                    and labels.get("org.opencontainers.image.source") == SOURCE, "runtime source labels do not match")
            layers = manifest["layers"]
            diff_ids = config["rootfs"]["diff_ids"]
            require(layers and config["rootfs"]["type"] == "layers" and len(layers) == len(diff_ids)
                    and all(DIGEST.fullmatch(item) for item in diff_ids), "invalid runtime rootfs inventory")
            for layer in layers:
                require(layer["mediaType"] in LAYER_TYPES, "invalid runtime layer media type")
                blob(layer, document=False)

            attestations = []
            predicates = set()
            for descriptor in targets:
                if descriptor is runtime_descriptor:
                    continue
                annotations = descriptor.get("annotations", {})
                require(annotations.get("vnd.docker.reference.type") == "attestation-manifest"
                        and annotations.get("vnd.docker.reference.digest") == runtime,
                        "unexpected index entry or attestation linked to a different runtime")
                attestation = blob(descriptor, MANIFEST)
                require(attestation["schemaVersion"] == 2 and attestation["mediaType"] == MANIFEST,
                        "invalid attestation manifest")
                attestation_config = attestation["config"]
                require(attestation_config["mediaType"] in {CONFIG, EMPTY_CONFIG}, "invalid attestation config media type")
                body = blob(attestation_config)
                require(attestation_config["mediaType"] != EMPTY_CONFIG or body == {}, "attestation config is not empty")
                attestations.append(descriptor["digest"])
                for layer in attestation["layers"]:
                    statement = blob(layer, "application/vnd.in-toto+json")
                    kind = layer["annotations"]["in-toto.io/predicate-type"]
                    require(kind == SPDX or kind in SLSA, "unsupported attestation predicate")
                    verify_statement(statement, kind, runtime)
                    predicates.add(kind)
            require(SPDX in predicates and predicates & SLSA, "archive requires both SPDX SBOM and SLSA provenance")
    return {"archive_sha256": archive_sha, "source_revision": source_commit, "oci_index": digest,
            "oci_runtime": runtime, "oci_config": manifest["config"]["digest"],
            "runtime_user": runtime_config["User"], "rootfs_diff_ids": diff_ids,
            "layer_digests": [layer["digest"] for layer in layers], "oci_attestations": attestations,
            "verified_predicates": sorted(predicates)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--index-digest")
    parser.add_argument("--archive-sha256")
    args = parser.parse_args()
    try:
        proof = verify_archive(args.archive, args.source_commit, args.index_digest, args.archive_sha256)
    except (OSError, EOFError, tarfile.TarError, ValueError, TypeError, AttributeError, KeyError) as exc:
        sys.exit(f"verify_oci_archive: {exc}")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
