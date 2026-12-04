"""Build and verify the exact OCI artifacts used in qualification."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from .common import require

SOURCE_URL = "https://github.com/han-minhee/unsown-llm"
OCI_INDEX = "application/vnd.oci.image.index.v1+json"
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
SHA = re.compile(r"sha256:[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
VERSION = re.compile(r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
PACKAGES = {"runtime": "unsown-llm", "tools": "unsown-llm-tools"}


def inspect_archive(archive, source_commit, target):
    with tarfile.open(archive, "r:*") as image:
        def load(member):
            require(image.getmember(member).isfile(), f"expected a regular OCI member: {member}")
            with image.extractfile(member) as stream:
                return stream.read()

        def blob(entry, *, parse=True):
            sha = entry["digest"]
            require(SHA.fullmatch(sha), "invalid OCI blob digest")
            name = "blobs/sha256/" + sha.removeprefix("sha256:")
            require(image.getmember(name).size == entry["size"], "OCI blob has unexpected size")
            if not parse:
                require(image.getmember(name).isfile(), "OCI layer must be a regular file")
                with image.extractfile(name) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                require(sha == f"sha256:{digest}", "OCI layer hash mismatch")
                return entry["size"]
            raw = load(name)
            require(sha == "sha256:" + hashlib.sha256(raw).hexdigest(), "OCI blob hash mismatch")
            return json.loads(raw)

        raw = load("index.json")
        root = json.loads(raw)
        if len(root["manifests"]) == 1 and root["manifests"][0]["mediaType"] == OCI_INDEX:
            descriptor = root["manifests"][0]
            digest = descriptor["digest"]
            root = blob(descriptor)
        else:
            digest = "sha256:" + hashlib.sha256(raw).hexdigest()
        require(root.get("schemaVersion") == 2 and root.get("mediaType", OCI_INDEX) == OCI_INDEX,
                "invalid OCI index")
        runtime = [entry for entry in root["manifests"]
                   if entry.get("platform", {}).get("os") == "linux" and
                   entry.get("platform", {}).get("architecture") == "amd64"]
        require(len(runtime) == 1 and runtime[0]["mediaType"] == OCI_MANIFEST,
                "expected one Linux amd64 image")
        runtime_digest = runtime[0]["digest"]
        manifest = blob(runtime[0])
        config = blob(manifest["config"])
        require(config["os"] == "linux" and config["architecture"] == "amd64", "invalid runtime platform")
        labels = config["config"]["Labels"]
        require(labels.get("org.opencontainers.image.revision") == source_commit and
                labels.get("org.opencontainers.image.source") == SOURCE_URL and
                labels.get("io.unsown-llm.image.target") == target, "OCI labels differ from the release inputs")
        require(config["config"].get("User") == "10001:10001", "OCI image must be non-root")
        predicates = set()
        for entry in root["manifests"]:
            annotations = entry.get("annotations", {})
            if (annotations.get("vnd.docker.reference.type") != "attestation-manifest" or
                    annotations.get("vnd.docker.reference.digest") != runtime_digest):
                continue
            attestation = blob(entry)
            blob(attestation["config"])
            for layer in attestation["layers"]:
                require(layer["mediaType"] == "application/vnd.in-toto+json", "unknown attestation layer")
                statement = blob(layer)
                predicate = statement["predicateType"]
                require(layer["annotations"]["in-toto.io/predicate-type"] == predicate and
                        statement["_type"] in ("https://in-toto.io/Statement/v0.1", "https://in-toto.io/Statement/v1") and
                        any(item["digest"].get("sha256") == runtime_digest.removeprefix("sha256:")
                            for item in statement["subject"]), "OCI attestation subject mismatch")
                if predicate == "https://spdx.dev/Document":
                    require(statement["predicate"]["packages"] and
                            statement["predicate"]["spdxVersion"].startswith("SPDX-"), "empty SPDX manifest")
                    predicates.add("spdx")
                if predicate in ("https://slsa.dev/provenance/v0.2", "https://slsa.dev/provenance/v1"):
                    settings = statement["predicate"]
                    require(settings.get("buildType") or settings.get("buildDefinition", {}).get("buildType"),
                            "empty build provenance")
                    predicates.add("slsa")
        require(predicates == {"spdx", "slsa"}, "OCI image needs both SPDX and SLSA attestations")
        compressed = sum(blob(layer, parse=False) for layer in manifest["layers"])
        return {"digest": digest, "runtime_digest": runtime_digest, "compressed_bytes": compressed}


def build(args):
    checkout = args.checkout.resolve()
    git = ["git", "-C", str(checkout)]
    require((checkout / "Dockerfile").is_file() and
            not subprocess.check_output([*git, "rev-parse", "--show-prefix"], text=True).strip() and
            not subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=normal"],
                                        text=True).strip(),
            "build the release from a clean Unsown Git checkout")
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    require(COMMIT.fullmatch(commit), "could not identify the source commit")
    output = args.output.resolve()
    require(not output.exists(), "OCI archive destination already exists")
    require(output.parent.is_dir(), "create the archive directory first")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".unsown-image-") as staging:
        archive = Path(staging) / "image.tar"
        subprocess.run(["docker", "buildx", "build", "--target", args.target, "--platform", "linux/amd64",
                        "--sbom=true", "--provenance=mode=max", "--tag", f"{PACKAGES[args.target]}:build",
                        "--label", f"org.opencontainers.image.source={SOURCE_URL}",
                        "--label", f"org.opencontainers.image.revision={commit}",
                        "--label", f"io.unsown-llm.image.target={args.target}",
                        "--output", f"type=oci,dest={archive}", "."], cwd=checkout, check=True)
        report = inspect_archive(archive, commit, args.target)
        require(not output.exists(), "archive destination appeared during build")
        archive.rename(output)
    return {"schema": 1, "source_commit": commit, "target": args.target, "archive": str(output), **report}


def version(value):
    require(VERSION.fullmatch(value), "expected an immutable vMAJOR.MINOR.PATCH release version")
    return value


def registry_ref(package, suffix=""):
    return f"ghcr.io/han-minhee/{package}{suffix}"


def stage_candidates(archives, metadata, source_commit, key):
    key = key.resolve(strict=True)
    require(key.is_file(), "a local Cosign signing key is required")
    observed = subprocess.check_output(["cosign", "public-key", "--key", str(key)])
    require(observed.strip() == public_key().read_bytes().strip(), "Cosign signing key does not match the release key")
    results = {}
    for target, archive in archives.items():
        package = PACKAGES[target] + "-candidate"
        digest = metadata[target]["digest"]
        candidate = registry_ref(package)
        candidate_tag = f"candidate-{source_commit}"
        visibility(package, allowed=("private", None))
        ensure_registry_tag(candidate, candidate_tag, digest,
                            ["skopeo", "copy", "--all", "--preserve-digests", f"oci-archive:{archive}",
                             f"docker://{candidate}:{candidate_tag}"])
        visibility(package, allowed=("private",))
        reference = f"{candidate}@{digest}"
        sign(reference, key)
        results[target] = {"ref": reference, **metadata[target]}
    return results


def archive_promotion(report, archives, release_version, key):
    """Copy exact signed candidate indexes to their release packages."""
    version(release_version)
    candidates = stage_candidates(archives, report["images"], report["identities"]["source_commit"], key)
    results = {}
    for target, candidate in candidates.items():
        package = PACKAGES[target]
        destination = registry_ref(package)
        digest = candidate["digest"]
        visibility(package, allowed=("public", "private", None))
        ensure_registry_tag(destination, release_version, digest,
                            ["skopeo", "copy", "--all", "--preserve-digests", f"docker://{candidate['ref']}",
                             f"docker://{destination}:{release_version}"])
        reference = f"{destination}@{digest}"
        sign(reference, key)
        results[target] = {"ref": reference, **report["images"][target]}
    return results


def visibility(package, allowed):
    query = subprocess.run(["gh", "api", f"users/han-minhee/packages/container/{package}", "--jq", ".visibility"],
                           capture_output=True, text=True)
    if query.returncode:
        require("HTTP 404" in query.stderr, "could not inspect GHCR package visibility")
        result = None
    else:
        result = query.stdout.strip()
    require(result in allowed, f"{package}: unexpected registry visibility")
    return result


def ensure_registry_tag(repo, tag, digest, create_command):
    destination = f"{repo}:{tag}"
    current = subprocess.run(["crane", "digest", destination], capture_output=True, text=True)
    if current.returncode:
        require("MANIFEST_UNKNOWN" in current.stderr or "NAME_UNKNOWN" in current.stderr,
                f"could not establish whether {destination} exists: {current.stderr.strip()}")
        subprocess.run(create_command, check=True, stdout=None)
    else:
        require(current.stdout.strip() == digest, f"{destination} already points to a different OCI artifact")
    observed = subprocess.check_output(["crane", "digest", destination], text=True)
    require(observed.strip() == digest, f"{destination}: OCI digest readback mismatch")


def public_key():
    return Path(os.environ.get("UNSOWN_COSIGN_PUBLIC_KEY", "keys/cosign.pub")).resolve(strict=True)


def signature_command(reference):
    return ["cosign", "verify", "--key", str(public_key()), "--insecure-ignore-tlog", reference]


def verify_signature(reference, env=None):
    subprocess.run(signature_command(reference), check=True, env=env, stdout=subprocess.DEVNULL)


def sign(reference, key):
    result = subprocess.run(signature_command(reference), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode:
        subprocess.run(["cosign", "sign", "--yes", "--key", str(key), "--tlog-upload=false", reference], check=True)
        verify_signature(reference)
