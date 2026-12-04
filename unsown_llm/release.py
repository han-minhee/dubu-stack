"""Publish verified artifact identities and signed-tag GitHub releases."""

from configparser import ConfigParser, Error as ConfigError
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import tomllib
from zipfile import ZipFile

from . import hub, images, qualification
from .common import identity, read_json, require, save_json

REPO = "han-minhee/unsown-llm"


def archives(args):
    return {"runtime": args.runtime.resolve(strict=True), "tools": args.tools.resolve(strict=True)}


def candidates(args):
    require(images.COMMIT.fullmatch(args.source_commit), "expected a pinned Unsown Git commit")
    sources = archives(args)
    metadata = {target: images.inspect_archive(archive, args.source_commit, target)
                for target, archive in sources.items()}
    return images.stage_candidates(sources, metadata, args.source_commit, args.key)


def images_release(args):
    sources = archives(args)
    report = qualification.qualify(args.descriptor, sources)
    verify_hub_artifacts(hub.api_for(args.token_file), report, args.descriptor.resolve())
    return images.archive_promotion(report, sources, report["version"], args.key)


def verify_hub_artifacts(api, report, descriptor, *, public=False):
    def confirm(repo, revision, files):
        info = api.model_info(repo, revision=revision)
        require(not public or (not info.private and not info.gated), f"release artifact must be publicly accessible: {repo}")
        hub.confirm(api, repo, revision, files, private=info.private)

    revision = report["identities"]["catalog_revision"]
    confirm(hub.CATALOG_REPO, revision, report["catalog"])
    weight_sets = {}
    for relative in report["catalog"]:
        manifest = read_json(descriptor.parent / "catalog" / relative)
        for profile in manifest["models"]:
            for item in profile["files"]:
                key = item["repo"], item["revision"]
                weights = weight_sets.setdefault(key, {})
                locks = {field: item[field] for field in ("bytes", "sha256")}
                remote_path = item.get("source_path", item["path"])
                require(weights.setdefault(remote_path, locks) == locks, "catalog has conflicting weight locks")
    for (repo, rev), weights in weight_sets.items():
        confirm(repo, rev, weights)
    return [{"repo": repo, "revision": commit} for repo, commit in sorted(weight_sets)]


def public_artifacts(report, descriptor):
    from huggingface_hub import HfApi

    weights = verify_hub_artifacts(HfApi(token=False), report, descriptor, public=True)
    variants = {}
    with tempfile.TemporaryDirectory(prefix="unsown-anonymous-") as scratch:
        clean = {**os.environ, "DOCKER_CONFIG": scratch}
        for target, package in images.PACKAGES.items():
            images.visibility(package, allowed=("public",))
            uri = images.registry_ref(package)
            digest = report["images"][target]["digest"]
            observed = subprocess.check_output(["crane", "digest", f"{uri}:{report['version']}"], env=clean, text=True)
            require(observed.strip() == digest, f"anonymous GHCR lookup returned a different digest for {target}")
            reference = f"{uri}@{digest}"
            images.verify_signature(reference, env=clean)
            variants[target] = {"ref": reference, **report["images"][target]}
    return variants, weights


def verify_wheel(path, release_version, git, commit):
    require(path.name == f"unsown_llm-{release_version[1:]}-py3-none-any.whl",
            "wheel filename does not match the release version")
    tree = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", commit], text=True).splitlines()

    def source(name):
        return subprocess.check_output([*git, "show", f"{commit}:{name}"])

    pyproject = tomllib.loads(source("pyproject.toml").decode())
    setuptools = pyproject["tool"]["setuptools"]
    package_dirs = setuptools.get("package-dir", {})
    package_data = setuptools.get("package-data", {})
    source_paths = [PurePosixPath(name) for name in tree]
    expected = {}
    for package in setuptools["packages"]:
        module = PurePosixPath(*package.split("."))
        root = PurePosixPath(package_dirs.get(package, module))
        patterns = package_data.get(package, [])
        for original in source_paths:
            if not original.is_relative_to(root):
                continue
            relative = original.relative_to(root)
            if ((relative.parent == PurePosixPath() and relative.suffix == ".py") or
                    any(fnmatchcase(relative.as_posix(), pattern) for pattern in patterns)):
                expected[(module / relative).as_posix()] = original.as_posix()
    dist_info = f"unsown_llm-{release_version[1:]}.dist-info"
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        require(wheel.testzip() is None and len(set(names)) == len(names) and
                set(expected) == {name for name in names if not name.startswith(f"{dist_info}/")},
                "wheel payload does not match the tagged source layout")
        entry_points = ConfigParser(interpolation=None)
        entry_points.optionxform = str
        try:
            entry_points.read_string(wheel.read(f"{dist_info}/entry_points.txt").decode())
        except ConfigError as error:
            raise ValueError("wheel entry points differ from pyproject.toml") from error
        require(entry_points.sections() == ["console_scripts"] and not entry_points.defaults() and
                dict(entry_points["console_scripts"]) == pyproject["project"]["scripts"],
                "wheel entry points differ from pyproject.toml")
        for member, original in expected.items():
            require(wheel.read(member) == source(original), f"wheel content differs from the Git tag: {original}")


def git_and_wheel(args, report):
    release_version = report["version"]
    git = ["git", "-C", str(args.checkout.resolve())]
    commit = subprocess.check_output([*git, "rev-parse", f"{release_version}^{{commit}}"], text=True).strip()
    require(commit == report["identities"]["source_commit"], "Git tag and qualified source commit differ")
    verify_wheel(args.wheel, release_version, git, commit)
    subprocess.run([*git, "verify-tag", release_version], check=True)
    observed = subprocess.check_output(["gh", "api", f"repos/{REPO}/commits/{release_version}", "--jq", ".sha"],
                                       text=True).strip()
    require(observed == commit, "published Git tag and local signed tag differ")
    remote = subprocess.check_output(["gh", "api", f"repos/{REPO}", "--jq", ".visibility"], text=True).strip()
    require(remote == "public", "owner must open the audited GitHub repository before publishing the release")


def gh_release(release_version, assets, note):
    repo = ["--repo", REPO]
    command = ["gh", "api", f"repos/{REPO}/releases?per_page=100", "--paginate",
               "--jq", f'.[] | select(.tag_name == "{release_version}")']

    def fetch():
        result = subprocess.check_output(command, text=True).strip()
        return json.loads(result) if result else None

    current = fetch()
    if current is None:
        subprocess.run(["gh", "release", "create", release_version, *repo, "--verify-tag", "--title",
                        f"Unsown LLM {release_version}", "--draft", "--notes-file", str(note)], check=True)
        current = fetch()
    require(current is not None, "could not read back the GitHub release draft")
    old = {item["name"]: item for item in current["assets"]}
    for asset in assets:
        expected = "sha256:" + identity(asset)["sha256"]
        if asset.name not in old:
            require(current["draft"], "published release is missing an expected asset")
            subprocess.run(["gh", "release", "upload", release_version, str(asset), *repo], check=True)
        else:
            require(old[asset.name]["digest"] == expected, f"release asset already exists with different bytes: {asset.name}")
    current = fetch()
    observed = {item["name"]: item["digest"] for item in current["assets"]}
    require(observed == {asset.name: "sha256:" + identity(asset)["sha256"] for asset in assets},
            "GitHub release asset readback differs")
    if current["draft"]:
        subprocess.run(["gh", "release", "edit", release_version, *repo, "--draft=false"], check=True)
        current = fetch()
    require(not current["draft"], "GitHub release is still a draft")
    return current["html_url"]


def github(args):
    descriptor = args.descriptor.resolve()
    report = qualification.qualify(descriptor, archives(args))
    git_and_wheel(args, report)
    refs, weights = public_artifacts(report, descriptor)
    with tempfile.TemporaryDirectory(prefix="unsown-release-") as directory:
        stage = Path(directory)
        manifest = {
            "schema": 1, "version": report["version"], "source_commit": report["identities"]["source_commit"],
            "images": refs, "catalog": {"repo": hub.CATALOG_REPO, "revision": report["identities"]["catalog_revision"],
                                       "files": report["catalog"]},
            "weights": weights, "wheel": {"filename": args.wheel.name, **identity(args.wheel)},
        }
        qualification_path = stage / "qualification.json"
        save_json(qualification_path, report)
        manifest["qualification"] = identity(qualification_path)
        manifest_path = stage / "release-manifest.json"
        save_json(manifest_path, manifest)
        note = stage / "notes.md"
        note.write_text("Install the CLI wheel or deploy the signed runtime OCI image by digest.\n\n"
                        "Use release-manifest.json for the image and catalog pins. "
                        "See qualification.json for measured model and topology coverage.\n", encoding="utf-8")
        url = gh_release(report["version"], [args.wheel, manifest_path, qualification_path], note)
    return {"version": report["version"], "url": url, "release": manifest}
