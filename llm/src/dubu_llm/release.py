"""Publish verified artifact identities and signed-tag GitHub releases."""

from configparser import ConfigParser, Error as ConfigError
from email.parser import BytesParser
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

from .source import IMAGE_COMPONENT, LLM_COMPONENT, REPO, monorepo_root


def archives(args):
    return {"runtime": args.runtime.resolve(strict=True), "tools": args.tools.resolve(strict=True)}


def candidates(args):
    require(images.COMMIT.fullmatch(args.source_commit), "expected a pinned UMA Git commit")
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
    with tempfile.TemporaryDirectory(prefix="dubu-anonymous-") as scratch:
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


def verify_wheel(path, release_version, git, commit, *, component=LLM_COMPONENT):
    version = images.version(release_version)[1:]
    require(component in {LLM_COMPONENT, IMAGE_COMPONENT}, "unknown release component")
    prefix = PurePosixPath(component)
    tree = subprocess.check_output([*git, "ls-tree", "-r", "-z", "--name-only", commit, "--", component])
    sources = {PurePosixPath(name) for name in tree.decode().split("\0") if name}

    def source(name):
        return subprocess.check_output([*git, "show", f"{commit}:{name.as_posix()}"])

    pyproject = tomllib.loads(source(prefix / "pyproject.toml").decode())
    project = pyproject["project"]
    distribution = f"dubu_{component}"
    require(project["name"] == f"dubu-{component}" and project["version"] == version,
            f"{component} package version or name differs from the release")
    require(path.name == f"{distribution}-{version}-py3-none-any.whl",
            f"{component} wheel filename does not match the release version")
    setuptools = pyproject["tool"]["setuptools"]
    require(setuptools["packages"]["find"] == {"where": ["src"], "namespaces": False}
            and setuptools["package-dir"] == {"": "src"} and not setuptools["include-package-data"],
            "unsupported release package discovery configuration")
    package_data = setuptools.get("package-data", {})
    src = prefix / "src"
    packages = set()
    for name in sources:
        if not name.is_relative_to(src) or name.name != "__init__.py":
            continue
        package = name.parent.relative_to(src)
        if all(part.isidentifier() for part in package.parts) and package.parts:
            packages.add(package)
    packages = {package for package in packages if all(
        PurePosixPath(*package.parts[:length]) in packages for length in range(1, len(package.parts))
    )}
    expected = {}
    for package in packages:
        root = src / package
        patterns = package_data.get(".".join(package.parts), [])
        for original in sources:
            if not original.is_relative_to(root):
                continue
            relative = original.relative_to(root)
            if ((relative.parent == PurePosixPath() and relative.suffix == ".py")
                    or any(fnmatchcase(relative.as_posix(), pattern) for pattern in patterns)):
                expected[(package / relative).as_posix()] = original
    require(expected, f"{component} wheel must have a tagged payload")
    dist_info = f"{distribution}-{version}.dist-info"
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        require(wheel.testzip() is None and len(set(names)) == len(names) and
                set(expected) == {name for name in names if not name.startswith(f"{dist_info}/")},
                "wheel payload does not match the tagged source layout")
        metadata_path = f"{dist_info}/METADATA"
        require(metadata_path in names, "wheel metadata is missing")
        metadata = BytesParser().parsebytes(wheel.read(metadata_path))
        require(metadata.get_all("Name") == [project["name"]] and metadata.get_all("Version") == [version],
                "wheel metadata differs from the release name or version")
        entry_points = ConfigParser(interpolation=None)
        entry_points.optionxform = str
        try:
            entry_points.read_string(wheel.read(f"{dist_info}/entry_points.txt").decode())
        except (ConfigError, KeyError) as error:
            raise ValueError("wheel entry points differ from pyproject.toml") from error
        require(entry_points.sections() == ["console_scripts"] and not entry_points.defaults() and
                dict(entry_points["console_scripts"]) == project["scripts"],
                "wheel entry points differ from pyproject.toml")
        for member, original in expected.items():
            require(wheel.read(member) == source(original), f"wheel content differs from the Git tag: {original}")


def check_tagged_versions(git, commit, version):
    for path, table in (
        ("engine/Cargo.toml", ("workspace", "package")),
        ("llm/appliance/Cargo.toml", ("package",)),
        ("llm/pyproject.toml", ("project",)),
        ("image/pyproject.toml", ("project",)),
    ):
        document = tomllib.loads(subprocess.check_output([*git, "show", f"{commit}:{path}"]).decode())
        for field in table:
            document = document[field]
        require(document["version"] == version, f"{path} does not declare Dubu {version}")


def git_and_wheel(args, report):
    release_version = report["version"]
    git = ["git", "-C", str(monorepo_root(args.checkout))]
    commit = subprocess.check_output([*git, "rev-parse", f"{release_version}^{{commit}}"], text=True).strip()
    require(commit == report["identities"]["source_commit"], "Git tag and qualified source commit differ")
    check_tagged_versions(git, commit, release_version[1:])
    verify_wheel(args.wheel, release_version, git, commit)
    verify_wheel(args.image_wheel, release_version, git, commit, component=IMAGE_COMPONENT)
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
                        f"Dubu {release_version}", "--draft", "--notes-file", str(note)], check=True)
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
    with tempfile.TemporaryDirectory(prefix="dubu-release-") as directory:
        stage = Path(directory)
        manifest = {
            "schema": 1, "version": report["version"], "source_commit": report["identities"]["source_commit"],
            "images": refs, "catalog": {"repo": hub.CATALOG_REPO, "revision": report["identities"]["catalog_revision"],
                                       "files": report["catalog"]},
            "weights": weights, "wheel": {"filename": args.wheel.name, **identity(args.wheel)},
            "image_wheel": {"filename": args.image_wheel.name, **identity(args.image_wheel)},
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
        url = gh_release(report["version"], [args.wheel, args.image_wheel, manifest_path, qualification_path], note)
    return {"version": report["version"], "url": url, "release": manifest}
