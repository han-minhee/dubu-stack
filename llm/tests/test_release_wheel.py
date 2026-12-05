from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from dubu_llm.release import verify_wheel


COMMIT = "a" * 40
GIT = ["git", "-C", "checkout"]
VERSION = "v0.1.0"


def source_fixture(component):
    package = f"dubu_{component}"
    prefix = f"{component}/src/"
    scripts = {f"dubu-{component}": f"{package}.cli:main"}
    if component == "llm":
        scripts["behavior-pipeline"] = "behavior_pipeline.cli:main"
    pyproject = f"""
[project]
name = "dubu-{component}"
version = "0.1.0"
[project.scripts]
{chr(10).join(f'{name} = "{target}"' for name, target in scripts.items())}
[tool.setuptools]
package-dir = {{"" = "src"}}
include-package-data = false
[tool.setuptools.packages.find]
where = ["src"]
namespaces = false
[tool.setuptools.package-data]
{package} = ["_assets/*.json"]
"""
    modules = {
        f"{package}/__init__.py": b"",
        f"{package}/cli.py": b"def main(): return 0\n",
        f"{package}/_assets/default.json": b"{}\n",
    }
    if component == "llm":
        modules.update({"behavior_pipeline/__init__.py": b"", "behavior_pipeline/cli.py": b"def main(): return 1\n"})
    sources = {prefix + name: data for name, data in modules.items()}
    sources[f"{component}/pyproject.toml"] = pyproject.encode()
    sources[f"{component}/tests/test_cli.py"] = b"# source-only fixture\n"
    info = f"{package}-0.1.0.dist-info"
    wheels = modules | {
        f"{info}/entry_points.txt": ("[console_scripts]\n" +
            "".join(f"{name} = {target}\n" for name, target in scripts.items())).encode(),
        f"{info}/METADATA": f"Name: dubu-{component}\nVersion: 0.1.0\n".encode(),
    }
    return sources, wheels


class VerifyWheelTest(unittest.TestCase):
    def verify_fixture(self, component, members):
        sources, _ = source_fixture(component)

        def git_output(argv):
            self.assertEqual(argv[:len(GIT)], GIT)
            args = argv[len(GIT):]
            if args[0] == "ls-tree":
                self.assertEqual(args, ["ls-tree", "-r", "-z", "--name-only", COMMIT, "--", component])
                return ("\0".join(sources) + "\0").encode()
            self.assertEqual(args[0], "show")
            commit, path = args[1].split(":", 1)
            self.assertEqual(commit, COMMIT)
            return sources[path]

        with TemporaryDirectory() as directory:
            path = Path(directory) / f"dubu_{component}-0.1.0-py3-none-any.whl"
            with ZipFile(path, "w") as wheel:
                for name, content in members.items():
                    wheel.writestr(name, content)
            with patch("dubu_llm.release.subprocess.check_output", side_effect=git_output):
                verify_wheel(path, VERSION, GIT, COMMIT, component=component)

    def test_accepts_both_component_wheels(self):
        for component in ("llm", "image"):
            with self.subTest(component=component):
                self.verify_fixture(component, source_fixture(component)[1])

    def test_rejects_modified_behavior_module(self):
        members = source_fixture("llm")[1] | {"behavior_pipeline/cli.py": b"def main(): return 2\n"}
        with self.assertRaisesRegex(ValueError, "wheel content differs.*llm/src/behavior_pipeline/cli.py"):
            self.verify_fixture("llm", members)

    def test_rejects_modified_or_missing_behavior_entry_point(self):
        members = source_fixture("llm")[1]
        name = "dubu_llm-0.1.0.dist-info/entry_points.txt"
        for modified in (
            members[name].replace(b"behavior_pipeline.cli:main", b"dubu_llm.cli:main"),
            members[name].replace(b"behavior-pipeline = behavior_pipeline.cli:main\n", b""),
        ):
            with self.subTest(entries=modified):
                with self.assertRaisesRegex(ValueError, "wheel entry points differ"):
                    self.verify_fixture("llm", members | {name: modified})

    def test_rejects_missing_image_asset_and_mismatched_version(self):
        members = source_fixture("image")[1]
        missing = {name: data for name, data in members.items() if not name.endswith("default.json")}
        with self.assertRaisesRegex(ValueError, "wheel payload does not match"):
            self.verify_fixture("image", missing)
        with self.assertRaisesRegex(ValueError, "wheel metadata differs"):
            self.verify_fixture("image", members | {"dubu_image-0.1.0.dist-info/METADATA": b"Name: dubu-image\nVersion: 0.1.1\n"})
