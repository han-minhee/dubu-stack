from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from unsown_llm.release import verify_wheel


COMMIT = "a" * 40
GIT = ["git", "-C", "checkout"]
VERSION = "v0.1.0"
ENTRY_POINTS = "unsown_llm-0.1.0.dist-info/entry_points.txt"
BEHAVIOR_MODULE = "behavior_pipeline/cli.py"
SOURCES = {
    "pyproject.toml": b"""
[project.scripts]
unsown-llm = "unsown_llm.cli:main"
behavior-pipeline = "behavior_pipeline.cli:main"

[tool.setuptools]
packages = ["unsown_llm", "unsown_llm._assets", "behavior_pipeline"]
package-dir = {"unsown_llm._assets" = ".", behavior_pipeline = "src/behavior_pipeline"}

[tool.setuptools.package-data]
"unsown_llm._assets" = ["benchmarks/*.json"]
""",
    "unsown_llm/cli.py": b"def main(): return 0\n",
    "src/behavior_pipeline/cli.py": b"def main(): return 1\n",
    "benchmarks/overrefusal-v1.json": b"{}\n",
    "tests/test_behavior_pipeline.py": b"# source-only fixture\n",
}
WHEEL_MEMBERS = {
    "unsown_llm/cli.py": SOURCES["unsown_llm/cli.py"],
    BEHAVIOR_MODULE: SOURCES["src/behavior_pipeline/cli.py"],
    "unsown_llm/_assets/benchmarks/overrefusal-v1.json": SOURCES["benchmarks/overrefusal-v1.json"],
    ENTRY_POINTS: b"""[console_scripts]
behavior-pipeline = behavior_pipeline.cli:main
unsown-llm = unsown_llm.cli:main
""",
}


class VerifyWheelTest(unittest.TestCase):
    def git_output(self, argv, *, text=False):
        self.assertEqual(argv[:len(GIT)], GIT)
        args = argv[len(GIT):]
        if text:
            self.assertEqual(args, ["ls-tree", "-r", "--name-only", COMMIT])
            return "\n".join(SOURCES) + "\n"
        self.assertEqual(args[0], "show")
        commit, path = args[1].split(":", 1)
        self.assertEqual(commit, COMMIT)
        return SOURCES[path]

    def verify_fixture(self, members):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "unsown_llm-0.1.0-py3-none-any.whl"
            with ZipFile(path, "w") as wheel:
                for name, content in members.items():
                    wheel.writestr(name, content)
            with patch("unsown_llm.release.subprocess.check_output", side_effect=self.git_output):
                verify_wheel(path, VERSION, GIT, COMMIT)

    def test_accepts_behavior_package_and_both_console_scripts(self):
        self.verify_fixture(WHEEL_MEMBERS)

    def test_rejects_modified_behavior_module(self):
        members = WHEEL_MEMBERS | {BEHAVIOR_MODULE: b"def main(): return 2\n"}
        with self.assertRaisesRegex(ValueError, "wheel content differs.*src/behavior_pipeline/cli.py"):
            self.verify_fixture(members)

    def test_rejects_modified_or_missing_behavior_entry_point(self):
        entries = WHEEL_MEMBERS[ENTRY_POINTS]
        for modified in (
            entries.replace(b"behavior_pipeline.cli:main", b"unsown_llm.cli:main"),
            entries.replace(b"behavior-pipeline = behavior_pipeline.cli:main\n", b""),
        ):
            with self.subTest(entries=modified):
                with self.assertRaisesRegex(ValueError, "wheel entry points differ"):
                    self.verify_fixture(WHEEL_MEMBERS | {ENTRY_POINTS: modified})
