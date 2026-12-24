"""Regression tests for CPU trace identity and compilation order."""
import os
from pathlib import Path
import runpy
import tempfile
import unittest


identities = runpy.run_path(str(Path(__file__).with_name("cpu-trace.py")))["identities"]


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def kernel(self, name, tick, value=1):
        target = self.root / name / "llvm.opt.ll"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(f"define i32 @{name}() {{ ret i32 {value} }}\n".encode())
        os.utime(target, (tick, tick))
        return target

    def test_only_entry_suffix_is_ignored(self):
        original = self.kernel("add_11111111", 100)
        before = identities(self.root)
        original.unlink()
        original.parent.rmdir()
        self.kernel("add_22222222", 100)
        after = identities(self.root)
        self.assertNotEqual(before["raw"], after["raw"])
        self.assertEqual(before["kernels"], after["kernels"])
        self.kernel("add_22222222", 100, 2)
        self.assertNotEqual(before["kernels"], identities(self.root)["kernels"])

    def test_order_and_ties(self):
        self.kernel("z_12345678", 100)
        self.kernel("a_12345678", 200)
        self.assertEqual(identities(self.root)["raw"], ["z_12345678", "a_12345678"])
        self.kernel("a_12345678", 100)
        with self.assertRaises(ValueError):
            identities(self.root)

    def test_incomplete_dump(self):
        with self.assertRaises(ValueError):
            identities(self.root)
        self.kernel("add_11111111", 100).write_bytes(b"define void @unrelated() {}")
        with self.assertRaises(ValueError):
            identities(self.root)


if __name__ == "__main__":
    unittest.main()
