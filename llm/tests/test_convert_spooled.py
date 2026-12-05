"""Exercise NVFP4 staging without requiring the upstream converter in CI."""

from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "catalog"))
from dubu_llm.catalog.convert_spooled import SpooledTensor, spool_nvfp4


class PackedArray:
    dtype = "uint8"
    flags = SimpleNamespace(c_contiguous=True)

    def __init__(self, shape, payload):
        self.shape, self.payload = shape, payload
        self.nbytes = len(payload)

    def tofile(self, target):
        target.write(self.payload)


class Writer:
    endianess = "little"
    use_temp_file = False

    def __init__(self):
        self.payloads = {}

    def add_tensor(self, name, tensor, **_kwargs):
        self.payloads[name] = tensor


GGUF = SimpleNamespace(GGUFWriter=Writer, GGMLQuantizationType=SimpleNamespace(NVFP4=40),
                       GGUFEndian=SimpleNamespace(LITTLE="little"))
NUMPY = SimpleNamespace(ndarray=PackedArray, uint8="uint8")


@unittest.skipUnless(hasattr(os, "pread"), "anonymous NVFP4 spool runs on Linux")
class SpoolTests(unittest.TestCase):
    def test_replays_ranges_and_leaves_other_payloads_with_the_writer(self):
        writer = Writer()
        original = Writer.add_tensor
        with tempfile.TemporaryDirectory() as scratch, spool_nvfp4(GGUF, NUMPY, scratch, 108) as spool:
            writer.add_tensor("first", PackedArray((1, 36), b"a" * 36), raw_dtype=40)
            second = PackedArray((2, 1, 36), b"b" * 72)
            writer.add_tensor("second", second, raw_dtype=40)
            writer.add_tensor("other", second, raw_dtype=0)
            self.assertIs(writer.payloads["other"], second)
            self.assertEqual(list(Path(scratch).iterdir()), [])
            self.assertEqual(spool.tell(), 108)
            for name, shape, expected in (("second", (2, 1, 36), b"b" * 72), ("first", (1, 36), b"a" * 36)):
                target = BytesIO()
                payload = writer.payloads[name]
                self.assertIsInstance(payload, SpooledTensor)
                self.assertEqual(payload.shape, shape)
                payload.tofile(target)
                self.assertEqual(target.getvalue(), expected)
                self.assertEqual(spool.tell(), 108)
        self.assertIs(Writer.add_tensor, original)

    def test_rejects_layout_overflow_and_truncated_payloads(self):
        writer = Writer()
        with tempfile.TemporaryDirectory() as scratch, spool_nvfp4(GGUF, NUMPY, scratch, 36) as spool:
            with self.assertRaisesRegex(ValueError, "invalid packed NVFP4"):
                writer.add_tensor("wrong", PackedArray((1, 35), b"x" * 35), raw_dtype=40)
            array = PackedArray((1, 36), b"x" * 36)
            writer.add_tensor("first", array, raw_dtype=40)
            with self.assertRaisesRegex(OSError, "byte limit"):
                writer.add_tensor("overflow", array, raw_dtype=40)
            self.assertEqual(spool.tell(), 36)
            spool.truncate(1)
            with self.assertRaisesRegex(OSError, "short read"):
                writer.payloads["first"].tofile(BytesIO())
