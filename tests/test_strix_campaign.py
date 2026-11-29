import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bin"))
from strix_calibration import matrix
from strix_frontier_blocks import orders
from strix_frontier_quality import verify_base


def write_matrix(path, observations):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    names = ("blk.0.ffn_gate.weight.counts", "blk.0.ffn_gate.weight.in_sum", "blk.0.ffn_gate.weight.in_sum2")
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(names), 3)
    data += string("general.type") + struct.pack("<I", 8) + string("imatrix")
    data += string("imatrix.chunk_count") + struct.pack("<II", 4, 240)
    data += string("imatrix.chunk_size") + struct.pack("<II", 4, 512)
    for index, name in enumerate(names):
        data += string(name) + struct.pack("<IQIQ", 1, 1, 0, 32 * index)
    data += bytes(-len(data) % 32)
    data += b"".join(struct.pack("<f", value) + bytes(28) for value in (observations, 1, 2))
    path.write_bytes(data)


class StrixCampaignTest(unittest.TestCase):
    def test_matrix_header_does_not_certify_partial_chunk_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segment.gguf"
            write_matrix(path, 239 * 512 + 256)
            with self.assertRaisesRegex(ValueError, "incomplete or non-dense counts"):
                matrix(path, 512, 240)
            write_matrix(path, 240 * 512)
            self.assertEqual(set(matrix(path, 512, 240)), {"blk.0.ffn_gate.weight"})

    def test_native_log_probabilities_bind_ordered_tokens_and_length(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.kld"
            header = struct.pack("<8sIII", b"_logits_", 8, 3, 2)
            blocks = [struct.pack("<8I", *([value] * 8)) for value in (41, 42)]
            payload = header + b"".join(blocks) + bytes(2 * 3 * 8 * 2)
            path.write_bytes(payload)
            self.assertEqual(verify_base(path, 8, 2, 3), [hashlib.sha256(block).hexdigest() for block in blocks])
            path.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "unexpected native log-probability length"):
                verify_base(path, 8, 2, 3)

    def test_two_artifact_timing_alternates_process_order(self):
        self.assertEqual(list(orders(["candidate", "control"], 4)),
                         [["candidate", "control"], ["control", "candidate"]] * 2)


if __name__ == "__main__":
    unittest.main()
