import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

from dubu_llm.quantsearch import gsq, rco


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
class QuantExperimentTest(unittest.TestCase):
    def test_gsq_block_layout(self):
        import numpy as np

        rng = np.random.default_rng(122)
        for kind, size in ((10, 84), (11, 110)):
            with self.subTest(kind=kind):
                blocks = rng.integers(0, 256, size=(8, size), dtype=np.uint8)
                np.testing.assert_array_equal(gsq.pack(*gsq.unpack(blocks, kind), kind), blocks)

    def test_scores_only_matched_native_logit_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher = Path(directory) / "teacher.kld"
            probe = Path(directory) / "probe.kld"
            geometry = b"_logits_" + struct.pack("<III", 4, 3, 1)
            row = struct.pack("<ff4H", 0.5, -2, 1, 2, 3, 0)
            teacher.write_bytes(geometry + struct.pack("<4I", 0, 1, 2, 0) + row)
            probe.write_bytes(geometry + struct.pack("<4I", 1, 1, 2, 0) + row)
            values, fingerprint = rco.logits(teacher, 2)
            self.assertEqual(values.tolist(), [[-1.5, -1.0, -0.5]])
            with self.assertRaisesRegex(ValueError, "tokens or geometry differ"):
                rco.logits(probe, 2, fingerprint)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class RcoBudgetTest(unittest.TestCase):
    def test_refined_blocks_decode_and_keep_the_seed_error_bound(self):
        import numpy as np
        import torch

        for kind, size in ((10, 84), (11, 110)):
            with self.subTest(kind=kind):
                packed = np.zeros((2, size), dtype=np.uint8)
                packed[:, -1] = 60
                reference = np.full((2, 256), 0.1, dtype=np.float32)
                weights = np.ones_like(reference)
                result, seed_error, error = gsq.refine(
                    packed, reference, weights, kind, torch.Generator().manual_seed(3), 4, torch.device("cpu"))
                self.assertEqual(result.shape, packed.shape)
                self.assertTrue(0 <= error <= seed_error)

    def test_decodes_bf16_reference_rows(self):
        values = gsq.reference_rows(struct.pack("<4H", 0x3f80, 0xc000, 0, 0x3f00), 30, 2, 2)
        self.assertEqual(values.tolist(), [[1.0, -2.0], [0.0, 0.5]])

    def test_retraction_keeps_expected_budget_after_training(self):
        import math

        def objective(choice):
            return (choice[1] * choice[2] - 1).square()

        scores, losses = rco.optimize([0.0, 0.5, 0.0, 0.25, 0.5], [2, 3], 0.6, objective,
                                      steps=12, seed=9)
        expected = 0.5 * math.exp(-scores[0][1]) + sum(
            price * math.exp(-score) for score, price in zip(scores[1], (0.0, 0.25, 0.5)))
        self.assertAlmostEqual(expected, 0.6, places=12)
        self.assertEqual(len(losses), 12)
