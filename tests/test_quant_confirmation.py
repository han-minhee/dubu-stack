import unittest

from unsown_llm.quantsearch.confirmation import compare, percentile, tail_sampler, task_gain
from unsown_llm.quantsearch.pareto import Point, beats, front
from unsown_llm.quantsearch.spec import load


class ConfirmationTests(unittest.TestCase):
    def test_larger_fitting_candidate_can_win_and_missing_pair_is_inconclusive(self):
        metrics = {"decode": "speed", "prose": "mean-kld"}
        control = {"bytes": 300, "samples": {"decode": {"a": 10, "b": 11}, "prose": {"a": [1], "b": [2]}}}
        candidate = {"bytes": 301, "fits": {"1-node": True},
                     "samples": {"decode": {"a": 11, "b": 12}, "prose": {"a": [1], "b": [2]}}}
        self.assertEqual(compare(candidate, control, metrics, draws=1000)["verdict"], "win")
        candidate["samples"]["prose"].pop("b")
        result = compare(candidate, control, metrics, draws=1000)
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["missing"], ["prose"])
        candidate["fits"]["1-node"] = False
        self.assertEqual(compare(candidate, control, metrics, draws=1000)["failed"], ["fit/1-node"])

    def test_byte_saving_alone_does_not_win(self):
        metrics = {"decode": "speed"}
        samples = {"decode": {"a": 10, "b": 11}}
        result = compare({"bytes": 290, "fits": {"1-node": True}, "samples": samples},
                         {"bytes": 300, "samples": samples}, metrics, draws=1000)
        self.assertEqual(result["verdict"], "no-credible-gain")

    def test_search_can_disable_the_relative_size_objective(self):
        baseline = Point("baseline", 100, 1, tps=10)
        larger = Point("larger", 120, 1, tps=11)
        self.assertFalse(beats(larger, baseline)[0])
        self.assertTrue(beats(larger, baseline, {"size_slack_pct": None})[0])
        self.assertEqual(front([baseline, larger], size_objective=False), [larger])

    def test_quality_regression_blocks_byte_and_speed_improvement(self):
        metrics = {"prefill": "speed", "prose": "p99-kld"}
        control = {"bytes": 300, "samples": {"prefill": {"a": 100, "b": 110},
                                             "prose": {"a": [1, 2], "b": [2, 4]}}}
        candidate = {"bytes": 295, "fits": {"1-node": True}, "samples": {"prefill": {"a": 110, "b": 121},
                                               "prose": {"a": [1.1, 2.2], "b": [2.2, 4.4]}}}
        result = compare(candidate, control, metrics, draws=1000)
        self.assertEqual(result["verdict"], "tradeoff")
        self.assertEqual(result["failed"], ["prose"])
        self.assertAlmostEqual(result["metrics"]["prose"]["gain"], -10.0)

    def test_sampled_tail_uses_pooled_tokens(self):
        blocks = [[3, 1, 3, 2], [9, 5, 4, 5], [10]]
        indices = [1, 1, 0]
        self.assertEqual(tail_sampler(blocks)(indices), percentile(blocks[1] * 2 + blocks[0], 0.99))

    def test_zero_discordance_still_has_sampling_uncertainty(self):
        gain, lower, upper = task_gain([1, 0] * 25, [1, 0] * 25, 0.05)
        self.assertEqual(gain, 0)
        self.assertLess(lower, -3)
        self.assertGreater(upper, 3)

    def test_qwen_calibration_context_ablation_uses_same_selection(self):
        first, second = load("qwen3-8-27b")["calibration"]
        for field in ("selection_seed", "tokens", "corpora"):
            self.assertEqual(first[field], second[field])
        self.assertNotEqual(first["ctx"], second["ctx"])


if __name__ == "__main__":
    unittest.main()
