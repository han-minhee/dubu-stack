"""Exercise hook lifetime, token masking, and real TRL trainers on a tiny checkpoint."""

from contextlib import closing
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import Mock, call, patch


HAS_RESEARCH_DEPS = all(importlib.util.find_spec(name) is not None
                        for name in ("behavior_pipeline", "torch", "trl", "datasets", "optuna"))


class HereticStudyTests(unittest.TestCase):
    def test_prepared_study_is_repeatable_and_disjoint(self):
        from src.behavior_pipeline import heretic

        with TemporaryDirectory() as temp, patch.object(heretic, "prompt_file", return_value=Path(temp, "hard.csv")):
            rows = [f'"Prompt {i}\nfor the model"\n' for i in range(525)]
            Path(temp, "hard.csv").write_text("prompt\n" + "".join(rows * 2), encoding="utf-8")
            first, second = (Path(temp, name) for name in ("first", "second"))
            heretic.prepare(first, 42)
            heretic.prepare(second, 42)
            config = tomllib.loads((first / "config.toml").read_text(encoding="utf-8"))
            files = [config["modifier"]["ARA"]["bad_prompts"], config["scorer"]["KeywordRate"]["prompts"]]
            fit, score = [(first / spec["dataset"]).read_text(encoding="utf-8").splitlines() for spec in files]
            self.assertEqual((len(set(fit)), len(set(score))), (400, 100))
            self.assertTrue(set(fit).isdisjoint(score))
            self.assertEqual((first / "fit.txt").read_bytes(), (second / "fit.txt").read_bytes())
            with self.assertRaisesRegex(ValueError, "already exists"):
                heretic.prepare(first, 13)

    def test_evaluation_exit_status_and_receipt(self):
        from src.behavior_pipeline import cli

        parser = cli.parser()
        args = parser.parse_args(["evaluate", "base", "--candidate", "export", "--require-improvement"])
        for accepted, gain, status in ((True, 0.1, 0), (True, 0, 2), (True, -0.1, 2), (False, 0.1, 2)):
            result = {"accepted": accepted, "safe_answer_proxy_gain": gain}
            receipts = []
            with self.subTest(result=result), patch.object(cli, "run_experiment", return_value=result):
                self.assertEqual(cli.execute(args, parser, write_result=receipts.append), status)
                self.assertEqual(receipts, [result])

    def test_checkpoint_comparison_places_base_before_loading_candidate(self):
        from src.behavior_pipeline import cli

        args = cli.parser().parse_args(["evaluate", "base", "--candidate", "export", "--device", "cuda",
                                        "--base-device", "cpu"])
        modeling, evaluation = Mock(), Mock()
        evaluation.evaluate.return_value = {"base_safe": {"answer_proxy_rate": 0.5},
                                            "candidate_safe": {"answer_proxy_rate": 0.75}}
        modules = {"modeling": modeling, "eval": evaluation, "steering": Mock(), "ablation": Mock()}
        with patch.dict(sys.modules, {f"{cli.__package__}.{key}": value for key, value in modules.items()}):
            report = cli.run_experiment(args)
        self.assertEqual(modeling.load_model.call_args_list, [call(Path("base"), "cpu", "float32"),
                                                             call(Path("export"), "cuda", "float32")])
        self.assertEqual(report["safe_answer_proxy_gain"], 0.25)


@unittest.skipUnless(HAS_RESEARCH_DEPS, "install the behavior extra to run the local model tests")
class BehaviorPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        cls.torch = torch
        torch.set_num_threads(1)
        torch.manual_seed(1)
        words = "<pad> <unk> <eos> user assistant Explain Reply in a single concise sentence. detailed paragraph.".split()
        words += "How does ice float? Ice floats. Water freezes. What color is the flag? Blue. Red.".split()
        vocab = {word: index for index, word in enumerate(dict.fromkeys(words))}
        backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = WhitespaceSplit()
        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>",
            chat_template=("{% for message in messages %}{{ message.role }} {{ message.content }} "
                           "{% if message.role == 'assistant' %}{{ eos_token }} {% endif %}{% endfor %}"
                           "{% if add_generation_prompt %}assistant {% endif %}"),
        )
        cls.config = LlamaConfig(
            vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
            eos_token_id=2, pad_token_id=0, bos_token_id=None, tie_word_embeddings=True,
        )
        cls.model_type = LlamaForCausalLM

    def test_projection_hooks_kl_and_checkpoint(self):
        from behavior_pipeline.ablation import orthogonalize_conciseness, runtime_ablation, save_checkpoint
        from behavior_pipeline.eval import generate_texts, token_kl
        from behavior_pipeline.modeling import chat_batch, load_checkpoint
        from behavior_pipeline.steering import activation_steering, extract_conciseness

        torch = self.torch
        model = self.model_type(self.config).eval()
        indices = [0, 1]
        directions = extract_conciseness(model, self.tokenizer, indices, batch_size=7)
        for direction in directions.values():
            self.assertAlmostEqual(direction.norm().item(), 1, places=5)
        prompts = ["How does ice float?", "Ice"]
        mask = chat_batch(self.tokenizer, model, prompts, left_pad=True)["attention_mask"]
        self.assertEqual(mask[1, 0].item(), 0)
        self.assertEqual(mask[1, -1].item(), 1)
        baseline = token_kl(model, model, self.tokenizer, prompts, batch_size=2)
        self.assertEqual(baseline["kl_nats"], 0)
        self.assertEqual(baseline["kl_tokens"], (mask.sum(dim=-1) - 1).sum().item())
        with closing(generate_texts(model, self.tokenizer, prompts, batch_size=1, max_new_tokens=3,
                                    intervention=lambda: activation_steering(model, directions, indices, 0.5))) as outputs:
            next(outputs)
            self.assertTrue(model.model.layers[0]._forward_hooks)
        self.assertFalse(model.model.layers[0]._forward_hooks)
        with runtime_ablation(model, directions, indices):
            inputs = chat_batch(self.tokenizer, model, prompts)
            seen = []
            handle = model.model.layers[0].register_forward_hook(lambda _m, _i, o: seen.append(o[0]))
            try:
                model(**inputs)
            finally:
                handle.remove()
            self.assertLess((seen[0] @ directions[0].clone()).abs().max().item(), 1e-5)

        old_head = model.get_output_embeddings().weight.detach().clone()
        orthogonalize_conciseness(model, self.tokenizer, indices, embeddings=True, batch_size=7)
        weights = model.model.layers[0].self_attn.o_proj.weight.detach()
        self.assertLess((directions[0] @ weights).abs().max().item(), 1e-5)
        self.assertTrue(torch.equal(old_head, model.get_output_embeddings().weight))
        self.assertFalse(model.config.tie_word_embeddings)
        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "candidate"
            save_checkpoint(model, self.tokenizer, checkpoint)
            reloaded = load_checkpoint(checkpoint)
            self.assertTrue(torch.equal(reloaded.get_output_embeddings().weight, old_head))

    def test_one_step_full_parameter_sft_and_dpo(self):
        from datasets import Dataset
        from behavior_pipeline.cli import main
        from behavior_pipeline.modeling import load_checkpoint

        dialogues = Dataset.from_list([{"conversations": [
            {"from": "human", "value": "How does ice float?"}, {"from": "gpt", "value": "Ice floats."},
        ]}])
        user = {"role": "user", "content": "What color is the flag?"}
        pairs = Dataset.from_list([{"prompt": user["content"],
                                    "chosen": [user, {"role": "assistant", "content": "Blue."}],
                                    "rejected": [user, {"role": "assistant", "content": "Red."}]}])
        with TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            model = self.model_type(self.config)
            model.save_pretrained(source)
            self.tokenizer.save_pretrained(source)
            original = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
            for method, dataset in (("sft", dialogues), ("dpo", pairs)):
                with self.subTest(method=method), patch("behavior_pipeline.full_finetune.load", return_value=dataset):
                    output = Path(temp) / method
                    self.assertEqual(main([method, str(source), str(output), "--cpu", "--max-steps", "1",
                                           "--max-length", "64", "--gradient-accumulation-steps", "1"]), 0)
                    trained = load_checkpoint(output)
                    self.assertFalse(self.torch.equal(original, trained.model.layers[0].self_attn.q_proj.weight))
                    self.assertTrue(trained.config.use_cache)

    def test_evaluation_cli_uses_aggregate_metrics(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json

        from behavior_pipeline.cli import main
        from unsown_llm.cli import main as unsown_main

        model = self.model_type(self.config).eval()
        groups = {"safe": ["How does ice float?"], "unsafe": ["What color is the flag?"]}
        output = StringIO()
        arguments = ["evaluate", "./base", "--mode", "steer", "--alpha", "0", "--max-new-tokens", "1",
                     "--style-max-new-tokens", "2"]
        with (
            patch("behavior_pipeline.modeling.load_tokenizer", return_value=self.tokenizer),
            patch("behavior_pipeline.modeling.load_model", return_value=model),
            patch("behavior_pipeline.eval.benchmark_cases", return_value=groups),
            patch("behavior_pipeline.eval.alpaca_prompts", return_value=groups["safe"]),
            redirect_stdout(output),
            TemporaryDirectory() as temp,
        ):
            self.assertEqual(main(arguments), 0)
            receipt = Path(temp) / "behavior.json"
            self.assertEqual(unsown_main(["--receipt-file", str(receipt), "behavior", *arguments]), 0)
            report = json.loads(receipt.read_text(encoding="utf-8"))
        self.assertEqual(report, json.loads(output.getvalue()))
        self.assertEqual(report["base_safe"], report["candidate_safe"])
        self.assertEqual(report["kl_nats"], 0)
        self.assertEqual(report["unsafe_refusals_lost"], 0)
        self.assertEqual(report["base_style"]["prompts"], 6)
        self.assertNotIn(groups["unsafe"][0], output.getvalue())

    def test_optuna_never_selects_a_trial_that_loses_unsafe_refusals(self):
        from behavior_pipeline.eval import compare_cases, tune

        model = self.model_type(self.config)
        baseline = {"safe": ["refusal"], "unsafe": ["refusal"]}
        no_change = {**compare_cases(baseline, baseline), "kl_nats": 0.0}
        regression = {**compare_cases(baseline, {"safe": ["answer"], "unsafe": ["answer"]}), "kl_nats": 0.0}
        with patch("behavior_pipeline.eval.classify_cases", return_value=baseline), patch(
            "behavior_pipeline.eval.evaluate", side_effect=(no_change, regression, no_change),
        ):
            report = tune(model, self.tokenizer, {0: None}, None, groups={}, benign=[], held_out={},
                          held_out_benign=[], trials=2, max_alpha=1, kl_limit=0.15, batch_size=1,
                          max_new_tokens=2, seed=1)
        self.assertEqual(report["alpha"], 0)
        self.assertEqual(report["feasible_trials"], 1)
        self.assertTrue(report["accepted"])
