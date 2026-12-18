"""Check the Qwen launchers with the real runner parsers, without GPU dependencies."""
import importlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def launch(variant, *args):
    out = subprocess.check_output(
        ["bash", str(ROOT / "scripts/run_qwen3.sh"), variant, *args],
        cwd=ROOT.parent, env={**os.environ, "DRY_RUN": "1"}, text=True)
    cmd = shlex.split(out.splitlines()[-1])
    argv = cmd[cmd.index("-m") + 1:]
    deps = {k: MagicMock() for k in ("torch", "datasets", "numpy", "transformers")}
    with patch.dict(sys.modules, deps), patch.object(sys, "path", sys.path.copy()), \
            patch.object(sys, "argv", argv):
        return importlib.import_module(argv[0]).parse_args()


class QwenTests(unittest.TestCase):
    def test_no_thinking_does_not_modify_judge_messages(self):
        datasets, tokenizer = MagicMock(), Mock()
        user = {"role": "user", "content": "Question"}
        ds = datasets.load_dataset.return_value["train_prefs"]
        ds.__len__.return_value = 1
        ds.select.return_value = [{"chosen": [user, {"role": "assistant", "content": "Answer"}]}]
        tokenizer.apply_chat_template.return_value = "formatted"
        with patch.dict(sys.modules, {"datasets": datasets}):
            prompts = importlib.import_module("src.prompts")
            with patch.object(prompts, "load_dataset", datasets.load_dataset):
                result = prompts.load_prompts("dataset", 1, tokenizer)
        self.assertEqual(result, (["formatted"], ["Question"], [[user]]))
        tokenizer.apply_chat_template.assert_called_once_with(
            [user], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def test_all_qwen_recipes(self):
        for variant in ("enpo", "enpo-no-explorer", "enpo-weak", "inpo", "xpo",
                        "onpo", "sppo", "iterative_dpo", "sppo_pairrm"):
            with self.subTest(variant=variant):
                args = launch(variant)
                self.assertEqual(args.base_model, "Qwen/Qwen3-8B")
                self.assertEqual(args.output_dir, f"./outputs/qwen3/{variant}")
                self.assertEqual((args.max_input_tokens, args.max_new_tokens, args.max_length),
                                 (1024, 1024, 2048))
                self.assertEqual((args.seed, args.num_iterations, args.num_prompts), (2, 3, 20000))
                if variant.startswith("enpo") or variant == "inpo":
                    self.assertEqual((args.eta, args.tau), (9.375e-4, 6.25e-4))
                if variant.startswith("enpo"):
                    self.assertTrue(args.no_buffer)
                    self.assertEqual(args.n_pair, 1)
                    self.assertEqual(args.stepb_init, "policy")
                    self.assertEqual(args.beta, 0.2 if variant == "enpo-weak" else 0.05)
                    self.assertEqual(args.no_explorer, variant == "enpo-no-explorer")
                if variant == "onpo":
                    self.assertEqual(args.eta, 1066.6667)
                if variant == "sppo_pairrm":
                    self.assertEqual((args.oracle, args.n_completions), ("pairrm", 5))

    def test_user_overrides_take_priority(self):
        args = launch("enpo", "--seed", "7", "--output_dir", "runs/two words", "--beta", "0.01")
        self.assertEqual((args.seed, args.output_dir, args.beta), (7, "runs/two words", 0.01))
