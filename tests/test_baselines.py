"""CPU-only checks for the three baseline losses and the anchors used across rounds."""
from contextlib import redirect_stderr, redirect_stdout
import io
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from runners import baseline
from src.env import REPO_ROOT
from workers.baseline_losses import dpo_logit, onpo_loss, sppo_loss, win_rates_from_scores


def recipe(name, *overrides):
    out = subprocess.check_output(
        ["bash", "scripts/run_baseline.sh", name, *overrides], cwd=REPO_ROOT,
        env={**os.environ, "DRY_RUN": "1"}, text=True,
    )
    cmd = shlex.split(out.splitlines()[-1])
    return baseline.parse_args(cmd[cmd.index("runners.baseline") + 1:])


class BaselineTests(unittest.TestCase):
    def test_pair_objectives(self):
        # Policy gap is 5 and the anchor gap is 3, so ONPO eta=4 fits exactly.
        self.assertAlmostEqual(dpo_logit(-1, -6, -2, -5, 0.05), 0.1)
        self.assertEqual(onpo_loss(-1, -6, -2, -5, 4), 0)
        self.assertEqual(onpo_loss(-1, -6, -2, -5, 6), 1)
        # SPPO targets +1 and -1 separately. A common shift of 1 costs 2.
        self.assertEqual(sppo_loss(-1, -6, -2, -5, 0.75, 0.25, 4), 0)
        self.assertEqual(sppo_loss(0, -5, -2, -5, 0.75, 0.25, 4), 2)

    def test_win_rates_include_self_and_all_other_samples(self):
        rates = win_rates_from_scores([0, math.log(3)])
        self.assertAlmostEqual(rates[0], 0.375)
        self.assertAlmostEqual(rates[1], 0.625)
        self.assertEqual(win_rates_from_scores([1000, -1000]), [0.75, 0.25])
        self.assertAlmostEqual(sum(win_rates_from_scores([1, 1, 2, 4, 8])), 2.5)

    def test_recipe_options_and_overrides(self):
        self.assertEqual(recipe("onpo").eta, 1066.6667)
        self.assertEqual(recipe("onpo", "--eta", "100").eta, 100)
        self.assertEqual(recipe("iterative_dpo").beta, 0.05)
        matched = recipe("sppo")
        self.assertEqual((matched.oracle, matched.n_completions, matched.margin_keep_pct),
                         ("skywork", 8, 0.7))
        pairrm = recipe("sppo_pairrm")
        self.assertEqual((pairrm.oracle, pairrm.n_completions, pairrm.margin_keep_pct),
                         ("pairrm", 5, 1.0))
        self.assertEqual((pairrm.optim, pairrm.learning_rate, pairrm.lr_scheduler_type),
                         ("rmsprop", 5e-7, "linear"))
        self.assertEqual((pairrm.max_new_tokens, pairrm.trl_max_prompt_length), (2048, 512))
        for name, flag, value in (("onpo", "--eta", "-1"), ("sppo", "--n_completions", "1"),
                                  ("iterative_dpo", "--oracle", "pairrm")):
            with self.subTest(name=name), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                recipe(name, flag, value)

    def test_anchor_and_generation_history(self):
        for name in ("onpo", "iterative_dpo", "sppo"):
            prompts = Mock()
            prompts.load_prompts.return_value = (["prompt"], ["instruction"], [[]])
            prompts.truncate_prompts.return_value = (["prompt"], 0)
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(sys.modules, {"src.prompts": prompts}), \
                    patch.object(baseline, "run_vllm_generate") as generate, \
                    patch.object(baseline, "run_score") as score, \
                    patch.object(baseline, "run_precompute_logp") as precompute, \
                    patch.object(baseline, "run_train_baseline") as train, redirect_stdout(io.StringIO()):
                args = recipe(name, "--output_dir", tmp, "--num_iterations", "2",
                              "--prompt_wrap_period", "1")
                final = baseline.run(args, None)
                first, second = (str(Path(tmp) / f"iter{i}") for i in (1, 2))
                self.assertEqual([call.args[-1] for call in prompts.load_prompts.call_args_list], [0, 0])
                self.assertEqual([call.kwargs["seed"] for call in generate.call_args_list], [102, 202])
                self.assertEqual([call.kwargs["save_win_rates"] for call in score.call_args_list],
                                 [name == "sppo"] * 2)
                anchor = [c.kwargs["model_path"] for c in precompute.call_args_list]
                start = [c.kwargs["policy_path"] for c in train.call_args_list]
                policy = [c.kwargs["model"] for c in generate.call_args_list]
                if name == "onpo":
                    self.assertEqual(policy, [args.base_model, first + "/policy"])
                    self.assertEqual(anchor, [args.base_model, first + "/aux", first + "/aux", second + "/aux"])
                    self.assertEqual(start, anchor)
                    self.assertEqual(final, second + "/policy")
                else:
                    self.assertEqual(policy, [args.base_model, first])
                    self.assertEqual(start, policy)
                    self.assertEqual(anchor, policy if name == "sppo" else [args.base_model] * 2)
                    self.assertEqual(final, second)

    def test_training_launch_preserves_allocation(self):
        args = recipe("sppo_pairrm")
        env = {"LLM_NUM_PROCESSES": "2", "CUDA_VISIBLE_DEVICES": "7,3"}
        with patch.dict(os.environ, env), patch("src.train_baseline.subprocess.run") as launch:
            baseline.run_train_baseline(args, policy_path="base", preference_data_dir="pairs",
                                        output_dir="checkpoint", wandb_run_name="test")
        cmd = launch.call_args.args[0]
        self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "7,3")
        self.assertEqual(cmd[cmd.index("--num_processes") + 1], "2")
        self.assertEqual(cmd[cmd.index("--optim") + 1], "rmsprop")
        self.assertEqual(cmd[cmd.index("--method") + 1], "sppo")
        self.assertNotIn("--beta", cmd)

    def test_pairrm_length_limits_preserve_scores(self):
        tok = Mock(side_effect=lambda text, **kw: {"input_ids": list(text)})
        tok.eos_token_id = "<eos>"
        tok.decode.side_effect = lambda ids, **kw: "".join(ids)
        row = {"prompt": "abcde", "chosen": "123456789", "rejected": "xx", "p_hat_chosen": 0.9}
        result = baseline.truncate_pair(row, tok, max_length=8, max_prompt_length=3)
        self.assertEqual(result, {**row, "prompt": "cde", "chosen": "12345"})


if __name__ == "__main__":
    unittest.main()
