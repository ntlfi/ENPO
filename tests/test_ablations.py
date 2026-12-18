"""Exercise the Llama 2×2 experiment without GPU packages or network access."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def launch_args(*args):
    out = subprocess.check_output(
        ["bash", str(ROOT / "scripts/run_ablation.sh"), *args],
        env={**os.environ, "DRY_RUN": "1"}, text=True,
    )
    command = shlex.split(out.splitlines()[-1])
    return command[command.index("runners.enpo"):]


def fake_generate(*, iter_dir, output_filename, n, **kwargs):
    # The runner reads these files even when the training workers are stubbed.
    Path(iter_dir, output_filename).write_text(json.dumps([[f"answer{i}" for i in range(n)]]))


def mock_runner():
    spec = importlib.util.spec_from_file_location("enpo", ROOT / "runners/enpo.py")
    runner = importlib.util.module_from_spec(spec)
    packages = {name: MagicMock() for name in ("torch", "transformers", "numpy", "datasets")}
    with patch.dict(sys.modules, packages), patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(runner)
    runner.load_prompts = Mock(return_value=(["prompt"], ["prompt"], [[]]))
    runner.truncate_prompts = lambda prompts, *_: (prompts, 0)
    runner.run_vllm_generate = Mock(side_effect=fake_generate)
    runner.run_score_enpo = Mock()
    runner.run_precompute_logp = Mock()
    runner.run_train_enpo_step_a = Mock()
    runner.run_train_enpo_step_b = Mock()
    runner.build_step_b_synth_pref = Mock()
    runner.attach_prox_singletons = Mock()
    data = runner.load_from_disk.return_value
    data.__len__.return_value = 1
    data.__getitem__.return_value = ["prompt"]
    data.shuffle.return_value = data
    data.select.return_value = data
    return runner


class AblationTests(unittest.TestCase):
    def test_seed_and_output_directory(self):
        runner = mock_runner()
        with patch.object(sys, "argv", ["enpo", "--output_dir", "test"]):
            defaults = runner.parse_args()
            self.assertEqual(defaults.stepb_init, "adversary")
            self.assertFalse(defaults.no_explorer)
            self.assertIsNone(defaults.prompt_wrap_period)
        for flags, seed in (([], 2), (["--seed", "3"], 3), (["--seed=1"], 1)):
            with patch.object(sys, "argv", launch_args("full", *flags)):
                args = runner.parse_args()
                self.assertEqual(args.seed, seed)
                self.assertEqual(args.output_dir, f"./outputs/ablation/full/seed{seed}")
                self.assertEqual((args.n_pair, args.n_z, args.n_completions), (2, 4, 2))
                self.assertEqual((args.eta, args.tau), (9.375e-4, 6.25e-4))
                self.assertTrue(args.no_buffer)

    def test_four_recipes(self):
        for variant, alpha, init in (
            ("full", 0.001, "adversary"),
            ("sft-only", 0.001, None),
            ("explorer-only", 0, "policy"),
            ("neither", 0, None),
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                runner = mock_runner()
                argv = launch_args(variant, "--num_prompts", "1", "--m_train_per_iter", "1",
                                   "--num_iterations", "2", "--output_dir", tmp)
                with patch.object(sys, "argv", argv), patch("random.seed"), \
                        contextlib.redirect_stdout(io.StringIO()):
                    runner.main()

                self.assertEqual(runner.run_score_enpo.call_count, 2)
                self.assertEqual([c.args[3] for c in runner.load_prompts.call_args_list], [0, 1])
                self.assertEqual(runner.run_train_enpo_step_a.call_count, 2)
                self.assertEqual(runner.attach_prox_singletons.call_count, 2 if alpha else 0)
                for call in runner.run_train_enpo_step_a.call_args_list:
                    self.assertEqual(call.kwargs["alpha"], alpha)
                    self.assertEqual(Path(call.kwargs["preference_data_dir"]).name,
                                     "d_t_full_prox" if alpha else "d_t_full")

                # The second iteration exposes the difference between both initializations.
                samples = {c.kwargs["output_filename"]: c.kwargs
                           for c in runner.run_vllm_generate.call_args_list
                           if Path(c.kwargs["iter_dir"]).name == "iter2"}
                learner, other = samples["completions_pi.json"], samples["completions_advs.json"]
                self.assertNotEqual(learner["seed"], other["seed"])
                self.assertEqual(learner["model"], f"{tmp}/iter1/policy")
                self.assertEqual(samples["completions_z.json"]["n"], 4)
                self.assertEqual(learner["n"], 2 if variant == "full" else 1)
                self.assertEqual(other["n"], learner["n"])
                if init is None:
                    self.assertEqual(other["model"], learner["model"])
                    self.assertNotIn("completions_pi_fresh.json", samples)
                    runner.run_train_enpo_step_b.assert_not_called()
                else:
                    self.assertEqual(other["model"], f"{tmp}/iter1/adversary")
                    self.assertEqual(samples["completions_pi_fresh.json"]["n"], 2)
                    self.assertEqual(runner.run_train_enpo_step_b.call_count, 2)
                    self.assertEqual(runner.run_train_enpo_step_b.call_args.kwargs["policy_path"],
                                     f"{tmp}/iter1/{init}")
                    references = [c.kwargs["model_path"] for c in runner.run_precompute_logp.call_args_list
                                  if c.kwargs["logp_chosen_field"] == "logp_pi_t_chosen"]
                    self.assertEqual(references[-1], learner["model"])

    def test_extended_sft_run_reuses_prompts_with_fresh_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = mock_runner()
            argv = launch_args("sft-only", "--num_prompts", "1", "--m_train_per_iter", "1",
                               "--num_iterations", "4", "--prompt_wrap_period", "3", "--output_dir", tmp)
            with patch.object(sys, "argv", argv), patch("random.seed"), \
                    contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            self.assertEqual([c.args[3] for c in runner.load_prompts.call_args_list], [0, 1, 2, 0])
            seeds = [c.kwargs["seed"] for c in runner.run_vllm_generate.call_args_list]
            self.assertEqual(len(set(seeds)), 12)
