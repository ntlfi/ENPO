"""Public CLI contracts. No training packages or GPU access required."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import train
from src.env import REPO_ROOT
from src.options import parse_runner


def recipe(script, *options):
    result = subprocess.check_output(
        ["bash", f"scripts/{script}.sh", *options], cwd=REPO_ROOT,
        env={**os.environ, "DRY_RUN": "1"}, text=True)
    cmd = shlex.split(result.splitlines()[-1])
    name, *argv = cmd[cmd.index("-m") + 1:]
    return parse_runner(name.split(".")[-1], argv)


class TrainTests(unittest.TestCase):
    def test_each_released_method_has_one_specification(self):
        self.assertEqual(set(train.METHODS), {"denpo", "inpo", "iterative_dpo", "onpo", "sppo"})
        specs = Path(REPO_ROOT) / "algos" / "specs"
        expected = {"enpo" if name == "denpo" else name for name in train.METHODS}
        self.assertEqual({path.stem for path in specs.glob("*.md")}, expected)

    def test_paper_settings_match_existing_recipes(self):
        for method in train.METHODS:
            name = "enpo" if method == "denpo" else method
            for model in ("llama", "qwen3"):
                with self.subTest(model=model, method=method):
                    if model == "qwen3":
                        legacy = recipe("run_qwen3", name)
                    elif name == "enpo":
                        legacy = recipe("run_ablation", "full")
                    elif name == "inpo":
                        legacy = recipe("run_inpo", "--eta", "9.375e-4", "--tau", "6.25e-4", "--seed", "2")
                    else:
                        legacy = recipe("run_baseline", method)
                    _, args = train.parse([method, "--model", model, "--gpus", "8"])
                    for key, value in vars(legacy).items():
                        if key != "output_dir":
                            self.assertEqual(getattr(args, key), value, key)

    def test_demo_and_preview_for_every_method(self):
        with tempfile.TemporaryDirectory() as folder:
            for method in train.METHODS:
                with self.subTest(method=method):
                    result = subprocess.check_output([
                        sys.executable, "-S", str(Path(REPO_ROOT) / "train.py"),
                        method, "--demo", "--dry-run",
                    ], cwd=folder, text=True)
                    cfg = json.loads(result)
                    self.assertEqual((cfg["num_iterations"], cfg["num_prompts"]), (1, 8))
                    self.assertEqual((cfg["gpus"], cfg["backend"]), (0, "transformers"))
                    self.assertEqual(cfg["output_dir"], f"outputs/demo/{method}/seed2")
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_custom_model_and_overrides(self):
        _, args = train.parse(["enpo", "--model", "/a local model", "--prompts", "32",
                               "--learning-rate=0.0001", "--gpus", "2", "--seed", "5",
                               "--output", "run one", "--buffer"])
        self.assertEqual((args.base_model, args.output_dir), ("/a local model", "run one"))
        self.assertEqual((args.num_prompts, args.m_train_per_iter), (32, 32))
        self.assertEqual((args.gpus, args.vllm_tp_size), (2, 2))
        self.assertFalse(args.no_buffer)
        self.assertEqual(args.learning_rate, 1e-4)
        _, args = train.parse(["sppo", "--oracle", "pairrm", "--model", "qwen3", "--gpus", "2"])
        self.assertEqual((args.optim, args.n_completions, args.max_new_tokens), ("rmsprop", 5, 1024))

    def test_small_runs_and_explicit_overrides(self):
        self.assertEqual(recipe("run_enpo", "--num_prompts", "10").m_train_per_iter, 10)
        _, args = train.parse(["denpo", "--prompts", "10", "--iterations=2", "--m-train-per-iter=5"])
        self.assertEqual((args.num_prompts, args.num_iterations, args.m_train_per_iter), (10, 2, 5))

    def test_invalid_plans_are_rejected_before_downloads(self):
        for argv in ("denpo --tau 1", "denpo --n-pair 0", "denpo --alpha -1",
                     "denpo --n-completions 3", "onpo --eta nan", "inpo --n-completions 1",
                     "inpo --margin-keep-pct 0", "sppo --oracle pairrm --gpus 0",
                     "denpo --demo --model llama", "dpo --iterations 0", "sppo --method onpo",
                     "inpo --backend vllm --gpus 0", "denpo --gpus 2 --vllm-tp-size 4"):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train.main([*argv.split(), "--dry-run"])

    def test_resume_requires_the_same_config(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = dict(output_dir=folder, runner="inpo", seed=2)
            with self.assertRaisesRegex(ValueError, "matching"):
                train.prepare_output(cfg, True)
            train.prepare_output(cfg, False)
            train.prepare_output(cfg, True)
            with self.assertRaisesRegex(ValueError, "not empty"):
                train.prepare_output(cfg, False)
            with self.assertRaisesRegex(ValueError, "matching"):
                train.prepare_output(dict(cfg, seed=1), True)
            self.assertEqual(json.loads(Path(folder, "run.json").read_text()), cfg)

    def test_dispatch_preserves_gpu_ids_and_separates_outputs(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5,2,1"}), \
                patch("train.importlib.util.find_spec", return_value=True), patch("train.shutil.which", return_value=True), \
                patch.dict(sys.modules, {"torch": unittest.mock.Mock()}), patch("train.subprocess.run"), \
                patch("train.importlib.import_module") as load, redirect_stdout(io.StringIO()):
            sys.modules["torch"].cuda.device_count.return_value = 2
            train.main(["onpo", "--gpus", "2", "--output", folder])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "5,2")
            self.assertEqual(os.environ["LLM_NUM_PROCESSES"], "2")
            load.assert_called_once_with("runners.baseline")
            self.assertEqual(load.return_value.main.call_args.args[0].method, "onpo")
