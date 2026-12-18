"""Run INPO and XPO through their subprocess wrappers without downloading models."""
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.env import accelerate_prefix


class LaunchTests(unittest.TestCase):
    def test_distributed_launch_ignores_user_configuration(self):
        env = {"CUDA_VISIBLE_DEVICES": "GPU-left,GPU-right", "LLM_NUM_PROCESSES": "2"}
        cmd = accelerate_prefix(env=env)
        self.assertIn("--multi_gpu", cmd)
        self.assertEqual(cmd[cmd.index("--num_processes") + 1], "2")
        self.assertEqual(cmd[cmd.index("--mixed_precision") + 1], "bf16")
        config = Path(cmd[cmd.index("--config_file") + 1])
        self.assertTrue(config.is_absolute())
        settings = json.loads(config.read_text())
        self.assertEqual(settings["gpu_ids"], "all")
        self.assertEqual(settings["distributed_type"], "NO")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-left,GPU-right")

    def test_single_process_and_insufficient_allocation(self):
        env = {"CUDA_VISIBLE_DEVICES": "4", "LLM_NUM_PROCESSES": "2"}
        with self.assertRaisesRegex(ValueError, "num_processes=2.*CUDA_VISIBLE_DEVICES"):
            accelerate_prefix(env=env)
        cmd = accelerate_prefix(1, env)
        self.assertNotIn("--multi_gpu", cmd)
        self.assertEqual(cmd[cmd.index("--num_processes") + 1], "1")


class Columns(dict):
    """Minimal stand-in for the dataset read and extended by INPO at iteration one."""

    def add_column(self, name, values):
        return Columns(self, **{name: values})

    def save_to_disk(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        Path(directory, "state.json").write_text(json.dumps(self))

    @classmethod
    def load(cls, directory):
        return cls(json.loads(Path(directory, "state.json").read_text()))


class RunnerPathsTests(unittest.TestCase):
    def run_two_rounds(self, method, directory):
        # Intercept workers only after the runner has serialized inputs and
        # assembled its actual launch command. Keep real inter-round paths.
        generations, anchors, updates = [], [], []

        def worker(cmd, *, env, check):
            def value(name):
                return cmd[cmd.index("--" + name) + 1]

            self.assertTrue(check)
            script = next(Path(x).stem for x in cmd if str(x).endswith(".py"))
            if script == "vllm_generate":
                cfg = json.loads(Path(value("input")).read_text())
                generations.append(cfg)
                Path(value("output")).write_text(json.dumps([["a", "b"]]))
            elif script in ("score", "score_xpo"):
                self.assertTrue(Path(value("prompts_file")).is_file())
                pools = ("completions_file",) if script == "score" else (
                    "completions_pi_file", "completions_ref_file")
                for pool in pools:
                    self.assertTrue(Path(value(pool)).is_file())
                rows = Columns(prompt=["question"], chosen=["a"], rejected=["b"])
                if script == "score_xpo":
                    rows["ref_is_chosen"] = [False]
                rows.save_to_disk(Path(value("output_dir"), "preference_data"))
            elif script == "precompute_logp":
                rows = Columns.load(value("dataset_dir"))
                anchors.append(value("model_path"))
                offset = 0.0 if value("model_path") == "my-model" else 3.0
                rows[value("logp_chosen_field")] = [-1.0 - offset]
                rows[value("logp_rejected_field")] = [-2.0 - offset]
                rows.save_to_disk(value("output_dataset_dir"))
            elif script == "train_" + method:
                updates.append(cmd)
                Path(value("output_dir"), "model.safetensors").touch()
            else:
                self.fail(f"Unexpected worker {script}")

        packages = {name: MagicMock() for name in ("datasets", "torch", "transformers", "numpy", "src.prompts")}
        packages["datasets"].load_from_disk.side_effect = Columns.load
        prompts = packages["src.prompts"]
        prompts.load_prompts.return_value = (["question"], ["question"], [[]])
        prompts.truncate_prompts.return_value = (["question"], 0)
        argv = [method, "--base_model", "my-model", "--num_prompts", "1",
                "--num_iterations", "2", "--n_completions", "2",
                "--output_dir", str(directory), "--vllm_tp_size", "1"]
        if method == "xpo":
            argv.extend(["--alpha_schedule", "0.05,0"])
        with patch.dict(sys.modules, packages), patch.object(sys, "path", sys.path.copy()), \
                patch.object(sys, "argv", argv), patch("random.seed"), \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "LLM_NUM_PROCESSES": "1"}), \
                patch("subprocess.run", side_effect=worker), redirect_stdout(io.StringIO()):
            sys.modules.pop("runners." + method, None)
            importlib.import_module("runners." + method).main()
        self.assertEqual([c.args[3] for c in prompts.load_prompts.call_args_list], [0, 1])
        self.assertEqual([u[u.index("--policy_path") + 1] for u in updates],
                         ["my-model", str(directory / "iter1")])
        self.assertTrue((directory / "iter2/model.safetensors").is_file())
        self.assertEqual(len({g["seed"] for g in generations}), len(generations))
        self.assertTrue(all(g["tokenizer"] == "my-model" for g in generations))
        return [g["model"] for g in generations], anchors, updates

    def test_inpo_copies_first_anchor_and_refreshes_the_current_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom output"
            models, anchors, updates = self.run_two_rounds("inpo", root)
            self.assertEqual(models, ["my-model", str(root / "iter1")])
            self.assertEqual(anchors, ["my-model", "my-model", str(root / "iter1")])
            for i, cmd in enumerate(updates):
                rows = Columns.load(cmd[cmd.index("--preference_data_dir") + 1])
                for side, expected in (("chosen", -1.0), ("rejected", -2.0)):
                    self.assertEqual(rows["logp_ref_" + side], [expected])
                    self.assertEqual(rows["logp_t_" + side], [expected - 3.0 * i])

    def test_xpo_keeps_frozen_reference_and_accumulates_each_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "custom output"
            models, anchors, updates = self.run_two_rounds("xpo", root)
            self.assertEqual(models, ["my-model", "my-model", str(root / "iter1"), "my-model"])
            self.assertEqual(anchors, ["my-model", "my-model"])
            self.assertEqual([float(u[u.index("--alpha") + 1]) for u in updates], [0.05, 0])
            for i, cmd in enumerate(updates, 1):
                expected = [str(root / f"iter{t}/preference_data_with_ref") for t in range(1, i + 1)]
                start = cmd.index("--preference_data_dirs") + 1
                self.assertEqual(cmd[start:start+i], expected)
