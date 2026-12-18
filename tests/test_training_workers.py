"""Exercise worker setup without downloading models or importing the GPU stack."""
import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch


class WorkerSetupTests(unittest.TestCase):
    def setUp(self):
        self.hf = MagicMock()
        self.hf.Trainer = object
        self.torch = MagicMock()
        self.torch.Tensor = Mock
        self.datasets = MagicMock()
        self.datasets.load_from_disk.return_value.__len__.return_value = 1
        self.datasets.load_from_disk.return_value.column_names = [
            "prompt", "chosen", "rejected", "logp_anchor_chosen", "logp_anchor_rejected",
        ]
        with patch.dict(sys.modules, {
            "torch": self.torch, "datasets": self.datasets, "transformers": self.hf,
            "workers.precompute_logp": MagicMock(),
        }):
            sys.modules.pop("workers.train_common", None)
            self.common = importlib.import_module("workers.train_common")
        output = self.enterContext(tempfile.TemporaryDirectory())
        self.args = SimpleNamespace(
            policy_path="policy", preference_data_dir="pairs", output_dir=output,
            num_train_epochs=1, per_device_train_batch_size=2, gradient_accumulation_steps=8,
            max_length=1024, learning_rate=1e-6, lr_scheduler_type="linear", warmup_ratio=0.1,
            logging_steps=10, wandb_run_name=None, seed=2, optim="rmsprop",
        )
        self.trainer = Mock()

    def run_update(self):
        self.common.train_pairs(
            self.args, self.trainer, self.common.PairCollator,
            collator_kwargs={"float_columns": ("logp_anchor_chosen", "logp_anchor_rejected")},
            method="onpo", eta=1000,
        )

    def test_single_device_and_distributed_training(self):
        for world, cuda in [(1, False), (1, True), (8, True)]:
            with self.subTest(world=world, cuda=cuda), patch.dict(os.environ, {"WORLD_SIZE": str(world)}):
                self.torch.cuda.is_available.return_value = cuda
                checkpoint = "model.safetensors.index.json" if world > 1 else "model.safetensors"
                self.hf.reset_mock()
                self.trainer.reset_mock()
                self.trainer.return_value.save_model.side_effect = lambda path: Path(path, checkpoint).touch()
                self.run_update()
                calls = [call[0] for call in self.hf.mock_calls]
                self.assertLess(calls.index("TrainingArguments"), calls.index("AutoModelForCausalLM.from_pretrained"))
                training = self.hf.TrainingArguments.call_args.kwargs
                model = self.hf.AutoModelForCausalLM.from_pretrained.call_args.kwargs
                self.assertEqual(training["deepspeed"], self.common.DEEPSPEED_Z3_CONFIG if world > 1 else None)
                self.assertEqual(model["dtype"], self.torch.bfloat16 if world > 1 else self.torch.float32)
                self.assertEqual(training["optim"], "rmsprop")
                self.assertEqual(training["bf16"], cuda)
                self.assertEqual(training["use_cpu"], not cuda)
                self.assertIs(self.trainer.call_args.kwargs["processing_class"],
                              self.hf.AutoTokenizer.from_pretrained.return_value)
                self.trainer.return_value.train.assert_called_once()
                self.trainer.return_value.save_model.assert_called_once_with(self.args.output_dir)
                Path(self.args.output_dir, checkpoint).unlink()

    def test_cached_targets_move_to_device_without_reduced_precision_cast(self):
        trainer = self.common.PairTrainer()
        trainer.args = SimpleNamespace(device="cuda:1")
        targets = self.torch.Tensor(dtype=self.torch.float32)
        trainer._prepare_input(targets)
        targets.to.assert_called_once_with(device="cuda:1")

    def test_missing_anchor_checked_before_loading_policy(self):
        self.datasets.load_from_disk.return_value.column_names.remove("logp_anchor_rejected")
        with self.assertRaisesRegex(ValueError, "logp_anchor_rejected"):
            self.run_update()
        self.hf.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_empty_dataset_rejected_before_loading_policy(self):
        self.datasets.load_from_disk.return_value.__len__.return_value = 0
        with self.assertRaisesRegex(ValueError, "No usable preference pairs"):
            self.run_update()
        self.hf.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_incomplete_checkpoint_cannot_start_next_round(self):
        with self.assertRaisesRegex(RuntimeError, "No consolidated policy"):
            self.run_update()


if __name__ == "__main__":
    unittest.main()
