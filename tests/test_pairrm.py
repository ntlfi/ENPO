"""Exercise PairRM launch, shard ordering and data handoff without models or CUDA."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.score_pairrm import run_score_pairrm


class PairRMTests(unittest.TestCase):
    def test_allocated_devices_and_win_rates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts = ["one", "two", "three"]
            completions = [["a", "b"], ["c", "d"], ["e", "f"]]
            source = root / "completions.json"
            source.write_text(json.dumps(completions))
            # Run the actual worker subprocesses with lightweight test doubles.
            (root / "llm_blender.py").write_text("""
import os
class Blender:
    def loadranker(self, name, device):
        assert name == 'llm-blender/PairRM' and device == 'cuda:0'

    def rank(self, prompts, candidates, return_scores, batch_size):
        assert return_scores and batch_size == 4
        if os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-first':
            assert prompts == ['one', 'two'] and candidates == [['a', 'b'], ['c', 'd']]
            return [[1, 2], [3, 4]]
        assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-second'
        assert prompts == ['three'] and candidates == [['e', 'f']]
        return [[5, 6]]
""")
            (root / "numpy.py").write_text("""
float64 = float
class asarray:
    def __init__(self, rows, dtype): self.rows = rows
    def tolist(self): return self.rows
""")
            env = {"PYTHONPATH": tmp, "LLM_PAIRRM_PYTHON": sys.executable,
                   "LLM_NUM_PROCESSES": "2", "CUDA_VISIBLE_DEVICES": "GPU-first,GPU-second"}
            worker = Mock()
            dataset = Mock()
            worker.build_dataset_from_scores.return_value = (dataset, {})
            with patch.dict(os.environ, env), patch.dict(sys.modules, {"workers.score": worker}):
                path = run_score_pairrm(prompts, [], [], source, tmp, batch_size=4)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], env["CUDA_VISIBLE_DEVICES"])
            scores = [[1, 2], [3, 4], [5, 6]]
            worker.build_dataset_from_scores.assert_called_once_with(
                prompts, completions, scores, 1.0, save_win_rates=True)
            self.assertEqual(path, str(root / "preference_data"))
            dataset.save_to_disk.assert_called_once_with(path)
            self.assertEqual(json.loads((root / "scores.json").read_text()), scores)
            stats = json.loads((root / "judge_stats.json").read_text())
            self.assertEqual(stats["oracle"], "llm-blender/PairRM")

    def test_reject_short_mask_before_loading_data(self):
        with patch.dict(os.environ, {"LLM_NUM_PROCESSES": "2", "CUDA_VISIBLE_DEVICES": "7"}):
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                run_score_pairrm([], [], [], "missing", ".")
