"""Recompute the displayed tables from the per-checkpoint measurements."""
import tempfile
import unittest
from pathlib import Path

from scripts import report_results as report


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = report.read_results()

    def test_tables_match_documentation(self):
        sections = "\n".join(report.tables(self.rows)).split("\n\n")
        self.assertEqual(len(sections), 8)
        for heading, table in zip(sections[::2], sections[1::2]):
            directory = report.ROOT / "results" if heading.startswith("### Llama ") else report.ROOT
            with self.subTest(heading=heading):
                self.assertIn(heading + "\n\n" + table, (directory / "README.md").read_text())

    def test_aggregate_runs_and_keep_outputs_distinct(self):
        scores = report.scores
        self.assertEqual(report.cell(scores(self.rows, report.LEARNER)), "58.33 ± 1.00")
        self.assertEqual(report.cell(scores(self.rows, "INPO", step=report.GRID[0])), "53.69 ± 0.38")
        self.assertEqual(scores(self.rows, report.LEARNER, model=report.QWEN), (78.87, None))
        self.assertEqual(scores(self.rows, report.EXPLORER, model=report.QWEN), (82.90, None))
        with self.assertRaisesRegex(ValueError, "Missing"):
            scores(self.rows, "ONPO", "ae2_turbo_lc")

    def test_every_training_run_has_three_iterations(self):
        iterations = {}
        for row in self.rows:
            if row["method"] == "Base":
                self.assertEqual(row["iteration"], "0")
                continue
            key = (row["model"], row["method"], row["inverse_step"], row["run"])
            iterations.setdefault(key, []).append(int(row["iteration"]))
        for key, values in iterations.items():
            with self.subTest(key=key):
                self.assertEqual(sorted(values), [1, 2, 3])

    def test_reject_duplicate_checkpoints(self):
        header, first, *_ = report.DATA.read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.csv"
            path.write_text("\n".join((header, first, first)))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                report.read_results(path)
