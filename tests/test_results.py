"""Recompute the displayed tables from the per-checkpoint measurements."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts import report_results as report


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = report.read_results()

    def test_measurements_cover_only_comparisons_and_ablations(self):
        expected = {(model, method) for model in (report.LLAMA, report.QWEN)
                    for method in report.comparison_methods(model)}
        expected.update((report.LLAMA, variant) for variant in ("SFT only", "Explorer only", "Neither"))
        self.assertEqual({(row["model"], row["method"]) for row in self.rows}, expected)

    def test_tables_match_documentation(self):
        sections = "\n".join(report.tables(self.rows)).split("\n\n")
        self.assertEqual(len(sections), 8)
        for heading, table in zip(sections[::2], sections[1::2]):
            directory = report.ROOT / "results" if heading.startswith("### Llama ") else report.ROOT
            with self.subTest(heading=heading):
                self.assertIn(heading + "\n\n" + table, (directory / "README.md").read_text())

    def test_overview_matches_measurements(self):
        figure = report.ROOT / "results" / "ae2-comparison.svg"
        self.assertEqual(report.overview(self.rows), figure.read_text(encoding="utf-8"))

    def test_interactive_report(self):
        html = report.html_report(self.rows)
        self.assertIn("data:image/svg+xml;base64,", html)
        self.assertNotIn("{{", html)
        self.assertIn(report.overview(self.rows), html)
        data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
        for model in (report.LLAMA, report.QWEN):
            for metric in report.METRICS:
                view = data["comparisons"][model][metric]
                self.assertEqual(tuple(view), report.comparison_methods(model))
                for method, stats in view.items():
                    self.assertEqual(tuple(stats), report.scores(self.rows, method, metric, model=model))
        self.assertEqual(tuple(data["sweep"]), report.GRID)
        for step, point in data["sweep"].items():
            for method in report.METHODS:
                self.assertEqual(tuple(point[method]), report.scores(self.rows, method, step=step))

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
