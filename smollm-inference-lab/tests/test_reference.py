import json
from pathlib import Path
import unittest

from loadtest import normalized, summarize
from prepare_models import BASE_SHA256, sha256


ROOT = Path(__file__).resolve().parents[1]


class ReferenceRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / "results/benchmark.json").read_text(encoding="utf-8"))

    def test_reference_uses_published_workload_and_checkpoint(self):
        r = self.report
        self.assertEqual(r["settings"]["workload_sha256"], sha256(ROOT / "workload.json"))
        self.assertEqual(r["models"]["files"]["FP16"]["sha256"], BASE_SHA256)
        self.assertEqual(r["models"]["recipe"], ["--pure", "Q4_0"])

    def test_counts_and_metrics_recompute_from_individual_requests(self):
        r = self.report
        settings = r["settings"]
        for variant, summary in r["summary"].items():
            passes = [p for p in r["passes"] if p["variant"] == variant]
            self.assertEqual(len(passes), settings["rounds"])
            for level in settings["clients"]:
                blocks = [b for p in passes for b in p["blocks"] if b["clients"] == level]
                self.assertEqual(len(blocks), settings["rounds"])
                for block in blocks:
                    self.assertEqual(len(block["requests"]), settings["requests_per_block"])
                    for row in block["requests"]:
                        self.assertEqual(row["output_tokens"], settings["output_tokens"])
                        self.assertGreater(row["ttft_ms"], 0)
                        self.assertLessEqual(row["ttft_ms"], row["end_to_end_ms"])
                self.assertEqual(summarize(blocks), summary["performance"][str(level)])

    def test_each_quality_score_recomputes_from_the_saved_answers(self):
        r = self.report
        expected_cases = json.loads((ROOT / "workload.json").read_text(encoding="utf-8"))["quality"]
        for variant, cases in r["quality"].items():
            self.assertEqual([c["id"] for c in cases], [c["id"] for c in expected_cases])
            for case, expected in zip(cases, expected_cases, strict=True):
                self.assertEqual(case["answers"], expected["answers"])
                self.assertEqual(case["question"], expected["question"])
                accepted = {normalized(a) for a in expected["answers"]}
                self.assertEqual(case["passed"], normalized(case["output"]) in accepted)
            self.assertEqual(r["summary"][variant]["exact_match"], sum(c["passed"] for c in cases))
