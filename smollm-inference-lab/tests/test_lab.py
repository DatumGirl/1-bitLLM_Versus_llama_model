import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from loadtest import check_quality, normalized, percentile, stream_request, summarize
from report import cell


def frame(event):
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def finish(count=4, cached=0):
    return {"stop": True, "tokens_predicted": count, "timings": {
        "cache_n": cached, "prompt_n": 5, "prompt_ms": 2, "predicted_per_second": 20,
    }}


class LoadTests(unittest.TestCase):
    def stream(self, events):
        wire = b": keepalive\n\n" + b"".join(frame(e) for e in events)
        connection = Mock()
        with patch("loadtest.request", return_value=(connection, io.BytesIO(wire))):
            try:
                return stream_request(12345, "a prompt", 4)
            finally:
                connection.close.assert_called_once()

    def test_first_visible_text_and_end_to_end_use_client_clock(self):
        events = [{"content": "", "stop": False}, {"content": "ok", "stop": False}, finish()]
        with patch("loadtest.perf_counter", side_effect=[1.0, 1.01, 1.05, 1.12]):
            row = self.stream(events)
        self.assertAlmostEqual(row["ttft_ms"], 50)
        self.assertAlmostEqual(row["end_to_end_ms"], 120)
        self.assertEqual(row["server_decode_tok_s"], 20)

    def test_rejects_early_eof_short_generation_cache_reuse_and_error(self):
        for terminal in ([], [finish(count=2)], [finish(cached=2)], [{"error": "bad stream"}]):
            with self.subTest(terminal=terminal), self.assertRaises((ValueError, RuntimeError)):
                self.stream([{"content": "ok"}, *terminal])

    def test_throughput_uses_combined_wall_time_for_concurrent_requests(self):
        row = {"output_tokens": 10, "server_decode_tok_s": 12, "ttft_ms": 3, "end_to_end_ms": 6}
        blocks = [{"wall_seconds": 1, "requests": [row, row]}, {"wall_seconds": 3, "requests": [row, row]}]
        self.assertEqual(summarize(blocks)["aggregate_tok_s"], 10)
        self.assertEqual(summarize(blocks)["requests"], 4)
        self.assertEqual(percentile(range(1, 21), 0.95), 19)


class QualityTests(unittest.TestCase):
    def test_normalization_preserves_digits_signs_and_explanations(self):
        self.assertEqual(normalized(' "Paris". '), "paris")
        self.assertEqual(normalized("NEW   York"), "new york")
        for answer in ("120", "12 because 7 + 5 = 12", "-12", "12.5"):
            self.assertNotEqual(normalized(answer), "12")

    def test_scoring_preserves_raw_output_and_finish_reason(self):
        sample = {"id": "one", "question": "Say west", "answers": ["west"]}
        with patch("loadtest.request_json", return_value={"choices": [
            {"message": {"content": "West.\n"}, "finish_reason": "stop"}]}) as call:
            result, = check_quality(12345, [sample])
        self.assertTrue(result["passed"])
        self.assertEqual(result["output"], "West.\n")
        self.assertEqual(call.call_args.args[3]["temperature"], 0)

    def test_workload_has_independent_cases_and_expected_outputs(self):
        workload = json.loads((Path(__file__).resolve().parents[1] / "workload.json").read_text())
        cases = workload["quality"]
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertTrue(all(c["question"] and all(c["answers"]) and c["answers"] for c in cases))
        self.assertEqual(len(set(workload["performance_prompts"])), 4)

    def test_raw_output_cannot_break_markdown_table_structure(self):
        self.assertEqual(cell("X|Y\nZ"), "X\\|Y ↵ Z")
