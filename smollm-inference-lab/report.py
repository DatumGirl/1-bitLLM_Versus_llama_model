"""Render the measurements and paired model answers as GitHub Markdown."""

import argparse
import json
from pathlib import Path


def cell(value):
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", " ↵ ") or "(empty)"


def markdown(report):
    rows = [
        "# SmolLM2 CPU benchmark", "",
        f"Measured on {report['environment']['cpu']} with {report['settings']['threads']} inference threads. "
        f"Each performance request generated {report['settings']['output_tokens']} tokens.", "",
        "| Weights | Clients | Requests | Aggregate output tok/s | Median server decode tok/s | Median first text (ms) | P95 first text (ms) | P95 completion (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, result in report["summary"].items():
        for clients, m in result["performance"].items():
            rows.append(
                f"| {variant} | {clients} | {m['requests']} | {m['aggregate_tok_s']:.2f} | "
                f"{m['server_decode_tok_s_p50']:.2f} | {m['ttft_ms_p50']:.1f} | "
                f"{m['ttft_ms_p95']:.1f} | {m['end_to_end_ms_p95']:.1f} |"
            )
    rows.extend(["", "| Weights | GGUF size (MiB) | Exact matches |", "|---|---:|---:|"])
    for variant, result in report["summary"].items():
        size = report["models"]["files"][variant]["bytes"] / 2**20
        rows.append(f"| {variant} | {size:.2f} | {result['exact_match']}/{result['cases']} |")

    rows.extend([
        "", "## Throughput in execution order", "",
        "Each row is one measured wall-clock window. Compare the repeats to see run-to-run variation.", "",
        "| Round | Weights | Clients | Elapsed (s) | Output tokens/s |", "|---:|---|---:|---:|---:|",
    ])
    for item in report["passes"]:
        for block in item["blocks"]:
            seconds = block["wall_seconds"]
            tokens = sum(r["output_tokens"] for r in block["requests"])
            rows.append(f"| {item['round']} | {item['variant']} | {block['clients']} | {seconds:.2f} | {tokens / seconds:.2f} |")

    rows.extend([
        "", "## Paired short answers", "",
        "Each row shows one greedy completion for the same question. A check mark indicates an exact match after normalization.", "",
        "| Case | Accepted answer | FP16 output | Q4_0 output |", "|---|---|---|---|",
    ])
    for a, b in zip(report["quality"]["FP16"], report["quality"]["Q4_0"], strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Quality cases are out of order.")
        pair = [f"{'✓' if c['passed'] else '✗'} {cell(c['output'])}" for c in (a, b)]
        rows.append(f"| {cell(a['id'])} | {cell(', '.join(a['answers']))} | {pair[0]} | {pair[1]} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    print(markdown(json.loads(args.benchmark.read_text(encoding="utf-8"))), end="")
