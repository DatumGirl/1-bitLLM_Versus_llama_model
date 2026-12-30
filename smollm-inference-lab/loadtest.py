"""Loopback HTTP client and aggregation for the llama.cpp load experiment."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import math
import re
from time import perf_counter
import unicodedata


def request(port, method, path, payload=None, timeout=120):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(payload) if payload is not None else None
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}: {response.read(500)!r}")
        return connection, response
    except BaseException:
        connection.close()
        raise


def request_json(port, method, path, payload=None, timeout=120):
    connection, response = request(port, method, path, payload, timeout=timeout)
    try:
        return json.load(response)
    finally:
        connection.close()


def stream_request(port, prompt, tokens):
    payload = {
        "prompt": prompt, "stream": True, "temperature": 0, "seed": 42,
        "n_predict": tokens, "ignore_eos": True, "cache_prompt": False,
    }
    started = perf_counter()
    connection, response = request(port, "POST", "/completion", payload)
    first_text = None
    try:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            arrival = perf_counter()
            if event.get("error"):
                raise RuntimeError(f"Server stream error: {event['error']}")
            if first_text is None and event.get("content"):
                first_text = arrival
            if event.get("stop"):
                timing = event["timings"]
                if event["tokens_predicted"] != tokens or first_text is None:
                    raise ValueError("Incomplete generation in the fixed-length workload.")
                if timing.get("cache_n", 0) != 0:
                    raise ValueError("A measured request reused cached prompt tokens.")
                return {
                    "output_tokens": event["tokens_predicted"],
                    "prompt_tokens": timing["prompt_n"], "prompt_ms": timing["prompt_ms"],
                    "server_decode_tok_s": timing["predicted_per_second"],
                    "ttft_ms": (first_text - started) * 1000,
                    "end_to_end_ms": (arrival - started) * 1000,
                }
        raise ValueError("Stream ended before the completion event.")
    finally:
        connection.close()


def load_block(port, prompts, clients, requests, tokens):
    # Each client starts a new request as soon as its previous one finishes.
    with ThreadPoolExecutor(max_workers=clients) as pool:
        list(pool.map(lambda _: stream_request(port, prompts[0], 2), range(clients)))
        selected = [prompts[i % len(prompts)] for i in range(requests)]
        start = perf_counter()
        rows = list(pool.map(lambda p: stream_request(port, p, tokens), selected))
        seconds = perf_counter() - start
    for i, row in enumerate(rows):
        row["prompt_index"] = i % len(prompts)
    return {"clients": clients, "wall_seconds": seconds, "requests": rows}


def normalized(answer):
    text = unicodedata.normalize("NFKC", answer).strip().casefold()
    text = re.sub(r"[.!?]+$", "", text).strip().strip("\"'`*").strip()
    return " ".join(text.split())


def check_quality(port, cases):
    results = []
    for case in cases:
        payload = {
            "messages": [
                {"role": "system", "content": "Reply with only the requested answer. Be concise."},
                {"role": "user", "content": case["question"]},
            ],
            "temperature": 0, "seed": 42, "max_tokens": 24, "cache_prompt": False,
        }
        choice = request_json(port, "POST", "/v1/chat/completions", payload)["choices"][0]
        answer = choice["message"]["content"]
        passed = normalized(answer) in {normalized(expected) for expected in case["answers"]}
        results.append({**case, "output": answer, "passed": passed, "finish": choice["finish_reason"]})
    return results


def percentile(values, fraction):
    """Nearest-rank percentile, retaining an observed request latency."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize(blocks):
    rows = [row for block in blocks for row in block["requests"]]
    elapsed = sum(block["wall_seconds"] for block in blocks)
    return {
        "requests": len(rows),
        "aggregate_tok_s": sum(row["output_tokens"] for row in rows) / elapsed,
        "server_decode_tok_s_p50": percentile([r["server_decode_tok_s"] for r in rows], 0.5),
        "ttft_ms_p50": percentile([r["ttft_ms"] for r in rows], 0.5),
        "ttft_ms_p95": percentile([r["ttft_ms"] for r in rows], 0.95),
        "end_to_end_ms_p95": percentile([r["end_to_end_ms"] for r in rows], 0.95),
    }
