"""Benchmark a single CPU model server serving FP16 and Q4_0 in turn."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep

from loadtest import check_quality, load_block, normalized, request_json, summarize
from prepare_models import VARIANTS, executable, sha256, verified_models


HERE = Path(__file__).resolve().parent


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() in {"model name", "Hardware"} and value.strip():
                return value.strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        info = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if info.returncode == 0 and info.stdout.strip():
            return info.stdout.strip()
    return platform.processor() or platform.machine()


@contextmanager
def running_server(binary, model, threads, slots):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [
        binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-t", str(threads), "-tb", str(threads),
        "-np", str(slots), "-c", str(slots * 512), "--cont-batching",
        "--no-cache-prompt", "--cache-ram", "0", "--metrics", "--offline",
    ]
    with tempfile.TemporaryFile(mode="w+b") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 90
            while monotonic() < deadline:
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError("llama-server exited during startup:\n" + log.read().decode(errors="replace")[-3000:])
                try:
                    health = request_json(port, "GET", "/health", timeout=2)
                    if health.get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                sleep(0.1)
            else:
                raise TimeoutError("llama-server readiness timed out.")
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def dump_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    binary = executable("llama-server", args.bin_dir)
    manifest = verified_models(args.models)
    workpath = HERE / "workload.json"
    workload = json.loads(workpath.read_text(encoding="utf-8"))
    version = subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT, text=True)
    version_lines = [line.strip() for line in version.splitlines() if "version:" in line or line.startswith("built with")]
    # Each run owns its output directory, including progress saved after each pass.
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "cpu": cpu_name(), "arch": platform.machine(), "os": platform.system(),
            "kernel": platform.release(), "python": platform.python_version(),
            "visible_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "llama_cpp": version_lines,
        },
        "models": manifest,
        "settings": {
            "threads": args.threads, "threads_batch": args.threads,
            "clients": args.clients, "slots": max(args.clients), "context_per_slot": 512,
            "rounds": args.rounds, "requests_per_block": args.requests, "output_tokens": args.tokens,
            "cache_prompt": False, "cache_ram_mib": 0, "temperature": 0,
            "seed": 42, "gpu_layers": 0, "continuous_batching": True,
            "workload_sha256": sha256(workpath), "quality_max_tokens": 24,
        },
        "passes": [], "quality": {},
    }
    for round_index in range(args.rounds):
        variants = list(VARIANTS)
        levels = args.clients
        if round_index % 2:
            variants.reverse()
            levels = list(reversed(levels))
        for variant in variants:
            print(f"Round {round_index + 1}/{args.rounds}, {variant}", flush=True)
            current = {"round": round_index + 1, "variant": variant, "blocks": []}
            with running_server(binary, args.models / VARIANTS[variant], args.threads, max(args.clients)) as port:
                for clients in levels:
                    print(f"  Measuring {args.requests} requests at concurrency {clients}", flush=True)
                    current["blocks"].append(load_block(port, workload["performance_prompts"], clients, args.requests, args.tokens))
                if variant not in report["quality"]:
                    print(f"  Grading {len(workload['quality'])} short answers", flush=True)
                    report["quality"][variant] = check_quality(port, workload["quality"])
            report["passes"].append(current)
            dump_json(args.out / "progress.json", report)

    report["summary"] = {}
    for variant in VARIANTS:
        blocks = [block for item in report["passes"] if item["variant"] == variant for block in item["blocks"]]
        quality = report["quality"][variant]
        report["summary"][variant] = {
            "performance": {str(c): summarize([b for b in blocks if b["clients"] == c]) for c in args.clients},
            "exact_match": sum(case["passed"] for case in quality), "cases": len(quality),
        }
    pairs = zip(report["quality"]["FP16"], report["quality"]["Q4_0"], strict=True)
    report["changed_answers"] = [a["id"] for a, b in pairs if normalized(a["output"]) != normalized(b["output"])]
    report["completed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    dump_json(args.out / "benchmark.json", report)
    (args.out / "progress.json").unlink()
    print(json.dumps(report["summary"], indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, help="directory containing llama-server")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--requests", type=int, default=32, help="measured requests per variant, load level and round")
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()
    if min(args.threads, args.rounds, args.tokens, *args.clients) < 1:
        parser.error("threads, rounds, tokens and client counts must be positive")
    if args.requests < max(args.clients) or len(args.clients) != len(set(args.clients)):
        parser.error("use distinct client counts and at least as many requests as the largest client count")
    if args.tokens > 400:
        parser.error("--tokens must be at most 400 to fit the prompt in the per-slot context")
    run(args)


if __name__ == "__main__":
    main()
