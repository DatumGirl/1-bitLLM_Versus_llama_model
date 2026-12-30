"""Prepare two GGUFs from one pinned, public SmolLM2 checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "b57b6475ae6f5f2b1b51c43a1190a64cab325ef4"
BASE_URL = (
    "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/"
    f"{REVISION}/SmolLM2-135M-Instruct-f16.gguf"
)
BASE_SHA256 = "f535f83ec568d040f88ddc04a199fa6da90923bbb41d4dcaed02caa924d6ef57"
VARIANTS = {"FP16": "f16.gguf", "Q4_0": "q4_0.gguf"}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def executable(name, directory):
    filename = name + (".exe" if os.name == "nt" else "")
    found = shutil.which(str(directory.resolve() / filename) if directory else filename)
    if not found:
        raise SystemExit(f"Cannot find {filename}. Set --bin-dir to your llama.cpp binaries.")
    return found


def prepare(directory, bin_dir, threads):
    quantizer = executable("llama-quantize", bin_dir)
    server = executable("llama-server", bin_dir)
    version = subprocess.check_output([server, "--version"], stderr=subprocess.STDOUT, text=True)
    version = next((line for line in version.splitlines() if "version:" in line), version.strip())
    directory.mkdir(parents=True, exist_ok=True)
    baseline = directory / VARIANTS["FP16"]
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        stage = Path(staging)
        if not baseline.exists():
            download = stage / "download.gguf"
            with urlopen(BASE_URL, timeout=90) as response, download.open("wb") as destination:
                shutil.copyfileobj(response, destination, length=1024 * 1024)
            if sha256(download) != BASE_SHA256:
                raise ValueError("The downloaded checkpoint failed its SHA-256 check.")
            download.replace(baseline)
        elif sha256(baseline) != BASE_SHA256:
            raise ValueError(f"Unexpected checkpoint in {baseline}. Use a fresh model directory.")

        # --pure keeps every eligible matrix in the requested Q4_0 format.
        quant = stage / VARIANTS["Q4_0"]
        subprocess.run([quantizer, "--pure", baseline, quant, "Q4_0", str(threads)], check=True)
        manifest = {
            "model": MODEL_ID, "baseline_url": BASE_URL, "source_revision": REVISION,
            "quantizer_build": version, "recipe": ["--pure", "Q4_0"],
            "files": {
                "FP16": {"sha256": BASE_SHA256, "bytes": baseline.stat().st_size},
                "Q4_0": {"sha256": sha256(quant), "bytes": quant.stat().st_size},
            },
        }
        info = stage / "models.json"
        info.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        quant.replace(directory / VARIANTS["Q4_0"])
        info.replace(directory / "models.json")
    return manifest


def verified_models(directory):
    manifest = json.loads((directory / "models.json").read_text(encoding="utf-8"))
    if manifest["files"]["FP16"]["sha256"] != BASE_SHA256 or manifest["recipe"] != ["--pure", "Q4_0"]:
        raise ValueError("Unexpected model manifest. Run prepare_models.py first.")
    for variant, filename in VARIANTS.items():
        path = directory / filename
        expected = manifest["files"][variant]
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"The {variant} file differs from the prepared checkpoint.")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    print(json.dumps(prepare(args.models, args.bin_dir, args.threads), indent=2))
