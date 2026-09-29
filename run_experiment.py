"""Run the BitNet b1.58 vs Llama comparison and write every metric to JSON.

Usage:
    python run_experiment.py --config config/experiment.toml
    python run_experiment.py --config config/smoke.toml   # minutes, not an hour
"""

import argparse
import gc
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from llm_compare import measurement, metrics
from llm_compare.config import ExperimentConfig, ModelFamily, ModelSpec, PerplexityConfig, SpeedConfig, StorageConfig, load_config
from llm_compare.eval_data import ChoiceItem, fetch_parquet, load_choice_items, load_corpus_text


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="experiment TOML file")
    return parser.parse_args(argv)


def measure_footprint(
    model: PreTrainedModel, spec: ModelSpec, storage: StorageConfig, device: torch.device
) -> dict:
    """Parameter counts and every notion of 'how big is this model', in bytes.

    Ternary bit widths only apply to BitNet; for Llama every weight is counted
    at full precision.
    """
    counts = measurement.count_parameters(model)
    is_bitnet = spec.family is ModelFamily.BITNET
    full_bits = storage.full_precision_bits
    return {
        "params_total": counts.total,
        "params_ternary": counts.ternary,
        "params_other": counts.other,
        "theoretical_bytes": metrics.weight_storage_bytes(
            counts.ternary, counts.other,
            storage.ternary_bits_per_weight if is_bitnet else full_bits, full_bits,
        ),
        "packed_bytes": metrics.weight_storage_bytes(
            counts.ternary, counts.other,
            storage.packed_bits_per_weight if is_bitnet else full_bits, full_bits,
        ),
        "bf16_equivalent_bytes": metrics.weight_storage_bytes(counts.ternary, counts.other, full_bits, full_bits),
        "checkpoint_bytes": measurement.checkpoint_bytes(spec.hf_id),
        "resident_bytes": measurement.resident_weight_bytes(model),
        "device_memory_bytes": measurement.device_memory_bytes(device),
    }


def describe_weights(model: PreTrainedModel, storage: StorageConfig) -> dict:
    """Value distribution of one representative linear layer."""
    weights = measurement.sample_layer_weights(model, storage.weight_sample_layer)
    return {
        "layer": storage.weight_sample_layer,
        "ternary_fractions": metrics.ternary_fractions(weights),
        "histogram": metrics.normalized_histogram(
            weights, storage.weight_histogram_bins, storage.weight_histogram_range
        ),
    }


def evaluate_perplexity(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, corpus: str,
    config: PerplexityConfig, device: torch.device,
) -> dict:
    """Perplexity and bits-per-byte on the held-out corpus."""
    start = time.perf_counter()
    result = measurement.measure_nll(model, tokenizer, corpus, config, device)
    return {
        "dataset": config.name,
        "perplexity": metrics.perplexity(result.nll_sum, result.token_count),
        "bits_per_byte": metrics.bits_per_byte(result.nll_sum, result.byte_count),
        "tokens_scored": result.token_count,
        "bytes_scored": result.byte_count,
        "context_length": config.context_length,
        "stride": config.stride,
        "eval_seconds": time.perf_counter() - start,
    }


def evaluate_choice_task(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, name: str,
    items: list[ChoiceItem], device: torch.device,
) -> dict:
    """Zero-shot accuracy, raw and length-normalised, on one multiple-choice task."""
    raw_predictions, norm_predictions = [], []
    for item in items:
        logprobs = measurement.score_choices(model, tokenizer, item, device)
        byte_lengths = [len(c.encode("utf-8")) for c in item.continuations]
        raw_predictions.append(metrics.choose_answer(logprobs))
        norm_predictions.append(metrics.choose_answer(metrics.length_normalized(logprobs, byte_lengths)))
    labels = [item.label for item in items]
    accuracy = metrics.accuracy(raw_predictions, labels)
    accuracy_norm = metrics.accuracy(norm_predictions, labels)
    return {
        "task": name,
        "num_examples": len(items),
        "accuracy": accuracy,
        "accuracy_stderr": metrics.binomial_standard_error(accuracy, len(items)),
        "accuracy_norm": accuracy_norm,
        "accuracy_norm_stderr": metrics.binomial_standard_error(accuracy_norm, len(items)),
    }


def evaluate_speed(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, config: SpeedConfig, device: torch.device
) -> dict:
    """Time-to-first-token, decode throughput and end-to-end throughput."""
    runs = measurement.time_generation(model, tokenizer, config, device)
    prefill = metrics.summarize_timings(runs.prefill_s)
    total = metrics.summarize_timings(runs.total_s)
    # The first new token comes out of prefill; the remaining ones are decode steps.
    decode_seconds = total.median_s - prefill.median_s
    return {
        "prompt_tokens": runs.prompt_tokens,
        "new_tokens": runs.new_tokens,
        "time_to_first_token_s": asdict(prefill),
        "generation_s": asdict(total),
        "end_to_end_tokens_per_s": metrics.tokens_per_second(runs.new_tokens, total.median_s),
        "decode_tokens_per_s": metrics.tokens_per_second(runs.new_tokens - 1, decode_seconds),
    }


def write_results(records: list[dict], config_path: Path, device: torch.device, results_path: Path) -> None:
    """Write all model records plus run metadata as pretty JSON."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_file": str(config_path),
        "device": str(device),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "models": records,
    }
    results_path.write_text(json.dumps(payload, indent=2))


def main(argv: list[str] | None = None) -> None:
    """Load data once, evaluate each model in turn, free it, and save results."""
    args = parse_args(argv)
    config: ExperimentConfig = load_config(args.config)
    device = measurement.resolve_device(config.device)
    corpus = load_corpus_text(
        fetch_parquet(config.perplexity.dataset_repo, config.perplexity.dataset_file, config.data_cache_dir), config.perplexity.text_column
    )
    tasks = {
        task.name: load_choice_items(
            fetch_parquet(task.dataset_repo, task.dataset_file, config.data_cache_dir), task.format, task.num_examples, task.seed
        )
        for task in config.choice_tasks
    }
    records = []
    for spec in config.models:
        print(f"[{spec.label}] loading {spec.hf_id} on {device}", flush=True)
        model, tokenizer = measurement.load_model(spec, device)
        record = {"label": spec.label, "hf_id": spec.hf_id, "family": spec.family.value}
        record["footprint"] = measure_footprint(model, spec, config.storage, device)
        record["weights"] = describe_weights(model, config.storage)
        print(f"[{spec.label}] perplexity on {config.perplexity.name}", flush=True)
        record["perplexity"] = evaluate_perplexity(model, tokenizer, corpus, config.perplexity, device)
        print(f"[{spec.label}] zero-shot tasks: {', '.join(tasks)}", flush=True)
        record["tasks"] = [evaluate_choice_task(model, tokenizer, n, items, device) for n, items in tasks.items()]
        print(f"[{spec.label}] generation speed", flush=True)
        record["speed"] = evaluate_speed(model, tokenizer, config.speed, device)
        records.append(record)
        # Free the model before loading the next one so the two never share memory.
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
    write_results(records, args.config, device, config.results_path)
    print(f"wrote {config.results_path}")


if __name__ == "__main__":
    main()
