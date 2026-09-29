"""Torch-facing measurements. Each function returns raw quantities; metrics.py turns them into scores."""

import time
from dataclasses import dataclass

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from llm_compare.config import ModelSpec, PerplexityConfig, SpeedConfig
from llm_compare.eval_data import ChoiceItem

IGNORE_INDEX = -100
CHECKPOINT_SUFFIX = ".safetensors"
# BitNet's AutoBitLinear registers a per-layer `weight_scale` buffer; plain
# nn.Linear does not. That buffer is the marker for "this layer is ternary".
TERNARY_MARKER_BUFFER = "weight_scale"


@dataclass(frozen=True)
class ParameterCounts:
    """Parameters split by whether they are stored as ternary values."""

    total: int
    ternary: int
    other: int


@dataclass(frozen=True)
class NllResult:
    """Summed negative log-likelihood (nats) over a scored span of text."""

    nll_sum: float
    token_count: int
    byte_count: int


@dataclass(frozen=True)
class GenerationRuns:
    """Wall-clock timings from repeated greedy generations of one prompt."""

    prompt_tokens: int
    new_tokens: int
    prefill_s: list[float]
    total_s: list[float]


def resolve_device(requested: str) -> torch.device:
    """Map "auto" to the best available accelerator; pass explicit names through.

    Raises:
        RuntimeError: If an explicitly requested accelerator is unavailable.
    """
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config asks for device 'cuda' but CUDA is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("config asks for device 'mps' but Apple MPS is not available")
    return torch.device(requested)


def load_model(spec: ModelSpec, device: torch.device) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Download (if needed) and load a model + tokenizer in eval mode on ``device``."""
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=getattr(torch, spec.dtype))
    return model.to(device).eval(), tokenizer


def count_parameters(model: PreTrainedModel) -> ParameterCounts:
    """Count parameters, separating ternary (BitLinear) weights from everything else."""
    ternary = sum(
        module.weight.numel()
        for module in model.modules()
        if hasattr(module, TERNARY_MARKER_BUFFER) and hasattr(module, "weight")
    )
    total = sum(p.numel() for p in model.parameters())
    return ParameterCounts(total=total, ternary=ternary, other=total - ternary)


def resident_weight_bytes(model: PreTrainedModel) -> int:
    """Bytes the loaded parameters and buffers actually occupy in memory."""
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors)


def device_memory_bytes(device: torch.device) -> int:
    """Memory currently held by the process on ``device`` (RSS on CPU)."""
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return psutil.Process().memory_info().rss


def checkpoint_bytes(hf_id: str) -> int:
    """Size on disk of the model's safetensors weight files on the Hugging Face Hub.

    Raises:
        ValueError: If the repo has no safetensors files.
    """
    info = HfApi().model_info(hf_id, files_metadata=True)
    sizes = [s.size for s in info.siblings if s.rfilename.endswith(CHECKPOINT_SUFFIX)]
    if not sizes:
        raise ValueError(f"{hf_id} has no {CHECKPOINT_SUFFIX} files; cannot measure checkpoint size")
    return sum(sizes)


def sample_layer_weights(model: PreTrainedModel, layer_name: str) -> np.ndarray:
    """Return one linear layer's weight matrix as float32 numpy.

    Raises:
        KeyError: If the model has no module called ``layer_name``.
    """
    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise KeyError(f"model has no module '{layer_name}'; check storage.weight_sample_layer")
    return modules[layer_name].weight.detach().float().cpu().numpy()


@torch.no_grad()
def measure_nll(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    config: PerplexityConfig,
    device: torch.device,
) -> NllResult:
    """Sliding-window NLL over ``text``, scoring every token exactly once.

    Each window holds ``context_length`` tokens but only its last ``stride``
    new tokens are scored, so every scored token has at least
    ``context_length - stride`` tokens of left context.
    """
    ids = tokenizer(text, return_tensors="pt").input_ids[:, : config.max_eval_tokens]
    seq_len = ids.size(1)
    nll_sum, token_count, prev_end = 0.0, 0, 0
    for begin in range(0, seq_len, config.stride):
        end = min(begin + config.context_length, seq_len)
        window = ids[:, begin:end].to(device)
        labels = window.clone()
        labels[:, : -(end - prev_end)] = IGNORE_INDEX
        logits = model(window).logits[:, :-1].float()
        targets = labels[:, 1:]
        nll_sum += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
            ignore_index=IGNORE_INDEX, reduction="sum",
        ).item()
        token_count += int((targets != IGNORE_INDEX).sum())
        prev_end = end
        if end == seq_len:
            break
    # Token 0 (BOS) is never a prediction target, so the scored text is ids[1:].
    scored_text = tokenizer.decode(ids[0, 1:])
    return NllResult(nll_sum=nll_sum, token_count=token_count, byte_count=len(scored_text.encode("utf-8")))


@torch.no_grad()
def score_choices(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    item: ChoiceItem,
    device: torch.device,
) -> list[float]:
    """Log-probability of each continuation given the shared context, in one batch.

    Context and continuations are tokenised separately so every choice is
    conditioned on the identical context tokens.
    """
    context_ids = tokenizer(item.context).input_ids
    choice_ids = [tokenizer(c, add_special_tokens=False).input_ids for c in item.continuations]
    sequences = [context_ids + c for c in choice_ids]
    width = max(len(s) for s in sequences)
    batch = torch.zeros(len(sequences), width, dtype=torch.long)
    mask = torch.zeros_like(batch)
    for row, seq in enumerate(sequences):
        batch[row, : len(seq)] = torch.tensor(seq)
        mask[row, : len(seq)] = 1
    log_probs = model(batch.to(device), attention_mask=mask.to(device)).logits.float().log_softmax(-1).cpu()
    start = len(context_ids)
    # Position t predicts token t+1, so choice tokens are predicted from start-1 onward.
    return [
        log_probs[row, start - 1 : start - 1 + len(ids)].gather(-1, torch.tensor(ids)[:, None]).sum().item()
        for row, ids in enumerate(choice_ids)
    ]


@torch.no_grad()
def time_generation(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    config: SpeedConfig,
    device: torch.device,
) -> GenerationRuns:
    """Time prefill (one forward over the prompt) and full greedy generation.

    ``.item()`` / ``.cpu()`` force the accelerator to finish before the clock
    stops; without them MPS/CUDA timings measure only kernel launch.
    """
    inputs = tokenizer(config.prompt, return_tensors="pt").to(device)
    prompt_tokens = inputs.input_ids.size(1)
    prefill_s, total_s, new_tokens = [], [], 0
    for run in range(config.warmup_runs + config.timed_runs):
        start = time.perf_counter()
        model(**inputs).logits[0, -1].argmax().item()
        prefill = time.perf_counter() - start
        start = time.perf_counter()
        output = model.generate(
            **inputs, max_new_tokens=config.new_tokens, min_new_tokens=config.new_tokens,
            do_sample=False, pad_token_id=tokenizer.eos_token_id,
        ).cpu()
        total = time.perf_counter() - start
        new_tokens = output.size(1) - prompt_tokens
        if run >= config.warmup_runs:
            prefill_s.append(prefill)
            total_s.append(total)
    return GenerationRuns(prompt_tokens=prompt_tokens, new_tokens=new_tokens, prefill_s=prefill_s, total_s=total_s)
