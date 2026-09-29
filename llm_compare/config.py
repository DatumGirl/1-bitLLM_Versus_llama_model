"""Typed experiment configuration, loaded from a TOML file."""

import tomllib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class ModelFamily(str, Enum):
    """Weight format of a model under test."""

    BITNET = "bitnet"
    LLAMA = "llama"


class ChoiceFormat(str, Enum):
    """Supported multiple-choice dataset layouts."""

    HELLASWAG = "hellaswag"
    ARC = "arc"


@dataclass(frozen=True)
class ModelSpec:
    """One model to benchmark."""

    label: str
    hf_id: str
    family: ModelFamily
    dtype: str


@dataclass(frozen=True)
class StorageConfig:
    """Bit widths used to compute theoretical weight storage."""

    ternary_bits_per_weight: float
    packed_bits_per_weight: float
    full_precision_bits: float
    weight_sample_layer: str
    weight_histogram_bins: int
    weight_histogram_range: float


@dataclass(frozen=True)
class PerplexityConfig:
    """Sliding-window language-modelling evaluation settings."""

    name: str
    dataset_repo: str
    dataset_file: str
    text_column: str
    context_length: int
    stride: int
    max_eval_tokens: int


@dataclass(frozen=True)
class ChoiceTaskConfig:
    """A zero-shot multiple-choice benchmark."""

    name: str
    format: ChoiceFormat
    dataset_repo: str
    dataset_file: str
    num_examples: int
    seed: int


@dataclass(frozen=True)
class SpeedConfig:
    """Generation latency / throughput settings."""

    prompt: str
    new_tokens: int
    warmup_runs: int
    timed_runs: int


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything the experiment needs, validated at load time."""

    device: str
    data_cache_dir: Path
    results_path: Path
    storage: StorageConfig
    models: tuple[ModelSpec, ...]
    perplexity: PerplexityConfig
    choice_tasks: tuple[ChoiceTaskConfig, ...]
    speed: SpeedConfig


def load_config(path: Path) -> ExperimentConfig:
    """Read and validate the experiment TOML.

    Relative paths inside the file are resolved against the file's parent's
    parent (the project root, since the config lives in ``config/``).

    Args:
        path: Location of the TOML file.

    Returns:
        The parsed configuration.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If a required key is missing (message names the key).
        ValueError: If a value is out of range or an enum is unknown.
    """
    if not path.is_file():
        raise FileNotFoundError(f"experiment config not found at {path}")
    raw = tomllib.loads(path.read_text())
    project_root = path.resolve().parent.parent
    config = ExperimentConfig(
        device=_require(raw, "device"),
        data_cache_dir=project_root / _require(raw, "data_cache_dir"),
        results_path=project_root / _require(raw, "results_path"),
        storage=StorageConfig(**_require(raw, "storage")),
        models=tuple(
            ModelSpec(**{**m, "family": ModelFamily(m["family"])})
            for m in _require(raw, "models")
        ),
        perplexity=PerplexityConfig(**_require(raw, "perplexity")),
        choice_tasks=tuple(
            ChoiceTaskConfig(**{**t, "format": ChoiceFormat(t["format"])})
            for t in _require(raw, "choice_tasks")
        ),
        speed=SpeedConfig(**_require(raw, "speed")),
    )
    _validate(config)
    return config


def _require(raw: dict, key: str):
    """Return ``raw[key]`` or fail with a message naming the missing key."""
    if key not in raw:
        raise KeyError(f"experiment config is missing required key '{key}'")
    return raw[key]


def _validate(config: ExperimentConfig) -> None:
    """Reject configurations that would produce meaningless measurements."""
    ppl = config.perplexity
    if not 0 < ppl.stride <= ppl.context_length:
        raise ValueError(
            f"perplexity.stride ({ppl.stride}) must be in (0, context_length={ppl.context_length}]"
        )
    if ppl.max_eval_tokens <= ppl.context_length:
        raise ValueError(
            f"perplexity.max_eval_tokens ({ppl.max_eval_tokens}) must exceed "
            f"context_length ({ppl.context_length})"
        )
    if config.speed.timed_runs < 1:
        raise ValueError("speed.timed_runs must be at least 1")
    if not config.models:
        raise ValueError("config lists no [[models]] to evaluate")
