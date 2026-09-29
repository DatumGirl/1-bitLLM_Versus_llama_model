"""Download and parse the evaluation datasets into plain Python types."""

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from llm_compare.config import ChoiceFormat

PARAGRAPH_SEPARATOR = "\n\n"
HELLASWAG_BRACKETS = re.compile(r"\[.*?\]")


@dataclass(frozen=True)
class ChoiceItem:
    """One multiple-choice question: shared context, candidate continuations, gold index."""

    context: str
    continuations: tuple[str, ...]
    label: int


def fetch_parquet(repo_id: str, filename: str, cache_dir: Path) -> Path:
    """Download one parquet file from a Hugging Face dataset repo (cached after the first call).

    Raises:
        huggingface_hub.errors.EntryNotFoundError: If ``filename`` is not in the repo.
    """
    return Path(hf_hub_download(repo_id, filename, repo_type="dataset", cache_dir=cache_dir))


def load_corpus_text(parquet_path: Path, text_column: str) -> str:
    """Join a text column into one document, the way the WikiText perplexity recipe does.

    Raises:
        KeyError: If the column is absent.
    """
    frame = pd.read_parquet(parquet_path)
    if text_column not in frame.columns:
        raise KeyError(f"{parquet_path} has no column '{text_column}'; found {list(frame.columns)}")
    return PARAGRAPH_SEPARATOR.join(frame[text_column].tolist())


def load_choice_items(
    parquet_path: Path, fmt: ChoiceFormat, num_examples: int, seed: int
) -> list[ChoiceItem]:
    """Parse a multiple-choice dataset and take a seeded random sample.

    Args:
        parquet_path: Local parquet file.
        fmt: Which dataset layout the file uses.
        num_examples: Sample size; the whole split is used if it is smaller.
        seed: Sampling seed, so both models see identical questions.
    """
    frame = pd.read_parquet(parquet_path)
    sample = frame.sample(n=min(num_examples, len(frame)), random_state=seed)
    parse_row = _hellaswag_item if fmt is ChoiceFormat.HELLASWAG else _arc_item
    return [parse_row(row) for row in sample.to_dict("records")]


def _hellaswag_item(row: dict) -> ChoiceItem:
    """Build a HellaSwag item using the lm-evaluation-harness prompt format.

    WikiHow-sourced rows carry artefacts like ``[title]`` and ``[header]``,
    which are stripped the same way lm-eval does.
    """
    raw = [f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}", *row["endings"]]
    cleaned = [
        HELLASWAG_BRACKETS.sub("", text.strip().replace(" [title]", ". ")).replace("  ", " ")
        for text in raw
    ]
    return ChoiceItem(
        context=cleaned[0],
        continuations=tuple(" " + ending for ending in cleaned[1:]),
        label=int(row["label"]),
    )


def _arc_item(row: dict) -> ChoiceItem:
    """Build an ARC item in the ``Question: ...\\nAnswer:`` format.

    Raises:
        ValueError: If the answer key is not one of the listed choice labels.
    """
    labels = list(row["choices"]["label"])
    if row["answerKey"] not in labels:
        raise ValueError(f"ARC answerKey {row['answerKey']!r} not in choice labels {labels}")
    return ChoiceItem(
        context=f"Question: {row['question']}\nAnswer:",
        continuations=tuple(" " + text for text in row["choices"]["text"]),
        label=labels.index(row["answerKey"]),
    )
