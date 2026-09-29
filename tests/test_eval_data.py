"""Tests for dataset parsing (no network: tiny parquet files are built in tmp_path)."""

import pandas as pd

from llm_compare.config import ChoiceFormat
from llm_compare.eval_data import load_choice_items, load_corpus_text


def test_hellaswag_rows_are_cleaned_and_labelled(tmp_path):
    path = tmp_path / "hs.parquet"
    pd.DataFrame([{
        "activity_label": "Cooking", "ctx_a": "A man cracks eggs.", "ctx_b": "he",
        "endings": ["whisks them [title] fast.", "sleeps.", "flies.", "sings."], "label": "0",
    }]).to_parquet(path)
    [item] = load_choice_items(path, ChoiceFormat.HELLASWAG, num_examples=5, seed=0)
    assert item.context == "Cooking: A man cracks eggs. He"
    assert item.continuations[0] == " whisks them. fast."
    assert item.label == 0


def test_arc_answer_key_maps_to_choice_index(tmp_path):
    path = tmp_path / "arc.parquet"
    pd.DataFrame([{
        "question": "What is 2+2?", "answerKey": "C",
        "choices": {"text": ["1", "3", "4"], "label": ["A", "B", "C"]},
    }]).to_parquet(path)
    [item] = load_choice_items(path, ChoiceFormat.ARC, num_examples=5, seed=0)
    assert item.label == 2
    assert item.continuations == (" 1", " 3", " 4")


def test_sampling_is_deterministic_for_a_seed(tmp_path):
    path = tmp_path / "arc.parquet"
    rows = [
        {"question": f"q{i}", "answerKey": "A", "choices": {"text": ["x"], "label": ["A"]}}
        for i in range(50)
    ]
    pd.DataFrame(rows).to_parquet(path)
    first = load_choice_items(path, ChoiceFormat.ARC, num_examples=10, seed=7)
    second = load_choice_items(path, ChoiceFormat.ARC, num_examples=10, seed=7)
    assert first == second


def test_corpus_joins_paragraphs(tmp_path):
    path = tmp_path / "wiki.parquet"
    pd.DataFrame({"text": ["a", "b"]}).to_parquet(path)
    assert load_corpus_text(path, "text") == "a\n\nb"
