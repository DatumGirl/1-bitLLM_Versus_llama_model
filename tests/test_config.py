"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest

from llm_compare.config import ChoiceFormat, ModelFamily, load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", ["experiment.toml", "smoke.toml"])
def test_shipped_configs_load(name):
    config = load_config(PROJECT_ROOT / "config" / name)
    assert {m.family for m in config.models} == {ModelFamily.BITNET, ModelFamily.LLAMA}
    assert {t.format for t in config.choice_tasks} == {ChoiceFormat.HELLASWAG, ChoiceFormat.ARC}


def test_missing_file_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.toml"):
        load_config(tmp_path / "nope.toml")


def test_stride_longer_than_context_is_rejected(tmp_path):
    source = (PROJECT_ROOT / "config" / "smoke.toml").read_text()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bad.toml").write_text(source.replace("stride = 512", "stride = 4096"))
    with pytest.raises(ValueError, match="stride"):
        load_config(config_dir / "bad.toml")


def test_missing_section_names_the_key(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "bad.toml").write_text('device = "cpu"\n')
    with pytest.raises(KeyError, match="data_cache_dir"):
        load_config(config_dir / "bad.toml")
