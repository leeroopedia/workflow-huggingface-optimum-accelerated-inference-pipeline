"""Tests for configuration loading."""

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config_loader import load_config, merge_config_with_args


class TestLoadConfig:
    def test_load_valid_yaml(self, tmp_path):
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text("task: text-classification\nmodel: bert-base\n")
        config = load_config(str(config_file))
        assert config["task"] == "text-classification"
        assert config["model"] == "bert-base"

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_load_empty_yaml(self, tmp_path):
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("")
        config = load_config(str(config_file))
        assert config == {}


class TestMergeConfig:
    def test_cli_overrides_config(self):
        base = {"task": "text-classification", "model": "bert-base", "device": "cpu"}
        merged = merge_config_with_args(base, task="question-answering", device="cuda:0")
        assert merged["task"] == "question-answering"
        assert merged["model"] == "bert-base"
        assert merged["device"] == "cuda:0"

    def test_none_overrides_ignored(self):
        base = {"task": "text-classification", "model": "bert-base"}
        merged = merge_config_with_args(base, task=None, model=None)
        assert merged["task"] == "text-classification"
        assert merged["model"] == "bert-base"
