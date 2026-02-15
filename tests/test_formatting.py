"""Tests for result formatting utilities."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.formatting import format_results


class TestFormatResults:
    def test_text_format(self):
        inputs = ["Hello world"]
        results = [[{"label": "POSITIVE", "score": 0.9876}]]
        output = format_results(inputs, results, output_format="text")
        assert "Input 1" in output
        assert "Hello world" in output
        assert "POSITIVE" in output

    def test_json_format(self):
        inputs = ["Hello world"]
        results = [[{"label": "POSITIVE", "score": 0.9876}]]
        output = format_results(inputs, results, output_format="json")
        parsed = json.loads(output)
        assert len(parsed) == 1
        assert parsed[0]["input"] == "Hello world"

    def test_multiple_inputs(self):
        inputs = ["Input one", "Input two"]
        results = [
            [{"label": "POSITIVE", "score": 0.9}],
            [{"label": "NEGATIVE", "score": 0.8}],
        ]
        output = format_results(inputs, results, output_format="text")
        assert "Input 1" in output
        assert "Input 2" in output
