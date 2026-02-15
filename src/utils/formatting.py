"""
Result formatting utilities for inference output.
"""

import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


def format_results(
    inputs: List[str],
    results: List[Any],
    output_format: str = "text",
) -> str:
    """Format inference results for display.

    Args:
        inputs: The original input strings.
        results: The pipeline output for each input.
        output_format: ``"text"`` for human-readable output or ``"json"``
            for machine-readable JSON.

    Returns:
        Formatted string of results.
    """
    if output_format == "json":
        return _format_json(inputs, results)
    return _format_text(inputs, results)


def _format_text(inputs: List[str], results: List[Any]) -> str:
    lines = []
    for i, (inp, result) in enumerate(zip(inputs, results)):
        lines.append(f"--- Input {i + 1} ---")
        lines.append(f"  Text: {inp}")
        if isinstance(result, list):
            for item in result:
                lines.append(f"  {_format_single_result(item)}")
        else:
            lines.append(f"  {_format_single_result(result)}")
        lines.append("")
    return "\n".join(lines)


def _format_json(inputs: List[str], results: List[Any]) -> str:
    output: List[Dict[str, Any]] = []
    for inp, result in zip(inputs, results):
        output.append({"input": inp, "output": result})
    return json.dumps(output, indent=2, default=str)


def _format_single_result(result: Any) -> str:
    if isinstance(result, dict):
        parts = []
        for k, v in result.items():
            if isinstance(v, float):
                parts.append(f"{k}: {v:.4f}")
            else:
                parts.append(f"{k}: {v}")
        return ", ".join(parts)
    return str(result)
