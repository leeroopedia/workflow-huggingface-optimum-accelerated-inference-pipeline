"""
Configuration file loader.

Reads YAML configuration files and merges them with command-line overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to a YAML configuration file.

    Returns:
        Dictionary of configuration key-value pairs.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    logger.info("Loading configuration from %s", config_path)
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    logger.debug("Loaded configuration: %s", config)
    return config


def merge_config_with_args(
    config: Dict[str, Any],
    task: str | None = None,
    model: str | None = None,
    accelerator: str | None = None,
    device: str | None = None,
    torch_dtype: str | None = None,
) -> Dict[str, Any]:
    """Merge a loaded config with explicit CLI arguments (CLI takes precedence).

    Args:
        config: Base configuration dictionary.
        task: Override for the task.
        model: Override for the model.
        accelerator: Override for the accelerator.
        device: Override for the device.
        torch_dtype: Override for the torch dtype.

    Returns:
        Merged configuration dictionary.
    """
    merged = dict(config)
    if task is not None:
        merged["task"] = task
    if model is not None:
        merged["model"] = model
    if accelerator is not None:
        merged["accelerator"] = accelerator
    if device is not None:
        merged["device"] = device
    if torch_dtype is not None:
        merged["torch_dtype"] = torch_dtype
    return merged
