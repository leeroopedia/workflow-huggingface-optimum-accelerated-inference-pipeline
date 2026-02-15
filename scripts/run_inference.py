#!/usr/bin/env python3
"""
Run accelerated inference using Hugging Face Optimum.

This is the main entry point for the Accelerated Inference Pipeline workflow.
It loads a configuration, creates an optimized pipeline with the selected
backend (ONNX Runtime, OpenVINO, or IPEX), and runs inference on provided inputs.

Usage:
    python scripts/run_inference.py --config config/default.yaml
    python scripts/run_inference.py --task text-classification --model distilbert-base-uncased-finetuned-sst-2-english --accelerator ort
    python scripts/run_inference.py --config config/default.yaml --input "I love this product"
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path so src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backends import BackendDetector
from src.inference import InferenceRunner
from src.utils import format_results, load_config
from src.utils.config_loader import merge_config_with_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run accelerated model inference with Hugging Face Optimum.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file (e.g. config/default.yaml).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Inference task (e.g. text-classification, question-answering).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face model ID or local path.",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        choices=["ort", "ov", "ipex"],
        default=None,
        help="Accelerator backend: ort (ONNX Runtime), ov (OpenVINO), ipex (Intel IPEX).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for inference (e.g. cpu, cuda:0).",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default=None,
        help="Model precision (auto, float32, float16, bfloat16).",
    )
    parser.add_argument(
        "--input",
        type=str,
        nargs="+",
        default=None,
        help="Input text(s) for inference. Overrides inputs from config file.",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["text", "json"],
        default="text",
        help="Output format: text (human-readable) or json.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Allow custom model code from the Hugging Face Hub.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load base config from file if provided
    if args.config:
        config = load_config(args.config)
    else:
        config = {}

    # Merge CLI overrides
    config = merge_config_with_args(
        config,
        task=args.task,
        model=args.model,
        accelerator=args.accelerator,
        device=args.device,
        torch_dtype=args.torch_dtype,
    )

    # Validate required fields
    task = config.get("task")
    model = config.get("model")
    if not task:
        logger.error("No task specified. Use --task or set 'task' in the config file.")
        sys.exit(1)

    # Determine inputs
    inputs = args.input or config.get("inputs", [])
    if not inputs:
        logger.error("No inputs provided. Use --input or set 'inputs' in the config file.")
        sys.exit(1)

    # Show detected backends
    detector = BackendDetector()
    logger.info("--- Backend Availability ---")
    for backend in detector.detect_all():
        status = f"v{backend.version}" if backend.available else "not installed"
        logger.info("  %s (%s): %s", backend.name, backend.accelerator_key, status)

    # Create and run the inference pipeline
    runner = InferenceRunner(
        task=task,
        model=model,
        accelerator=config.get("accelerator"),
        device=config.get("device", "cpu"),
        torch_dtype=config.get("torch_dtype", "auto"),
        use_fast=config.get("use_fast", True),
        trust_remote_code=args.trust_remote_code or config.get("trust_remote_code", False),
    )

    logger.info("--- Pipeline Setup ---")
    runner.setup()

    logger.info("--- Running Inference ---")
    results = runner.run(inputs)

    # Format and print results
    output = format_results(inputs, results, output_format=args.output_format)
    print("\n" + output)

    logger.info("Done.")


if __name__ == "__main__":
    main()
