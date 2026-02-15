#!/usr/bin/env python3
"""
Benchmark accelerated inference throughput.

Measures inference latency and throughput for a given model, task, and backend
by running repeated inference on sample inputs.

Usage:
    python scripts/benchmark.py --config config/default.yaml --num-runs 50
    python scripts/benchmark.py --task text-classification --model distilbert-base-uncased-finetuned-sst-2-english --accelerator ort --num-runs 100
    python scripts/benchmark.py --help
"""

import argparse
import logging
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference import InferenceRunner
from src.utils import load_config
from src.utils.config_loader import merge_config_with_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark accelerated inference throughput.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config file path.")
    parser.add_argument("--task", type=str, default=None, help="Inference task.")
    parser.add_argument("--model", type=str, default=None, help="Model ID or path.")
    parser.add_argument(
        "--accelerator",
        type=str,
        choices=["ort", "ov", "ipex"],
        default=None,
        help="Accelerator backend.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda:0).")
    parser.add_argument(
        "--num-runs",
        type=int,
        default=50,
        help="Number of inference runs for benchmarking (default: 50).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Number of warmup runs before timing (default: 5).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="The quick brown fox jumps over the lazy dog.",
        help="Input text for benchmarking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        config = {}

    config = merge_config_with_args(
        config,
        task=args.task,
        model=args.model,
        accelerator=args.accelerator,
        device=args.device,
    )

    task = config.get("task")
    model = config.get("model")
    if not task:
        logger.error("No task specified.")
        sys.exit(1)

    runner = InferenceRunner(
        task=task,
        model=model,
        accelerator=config.get("accelerator"),
        device=config.get("device", "cpu"),
        torch_dtype=config.get("torch_dtype", "auto"),
    )

    logger.info("Setting up pipeline for benchmarking...")
    runner.setup()

    # Warmup
    logger.info("Warming up (%d runs)...", args.warmup_runs)
    for _ in range(args.warmup_runs):
        runner.run(args.input)

    # Benchmark
    logger.info("Benchmarking (%d runs)...", args.num_runs)
    latencies = []
    for _ in range(args.num_runs):
        start = time.perf_counter()
        runner.run(args.input)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        latencies.append(elapsed)

    # Report
    print(f"\n=== Benchmark Results ===")
    print(f"  Task:        {task}")
    print(f"  Model:       {model}")
    print(f"  Accelerator: {config.get('accelerator', 'auto')}")
    print(f"  Device:      {config.get('device', 'cpu')}")
    print(f"  Runs:        {args.num_runs}")
    print(f"  ---")
    print(f"  Mean latency:   {statistics.mean(latencies):.2f} ms")
    print(f"  Median latency: {statistics.median(latencies):.2f} ms")
    print(f"  Std dev:        {statistics.stdev(latencies):.2f} ms")
    print(f"  Min latency:    {min(latencies):.2f} ms")
    print(f"  Max latency:    {max(latencies):.2f} ms")
    print(f"  Throughput:     {1000 / statistics.mean(latencies):.1f} inferences/sec")
    print()


if __name__ == "__main__":
    main()
