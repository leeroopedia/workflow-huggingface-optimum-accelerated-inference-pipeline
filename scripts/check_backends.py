#!/usr/bin/env python3
"""
Check which accelerated inference backends are available.

Scans the Python environment for ONNX Runtime, OpenVINO, and Intel IPEX
and reports which backends are ready to use.

Usage:
    python scripts/check_backends.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backends import BackendDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Checking accelerated inference backends...")

    detector = BackendDetector()
    backends = detector.detect_all()

    print("\n=== Accelerated Inference Backend Status ===\n")
    for backend in backends:
        if backend.available:
            print(f"  [OK]  {backend.name} ({backend.accelerator_key}) - v{backend.version}")
        else:
            print(f"  [--]  {backend.name} ({backend.accelerator_key}) - not installed")
            print(f"        Install: {backend.install_hint}")
    print()

    available = detector.detect_available()
    if available:
        try:
            selected = detector.select_backend()
            print(f"Auto-selected backend: {selected}")
        except ImportError as e:
            print(f"Auto-selection note: {e}")
    else:
        print("No backends available. Install at least one:")
        print("  pip install optimum-onnx[onnxruntime]")
        print("  pip install optimum-intel[openvino]")
        print("  pip install optimum-intel[ipex]")

    print()


if __name__ == "__main__":
    main()
