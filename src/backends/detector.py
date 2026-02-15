"""
Backend detection for accelerated inference.

Checks which optimum backend packages are installed (ONNX Runtime, OpenVINO, IPEX)
and selects the appropriate one based on availability or explicit user choice.
This mirrors the detection logic in ``optimum.pipelines.__init__.py``.
"""

import importlib.metadata
import importlib.util
import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

# ONNX Runtime distribution variants that indicate ORT is installed.
_ORT_DISTRIBUTIONS = [
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-rocm",
    "onnxruntime-training",
    "onnxruntime-training-rocm",
    "onnxruntime-training-cpu",
    "onnxruntime-openvino",
    "onnxruntime-vitisai",
    "onnxruntime-armnn",
    "onnxruntime-cann",
    "onnxruntime-dnnl",
    "onnxruntime-acl",
    "onnxruntime-tvm",
    "onnxruntime-qnn",
    "onnxruntime-migraphx",
    "ort-migraphx-nightly",
    "ort-rocm-nightly",
]


@dataclass
class BackendInfo:
    """Information about a detected accelerator backend."""

    name: str
    accelerator_key: str
    available: bool
    version: Optional[str] = None
    install_hint: str = ""


def _is_package_available(
    pkg_name: str,
    pkg_distributions: Optional[List[str]] = None,
) -> tuple[bool, Optional[str]]:
    """Check if a package is available and return (available, version)."""
    package_exists = importlib.util.find_spec(pkg_name) is not None
    if not package_exists:
        return False, None

    distributions = pkg_distributions or [pkg_name]
    if pkg_name not in distributions:
        distributions.append(pkg_name)

    for dist in distributions:
        try:
            pkg_version = importlib.metadata.version(dist)
            return True, pkg_version
        except importlib.metadata.PackageNotFoundError:
            continue

    return False, None


class BackendDetector:
    """Detects available accelerated inference backends.

    Checks for ONNX Runtime, OpenVINO, and Intel IPEX and provides
    information about which backends are ready to use.

    Example::

        detector = BackendDetector()
        backends = detector.detect_all()
        for b in backends:
            print(f"{b.name}: available={b.available}")
    """

    def detect_all(self) -> List[BackendInfo]:
        """Detect all supported backends and return their status."""
        return [
            self._detect_onnxruntime(),
            self._detect_openvino(),
            self._detect_ipex(),
        ]

    def detect_available(self) -> List[BackendInfo]:
        """Return only backends that are currently installed and available."""
        return [b for b in self.detect_all() if b.available]

    def select_backend(self, accelerator: Optional[str] = None) -> str:
        """Select which accelerator backend to use.

        Args:
            accelerator: Explicit backend choice (``"ort"``, ``"ov"``, ``"ipex"``).
                If ``None``, auto-detects in priority order: OpenVINO > ORT > IPEX.

        Returns:
            The accelerator key string (``"ort"``, ``"ov"``, or ``"ipex"``).

        Raises:
            ValueError: If the requested accelerator is not available.
            ImportError: If no accelerator backend is installed.
        """
        if accelerator is not None:
            accelerator = accelerator.lower().strip()
            if accelerator not in ("ort", "ov", "ipex"):
                raise ValueError(
                    f"Unrecognized accelerator '{accelerator}'. "
                    "Supported values: 'ort', 'ov', 'ipex'."
                )
            backend_map = {b.accelerator_key: b for b in self.detect_all()}
            backend = backend_map[accelerator]
            if not backend.available:
                raise ValueError(
                    f"Accelerator '{accelerator}' ({backend.name}) is not available. "
                    f"Install it with: {backend.install_hint}"
                )
            logger.info("Using explicitly requested backend: %s", backend.name)
            return accelerator

        # Auto-detect in priority order: OpenVINO > ONNX Runtime > IPEX
        ov = self._detect_openvino()
        if ov.available and self._is_optimum_intel_available():
            logger.info("Auto-selected OpenVINO backend (optimum-intel[openvino] installed).")
            return "ov"

        ort = self._detect_onnxruntime()
        if ort.available and self._is_optimum_onnx_available():
            logger.info("Auto-selected ONNX Runtime backend (optimum-onnx[onnxruntime] installed).")
            return "ort"

        ipex = self._detect_ipex()
        if ipex.available and self._is_optimum_intel_available():
            logger.info("Auto-selected IPEX backend (optimum-intel[ipex] installed).")
            return "ipex"

        raise ImportError(
            "No accelerator backend is installed. Install one of:\n"
            "  pip install optimum-onnx[onnxruntime]    # ONNX Runtime\n"
            "  pip install optimum-intel[openvino]       # OpenVINO\n"
            "  pip install optimum-intel[ipex]           # Intel IPEX"
        )

    def _detect_onnxruntime(self) -> BackendInfo:
        available, ver = _is_package_available("onnxruntime", _ORT_DISTRIBUTIONS)
        return BackendInfo(
            name="ONNX Runtime",
            accelerator_key="ort",
            available=available,
            version=ver,
            install_hint="pip install optimum-onnx[onnxruntime]",
        )

    def _detect_openvino(self) -> BackendInfo:
        available, ver = _is_package_available("openvino")
        return BackendInfo(
            name="OpenVINO",
            accelerator_key="ov",
            available=available,
            version=ver,
            install_hint="pip install optimum-intel[openvino]",
        )

    def _detect_ipex(self) -> BackendInfo:
        available, ver = _is_package_available("intel_extension_for_pytorch")
        return BackendInfo(
            name="Intel IPEX",
            accelerator_key="ipex",
            available=available,
            version=ver,
            install_hint="pip install optimum-intel[ipex]",
        )

    @staticmethod
    def _is_optimum_onnx_available() -> bool:
        avail, _ = _is_package_available("optimum.onnx")
        return avail

    @staticmethod
    def _is_optimum_intel_available() -> bool:
        avail, _ = _is_package_available("optimum.intel")
        return avail
