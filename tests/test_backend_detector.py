"""Tests for backend detection logic."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backends.detector import BackendDetector, _is_package_available


class TestIsPackageAvailable:
    def test_available_package(self):
        available, ver = _is_package_available("pip")
        assert available is True
        assert ver is not None

    def test_unavailable_package(self):
        available, ver = _is_package_available("nonexistent_package_xyz_12345")
        assert available is False
        assert ver is None


class TestBackendDetector:
    def test_detect_all_returns_three_backends(self):
        detector = BackendDetector()
        backends = detector.detect_all()
        assert len(backends) == 3
        keys = {b.accelerator_key for b in backends}
        assert keys == {"ort", "ov", "ipex"}

    def test_detect_available_subset(self):
        detector = BackendDetector()
        available = detector.detect_available()
        all_backends = detector.detect_all()
        assert len(available) <= len(all_backends)

    def test_select_backend_invalid_raises(self):
        detector = BackendDetector()
        with pytest.raises(ValueError, match="Unrecognized accelerator"):
            detector.select_backend("invalid_backend")

    def test_select_backend_explicit_unavailable_raises(self):
        detector = BackendDetector()
        # Mock all backends as unavailable
        with patch.object(detector, "_detect_onnxruntime") as mock_ort:
            mock_ort.return_value.available = False
            mock_ort.return_value.name = "ONNX Runtime"
            mock_ort.return_value.accelerator_key = "ort"
            mock_ort.return_value.install_hint = "pip install ..."
            with patch.object(detector, "_detect_openvino") as mock_ov:
                mock_ov.return_value.available = False
                mock_ov.return_value.accelerator_key = "ov"
                with patch.object(detector, "_detect_ipex") as mock_ipex:
                    mock_ipex.return_value.available = False
                    mock_ipex.return_value.accelerator_key = "ipex"
                    with pytest.raises(ValueError, match="not available"):
                        detector.select_backend("ort")


class TestBackendInfo:
    def test_backend_info_fields(self):
        detector = BackendDetector()
        for backend in detector.detect_all():
            assert backend.name
            assert backend.accelerator_key in ("ort", "ov", "ipex")
            assert isinstance(backend.available, bool)
            assert backend.install_hint
