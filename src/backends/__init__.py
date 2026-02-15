"""Backend detection and availability checking for accelerated inference."""

from .detector import BackendDetector, BackendInfo

__all__ = ["BackendDetector", "BackendInfo"]
