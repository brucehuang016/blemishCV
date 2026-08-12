"""Prototype package for inspection square ROI detection."""

from .roi import DetectionConfig, DetectionResult, BorderBand, detect_primary_roi, load_image

__all__ = [
    "BorderBand",
    "DetectionConfig",
    "DetectionResult",
    "detect_primary_roi",
    "load_image",
]
