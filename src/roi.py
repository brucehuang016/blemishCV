from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class DetectionConfig:
    """Tunable parameters for dark border band detection."""

    blur_kernel: int = 9
    darkness_threshold: float = 2.2
    minimum_border_width: int = 6
    maximum_border_width: int = 250
    band_merge_distance: int = 8
    minimum_roi_fraction: float = 0.28
    maximum_aspect_ratio_error: float = 0.2
    interior_margin: int = 8
    profile_window: int = 31
    min_candidate_score: float = 0.3


@dataclass(frozen=True)
class BorderBand:
    axis: str
    start: int
    end: int
    width: int
    center: float
    mean_gray: float
    darkness_score: float


@dataclass
class DetectionResult:
    horizontal_bands: list[BorderBand] = field(default_factory=list)
    vertical_bands: list[BorderBand] = field(default_factory=list)
    left: BorderBand | None = None
    right: BorderBand | None = None
    top: BorderBand | None = None
    bottom: BorderBand | None = None
    roi_left: int | None = None
    roi_right: int | None = None
    roi_top: int | None = None
    roi_bottom: int | None = None
    score: float = 0.0
    success: bool = False

    @property
    def roi(self) -> tuple[int, int, int, int] | None:
        if None in (self.roi_left, self.roi_right, self.roi_top, self.roi_bottom):
            return None
        return (self.roi_left, self.roi_right, self.roi_top, self.roi_bottom)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk and validate that it is usable."""
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Unsupported image shape for {image_path}: {image.shape}")


def preprocess_for_border_detection(image: np.ndarray, config: DetectionConfig | None = None) -> np.ndarray:
    """Convert to grayscale and lightly smooth to reduce the grid texture."""
    cfg = config or DetectionConfig()
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.astype(np.float32)

    if cfg.blur_kernel > 1:
        k = cfg.blur_kernel
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.float32)
    return gray


def _smooth_profile(profile: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return profile.astype(np.float32)
    kernel = np.ones(window, dtype=np.float32) / float(window)
    padded = np.pad(profile.astype(np.float32), (window // 2, window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def compute_darkness_profiles(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the average row and column darkness profiles."""
    row_profile = gray.mean(axis=1).astype(np.float32)
    col_profile = gray.mean(axis=0).astype(np.float32)
    return row_profile, col_profile


def _merge_runs(runs: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged: list[tuple[int, int]] = []
    current_start, current_end = runs[0]
    for start, end in runs[1:]:
        if start <= current_end + 1:
            current_end = max(current_end, end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))
    return merged


def detect_border_candidates(
    profile: np.ndarray,
    axis: str,
    config: DetectionConfig | None = None,
) -> list[BorderBand]:
    """Find contiguous dark runs that can represent thick border bands."""
    cfg = config or DetectionConfig()
    profile = _smooth_profile(profile, cfg.profile_window)
    baseline = float(np.median(profile))
    robust_sigma = max(float(np.median(np.abs(profile - baseline))) * 1.4826, 1.0)
    threshold = baseline - cfg.darkness_threshold * robust_sigma

    mask = profile <= threshold
    indices = np.where(mask)[0]
    if indices.size == 0:
        return []

    starts: list[int] = []
    ends: list[int] = []
    run_start = int(indices[0])
    prev_index = int(indices[0])
    for idx in indices[1:]:
        if idx == prev_index + 1:
            prev_index = int(idx)
            continue
        starts.append(run_start)
        ends.append(prev_index)
        run_start = int(idx)
        prev_index = int(idx)
    starts.append(run_start)
    ends.append(prev_index)

    runs = []
    for start, end in zip(starts, ends):
        width = end - start + 1
        if not (cfg.minimum_border_width <= width <= cfg.maximum_border_width):
            continue
        runs.append((start, end))

    merged = _merge_runs(runs)
    bands: list[BorderBand] = []
    for start, end in merged:
        width = end - start + 1
        if width < cfg.minimum_border_width:
            continue
        if width > cfg.maximum_border_width:
            continue
        band_profile = profile[start : end + 1]
        mean_gray = float(np.mean(band_profile))
        darkness_score = float((baseline - mean_gray) / max(robust_sigma, 1.0))
        if darkness_score <= 0:
            continue
        center = float(start + end) / 2.0
        bands.append(
            BorderBand(
                axis=axis,
                start=start,
                end=end,
                width=width,
                center=center,
                mean_gray=mean_gray,
                darkness_score=darkness_score,
            )
        )

    bands.sort(key=lambda b: b.center)
    return bands


def _score_rectangle(
    left: BorderBand,
    right: BorderBand,
    top: BorderBand,
    bottom: BorderBand,
    image_shape: tuple[int, int],
    config: DetectionConfig,
) -> float:
    height, width = image_shape[:2]
    roi_left = left.end + 1
    roi_right = right.start - 1
    roi_top = top.end + 1
    roi_bottom = bottom.start - 1

    if roi_left >= roi_right or roi_top >= roi_bottom:
        return -1.0

    rect_width = roi_right - roi_left + 1
    rect_height = roi_bottom - roi_top + 1
    image_area = width * height
    rect_area = rect_width * rect_height
    area_fraction = rect_area / max(image_area, 1)

    if area_fraction < config.minimum_roi_fraction:
        return -1.0

    center_x = width / 2.0
    center_y = height / 2.0
    inside_center = (
        roi_left <= center_x <= roi_right and roi_top <= center_y <= roi_bottom
    )

    aspect_ratio = max(rect_width, rect_height) / max(min(rect_width, rect_height), 1)
    squareness = 1.0 / max(aspect_ratio, 1.0)
    aspect_error = abs(rect_width - rect_height) / max(rect_width, rect_height)
    if aspect_error > config.maximum_aspect_ratio_error:
        return -1.0

    centrality = 1.0 if inside_center else max(0.0, 1.0 - (abs(center_x - ((roi_left + roi_right) / 2.0)) / width + abs(center_y - ((roi_top + roi_bottom) / 2.0)) / height))
    darkness = (
        left.mean_gray + right.mean_gray + top.mean_gray + bottom.mean_gray
    ) / (4.0 * 255.0)
    band_strength = (
        left.darkness_score + right.darkness_score + top.darkness_score + bottom.darkness_score
    ) / max(4.0, 1.0)

    score = (
        0.45 * min(area_fraction / 0.7, 1.0)
        + 0.25 * centrality
        + 0.20 * squareness
        + 0.10 * min(darkness, 1.0)
        + 0.05 * min(band_strength / 5.0, 1.0)
    )

    return float(score)


def select_primary_square(
    image_shape: tuple[int, int],
    horizontal_bands: Sequence[BorderBand],
    vertical_bands: Sequence[BorderBand],
    config: DetectionConfig | None = None,
) -> DetectionResult:
    """Select the most plausible central inspection square from candidate border bands."""
    cfg = config or DetectionConfig()
    if not horizontal_bands or not vertical_bands:
        return DetectionResult()

    best_result = DetectionResult(horizontal_bands=list(horizontal_bands), vertical_bands=list(vertical_bands))
    best_score = -1.0

    h_bands = sorted(horizontal_bands, key=lambda b: b.center)
    v_bands = sorted(vertical_bands, key=lambda b: b.center)

    for top in h_bands:
        for bottom in h_bands:
            if bottom.start <= top.end + 2 or bottom.center <= top.center:
                continue
            for left in v_bands:
                for right in v_bands:
                    if right.start <= left.end + 2 or right.center <= left.center:
                        continue
                    score = _score_rectangle(left, right, top, bottom, image_shape, cfg)
                    if score < cfg.min_candidate_score:
                        continue
                    if score > best_score:
                        best_score = score
                        roi_left = left.end + 1 + cfg.interior_margin
                        roi_right = right.start - 1 - cfg.interior_margin
                        roi_top = top.end + 1 + cfg.interior_margin
                        roi_bottom = bottom.start - 1 - cfg.interior_margin
                        if roi_left >= roi_right or roi_top >= roi_bottom:
                            continue
                        best_result = DetectionResult(
                            horizontal_bands=list(horizontal_bands),
                            vertical_bands=list(vertical_bands),
                            left=left,
                            right=right,
                            top=top,
                            bottom=bottom,
                            roi_left=max(0, roi_left),
                            roi_right=min(image_shape[1] - 1, roi_right),
                            roi_top=max(0, roi_top),
                            roi_bottom=min(image_shape[0] - 1, roi_bottom),
                            score=score,
                            success=True,
                        )

    return best_result


def crop_inside_borders(
    image_shape: tuple[int, int],
    left: BorderBand | None,
    right: BorderBand | None,
    top: BorderBand | None,
    bottom: BorderBand | None,
    config: DetectionConfig | None = None,
) -> tuple[int, int, int, int] | None:
    """Crop inside the dark border bands while leaving the border itself out."""
    cfg = config or DetectionConfig()
    if None in (left, right, top, bottom):
        return None

    roi_left = max(0, left.end + 1 + cfg.interior_margin)
    roi_right = max(0, right.start - 1 - cfg.interior_margin)
    roi_top = max(0, top.end + 1 + cfg.interior_margin)
    roi_bottom = max(0, bottom.start - 1 - cfg.interior_margin)

    if roi_left >= roi_right or roi_top >= roi_bottom:
        return None
    h, w = image_shape[:2]
    roi_left = min(roi_left, w - 1)
    roi_right = min(roi_right, w - 1)
    roi_top = min(roi_top, h - 1)
    roi_bottom = min(roi_bottom, h - 1)
    if roi_left >= roi_right or roi_top >= roi_bottom:
        return None
    return (roi_left, roi_right, roi_top, roi_bottom)


def detect_primary_roi(image: np.ndarray, config: DetectionConfig | None = None) -> DetectionResult:
    """Run the full border-detection pipeline and return the selected ROI."""
    cfg = config or DetectionConfig()
    gray = preprocess_for_border_detection(image, cfg)
    row_profile, col_profile = compute_darkness_profiles(gray)
    horizontal = detect_border_candidates(row_profile, "horizontal", cfg)
    vertical = detect_border_candidates(col_profile, "vertical", cfg)
    result = select_primary_square(gray.shape, horizontal, vertical, cfg)

    if result.success:
        result.roi_left = max(0, result.left.end + 1 + cfg.interior_margin) if result.left else None
        result.roi_right = min(gray.shape[1] - 1, result.right.start - 1 - cfg.interior_margin) if result.right else None
        result.roi_top = max(0, result.top.end + 1 + cfg.interior_margin) if result.top else None
        result.roi_bottom = min(gray.shape[0] - 1, result.bottom.start - 1 - cfg.interior_margin) if result.bottom else None
        if result.roi_left is not None and result.roi_right is not None and result.roi_top is not None and result.roi_bottom is not None:
            if result.roi_left >= result.roi_right or result.roi_top >= result.roi_bottom:
                result.success = False

    return result


def _draw_band_label(image: np.ndarray, x: int, y: int, label: str, color: tuple[int, int, int], scale: float = 0.8) -> None:
    cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_debug_overlay(
    image: np.ndarray,
    result: DetectionResult,
    output_path: str | Path | None = None,
) -> np.ndarray:
    """Draw the detected borders and ROI on the original image."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)

    colors = {
        "LEFT": (0, 0, 255),
        "RIGHT": (0, 165, 255),
        "TOP": (0, 255, 0),
        "BOTTOM": (255, 0, 255),
        "ROI": (255, 255, 0),
    }

    for band, label in [(result.left, "LEFT"), (result.right, "RIGHT"), (result.top, "TOP"), (result.bottom, "BOTTOM")]:
        if band is None:
            continue
        if band.axis == "vertical":
            x = band.start
            cv2.line(canvas, (x, 0), (x, canvas.shape[0] - 1), colors[label], 3)
            cv2.line(canvas, (band.end, 0), (band.end, canvas.shape[0] - 1), colors[label], 3)
            _draw_band_label(canvas, max(8, x + 5), 30, label, colors[label])
        else:
            y = band.start
            cv2.line(canvas, (0, y), (canvas.shape[1] - 1, y), colors[label], 3)
            cv2.line(canvas, (0, band.end), (canvas.shape[1] - 1, band.end), colors[label], 3)
            _draw_band_label(canvas, 20, max(20, y + 20), label, colors[label])

    if result.roi is not None:
        left, right, top, bottom = result.roi
        cv2.rectangle(canvas, (left, top), (right, bottom), colors["ROI"], 3)
        cv2.putText(canvas, "ROI", (left + 12, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors["ROI"], 2, cv2.LINE_AA)

    if output_path is not None:
        cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return canvas


def save_projection_debug(
    row_profile: np.ndarray,
    col_profile: np.ndarray,
    horizontal_bands: Sequence[BorderBand],
    vertical_bands: Sequence[BorderBand],
    output_path: str | Path,
    selected: DetectionResult | None = None,
) -> None:
    """Save a projection plot with detected band annotations."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    fig.suptitle("Darkness projections")

    axes[0].plot(row_profile, color="tab:blue", linewidth=1.5)
    axes[0].set_title("Row darkness profile")
    axes[0].set_xlabel("Row index")
    axes[0].set_ylabel("Mean intensity")
    for band in horizontal_bands:
        axes[0].axvspan(band.start, band.end, color="tab:orange", alpha=0.15)
        if selected and selected.top and band == selected.top:
            axes[0].axvspan(band.start, band.end, color="tab:green", alpha=0.35)
        if selected and selected.bottom and band == selected.bottom:
            axes[0].axvspan(band.start, band.end, color="tab:red", alpha=0.35)

    axes[1].plot(col_profile, color="tab:purple", linewidth=1.5)
    axes[1].set_title("Column darkness profile")
    axes[1].set_xlabel("Column index")
    axes[1].set_ylabel("Mean intensity")
    for band in vertical_bands:
        axes[1].axvspan(band.start, band.end, color="tab:orange", alpha=0.15)
        if selected and selected.left and band == selected.left:
            axes[1].axvspan(band.start, band.end, color="tab:green", alpha=0.35)
        if selected and selected.right and band == selected.right:
            axes[1].axvspan(band.start, band.end, color="tab:red", alpha=0.35)

    fig.savefig(str(output_path), dpi=180)
    plt.close(fig)


def save_candidate_debug_image(
    image: np.ndarray,
    horizontal_bands: Sequence[BorderBand],
    vertical_bands: Sequence[BorderBand],
    output_path: str | Path,
) -> None:
    """Save a fallback debug image highlighting candidate bands."""
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    else:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    for band in horizontal_bands:
        y0 = max(0, band.start)
        y1 = min(canvas.shape[0] - 1, band.end)
        cv2.line(canvas, (0, y0), (canvas.shape[1] - 1, y0), (0, 255, 0), 2)
        cv2.line(canvas, (0, y1), (canvas.shape[1] - 1, y1), (0, 255, 0), 2)
    for band in vertical_bands:
        x0 = max(0, band.start)
        x1 = min(canvas.shape[1] - 1, band.end)
        cv2.line(canvas, (x0, 0), (x0, canvas.shape[0] - 1), (255, 0, 0), 2)
        cv2.line(canvas, (x1, 0), (x1, canvas.shape[0] - 1), (255, 0, 0), 2)

    cv2.imwrite(str(output_path), canvas)


def write_result_logs(result: DetectionResult, image_shape: tuple[int, int], stem: str) -> None:
    if result.success and result.left and result.right and result.top and result.bottom:
        print(f"Detected borders:")
        print(f"  left:   x={result.left.start}..{result.left.end}")
        print(f"  right:  x={result.right.start}..{result.right.end}")
        print(f"  top:    y={result.top.start}..{result.top.end}")
        print(f"  bottom: y={result.bottom.start}..{result.bottom.end}")
        if result.roi_left is not None and result.roi_right is not None and result.roi_top is not None and result.roi_bottom is not None:
            print(
                f"ROI: x={result.roi_left}..{result.roi_right}, y={result.roi_top}..{result.roi_bottom}"
            )
            print(f"ROI size: {result.roi_right - result.roi_left + 1}x{result.roi_bottom - result.roi_top + 1}")
    else:
        print("Warning: unable to identify a reliable inspection square.")
        print(f"Candidate bands found: {len(result.horizontal_bands)} horizontal / {len(result.vertical_bands)} vertical")


__all__ = [
    "BorderBand",
    "DetectionConfig",
    "DetectionResult",
    "compute_darkness_profiles",
    "crop_inside_borders",
    "detect_border_candidates",
    "detect_primary_roi",
    "draw_debug_overlay",
    "load_image",
    "preprocess_for_border_detection",
    "save_candidate_debug_image",
    "save_projection_debug",
    "select_primary_square",
    "write_result_logs",
]
