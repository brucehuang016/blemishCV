from __future__ import annotations

import argparse
from pathlib import Path

from src.roi import (
    DetectionConfig,
    detect_primary_roi,
    draw_debug_overlay,
    load_image,
    save_candidate_debug_image,
    save_projection_debug,
    write_result_logs,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect_image_paths(input_path: str | Path) -> list[Path]:
    source = Path(input_path)
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension for file: {source}")
        return [source]

    if source.is_dir():
        files = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        files.sort()
        return files

    raise FileNotFoundError(f"Input path does not exist: {source}")


def process_image(image_path: Path, output_dir: Path, config: DetectionConfig) -> None:
    image = load_image(image_path)
    stem = image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing {image_path.name}")
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    result = detect_primary_roi(image, config)
    row_profile, col_profile = None, None
    if result.success and result.horizontal_bands and result.vertical_bands:
        from src.roi import compute_darkness_profiles, preprocess_for_border_detection

        gray = preprocess_for_border_detection(image, config)
        row_profile, col_profile = compute_darkness_profiles(gray)
        result.horizontal_bands = result.horizontal_bands
        result.vertical_bands = result.vertical_bands

    if result.success and result.left and result.right and result.top and result.bottom:
        overlay_path = output_dir / f"{stem}_overlay.png"
        roi_path = output_dir / f"{stem}_roi.png"
        profile_path = output_dir / f"{stem}_profiles.png"

        draw_debug_overlay(image, result, overlay_path)

        roi = image[result.roi_top : result.roi_bottom + 1, result.roi_left : result.roi_right + 1]
        if roi.size == 0:
            raise RuntimeError(f"Computed ROI is empty for {image_path.name}")
        if roi.ndim == 3:
            roi = roi[..., :3]
        # Save the original pixels inside the crop, without additional processing.
        import cv2

        cv2.imwrite(str(roi_path), cv2.cvtColor(roi, cv2.COLOR_RGB2BGR) if roi.ndim == 3 else roi)

        if row_profile is not None and col_profile is not None:
            from src.roi import save_projection_debug

            save_projection_debug(row_profile, col_profile, result.horizontal_bands, result.vertical_bands, profile_path, selected=result)

        write_result_logs(result, image.shape[:2], stem)
        print(f"Saved overlay: {overlay_path}")
        print(f"Saved ROI: {roi_path}")
        print(f"Saved projections: {profile_path}")
        return

    overlay_path = output_dir / f"{stem}_candidate_debug.png"
    profile_path = output_dir / f"{stem}_profiles.png"
    from src.roi import compute_darkness_profiles, detect_border_candidates, preprocess_for_border_detection

    gray = preprocess_for_border_detection(image, config)
    row_profile, col_profile = compute_darkness_profiles(gray)
    horizontal = detect_border_candidates(row_profile, "horizontal", config)
    vertical = detect_border_candidates(col_profile, "vertical", config)

    save_candidate_debug_image(image, horizontal, vertical, overlay_path)
    save_projection_debug(row_profile, col_profile, horizontal, vertical, profile_path, selected=None)

    print("Warning: unable to identify a reliable inspection square.")
    print(f"Saved candidate debug image: {overlay_path}")
    print(f"Saved projection debug image: {profile_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect the main inspection square ROI in a microscopy image.")
    parser.add_argument("input", help="Image path or directory containing images")
    parser.add_argument("--output-dir", default="data/outputs", help="Directory for debug overlays and cropped ROI outputs")
    parser.add_argument("--blur-kernel", type=int, default=9, help="Gaussian blur kernel for border detection preprocessing")
    parser.add_argument("--darkness-threshold", type=float, default=2.2, help="Robust threshold for dark border detection")
    parser.add_argument("--minimum-border-width", type=int, default=6, help="Minimum width of a dark border band")
    parser.add_argument("--maximum-border-width", type=int, default=250, help="Maximum width of a dark border band")
    parser.add_argument("--band-merge-distance", type=int, default=8, help="Distance to merge nearby candidate bands")
    parser.add_argument("--minimum-roi-fraction", type=float, default=0.28, help="Minimum area fraction for a candidate ROI")
    parser.add_argument("--maximum-aspect-ratio-error", type=float, default=0.2, help="Max aspect error allowed for candidate ROI")
    parser.add_argument("--interior-margin", type=int, default=8, help="Margin between border and ROI inside edge")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DetectionConfig(
        blur_kernel=args.blur_kernel,
        darkness_threshold=args.darkness_threshold,
        minimum_border_width=args.minimum_border_width,
        maximum_border_width=args.maximum_border_width,
        band_merge_distance=args.band_merge_distance,
        minimum_roi_fraction=args.minimum_roi_fraction,
        maximum_aspect_ratio_error=args.maximum_aspect_ratio_error,
        interior_margin=args.interior_margin,
    )

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    image_paths = collect_image_paths(input_path)

    if not image_paths:
        raise FileNotFoundError(f"No supported image files found under {input_path}")

    for image_path in image_paths:
        process_image(image_path, output_dir, config)


if __name__ == "__main__":
    main()
