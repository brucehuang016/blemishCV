# Inspection ROI Prototype

This project is a lightweight starting prototype for locating the primary inspection square in dense inspection images using OpenCV and NumPy.

## Goals

- Load an image.
- Preprocess it for dark border detection.
- Detect the thick dark border bands around the main square.
- Select the central inspection rectangle.
- Crop inside the border bands.
- Save a visual overlay and the final ROI.
- Report detection failure clearly instead of silently choosing a bad crop.

## Project structure

```text
defect_detector/
├── data/
│   ├── raw/
│   └── outputs/
├── src/
│   ├── __init__.py
│   └── roi.py
├── prototype.py
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Usage

Process a single image:

```bash
python prototype.py data/raw/sample.png --output-dir data/outputs
```

Process a directory of images:

```bash
python prototype.py data/raw/ --output-dir data/outputs
```

## Tuning parameters

The main settings live in the `DetectionConfig` dataclass in `src/roi.py`.

Key values include:

- `blur_kernel`
- `darkness_threshold`
- `minimum_border_width`
- `maximum_border_width`
- `band_merge_distance`
- `minimum_roi_fraction`
- `maximum_aspect_ratio_error`
- `interior_margin`

These are intentionally centralized to make failures easier to debug and tune.

## Output files

For each successfully processed image, the script writes:

- `{stem}_overlay.png` — overlay with selected border bands and ROI
- `{stem}_roi.png` — the final cropped interior region
- `{stem}_profiles.png` — row/column darkness profile debug plot

If detection fails, it writes:

- `{stem}_candidate_debug.png` — candidate dark bands highlighted
- `{stem}_profiles.png` — projected plots that show what the detector saw

## Notes

This prototype intentionally does not yet detect defects, scratches, cell damage, or micro-grid cell counts. It focuses only on identifying the primary large inspection square and exporting a clean ROI.
