"""
Task 1 adapter skeleton: Wheat YOLO-SAM masks -> LUDVIG mask/feature input.

The frozen plot_461 masks live at `dataset/plot_461/masks/<img>_NNN.png`
(3,507 instance masks, 4095x2996, L-mode, {0,255}) and bboxes at
`dataset/plot_461/bboxes/<img>.pt`.

LUDVIG's default uplift path is mask-FREE (DINOv2/CLIP features). If a Task-2
experiment wants to use the SAME YOLO-SAM masks as 2D inputs to a LUDVIG
SAM/feature pipeline, this adapter maps each mask to its source camera in the
LUDVIG camera order (sorted by image_name), preserving instance ids + resolution,
WITHOUT regenerating any mask.

NOT IMPLEMENTED: no SAM/YOLO re-run, no mask rewrite. Skeleton only.
"""
from __future__ import annotations

import glob
import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MASK_DIR = os.path.join(ROOT, "dataset", "plot_461", "masks")
BBOX_DIR = os.path.join(ROOT, "dataset", "plot_461", "bboxes")


def masks_for_image(image_stem: str) -> list[str]:
    """All frozen SAM mask paths for one source image (sorted), e.g. <img>_NNN.png."""
    return sorted(glob.glob(os.path.join(MASK_DIR, f"{image_stem}_*.png")))


def all_mask_paths() -> list[str]:
    """All 3,507 frozen SAM mask paths (sorted)."""
    return sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))


def bbox_path(image_stem: str) -> str:
    """YOLO bbox .pt path for one source image."""
    return os.path.join(BBOX_DIR, f"{image_stem}.pt")


def per_camera_mask_map(sorted_image_stems):
    """
    (Task 2) Map sorted image stems (the LUDVIG camera order) -> list of mask paths
    preserving instance ids and resolution. No regeneration.
    """
    return {stem: masks_for_image(stem) for stem in sorted_image_stems}


# Supported CUDA apply_weights channel counts (must match apply_weights.cu dispatch).
SUPPORTED_CHANNELS = (1, 2, 3, 10, 20, 30, 40, 50, 100, 200, 256, 512)
BATCH_CHANNELS = 100  # zero-padded batch channel count (>= max masks-per-camera=207; nearest supported >= 207)


def batch_mask_channel_count(mask_counts):
    """Return the smallest supported channel count >= max(mask_counts)."""
    m = max(mask_counts)
    for c in SUPPORTED_CHANNELS:
        if c >= m:
            return c
    raise ValueError(f"max masks {m} exceeds max supported channels 512")
