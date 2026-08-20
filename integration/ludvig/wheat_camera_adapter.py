"""
Task 1 adapter skeleton: Wheat -> LUDVIG camera view.

LUDVIG consumes cameras via `gaussiansplatting.scene.camera_scene.CamScene`
(readColmapCameras_hw) which requires a COLMAP `sparse/` dir, OR via a list of
`Simple_Camera` objects passed to a predictor dataset.

The frozen Wheat plot_461 already IS a COLMAP scene (`dataset/plot_461/sparse/0`),
with the same R/T convention LUDVIG expects:
    R = transpose(qvec2rotmat(qvec));  T = tvec   (world->camera)
Therefore the camera adapter is minimal: point LUDVIG at the Wheat COLMAP dir and
pick `--height/--width` to match native (4095x2996) or a fixed resolution.

NOT IMPLEMENTED: no COLMAP edits, no camera re-derivation. Skeleton only.
"""
from __future__ import annotations

import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WHEAT_COLMAP_DIR = os.path.join(ROOT, "dataset", "plot_461")
WHEAT_COLMAP_SPARSE = os.path.join(WHEAT_COLMAP_DIR, "sparse", "0")
WHEAT_COLMAP_IMAGES = os.path.join(WHEAT_COLMAP_DIR, "images")

NATIVE_HEIGHT = 2996
NATIVE_WIDTH = 4095


def colmap_dir() -> str:
    """Absolute path to the Wheat plot_461 COLMAP scene dir (has sparse/0 and images/)."""
    return WHEAT_COLMAP_DIR


def native_resolution() -> tuple[int, int]:
    """(height, width) of the frozen Wheat RGB images."""
    return NATIVE_HEIGHT, NATIVE_WIDTH


def camera_cli_kwargs() -> dict:
    """Recommended `--height/--width` for `ludvig_uplift.py` to preserve full res."""
    return {"--height": NATIVE_HEIGHT, "--width": NATIVE_WIDTH}


def build_simple_cameras(ludvig_camera_cls, h=NATIVE_HEIGHT, w=NATIVE_WIDTH):
    """
    (Task 2) Build a list of LUDVIG `Simple_Camera` from Wheat COLMAP.

    Args:
        ludvig_camera_cls: `integration.ludvig.upstream.gaussiansplatting.scene.cameras.Simple_Camera`
        h, w: target height/width for the Simple_Camera (default native).

    Returns:
        list of Simple_Camera, ORDERED by image_name (same as LUDVIG/Wheat sort).
        Skeleton: reads Wheat `dataset/plot_461/sparse/0/images.txt` for R/T/qvec per image.
    """
    raise NotImplementedError("Task 2: implement COLMAP images.txt -> Simple_Camera builder")
