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

    Reads `dataset/plot_461/sparse/0/images.txt` + `cameras.txt` via LUDVIG's own
    `gaussiansplatting.scene.colmap_loader` (same R/T convention Wheat uses:
        R = transpose(qvec2rotmat(qvec));  T = tvec  (world->camera)
    FOV at native resolution matches Wheat's recorded FovX 0.3989 / FovY 0.2936.

    Args:
        ludvig_camera_cls: `integration.ludvig.upstream.gaussiansplatting.scene.cameras.Simple_Camera`
        h, w: target height/width for the Simple_Camera (default native 2996x4095).

    Returns:
        list of Simple_Camera, ORDERED by image_name (same as LUDVIG/Wheat sort).
    """
    import numpy as np
    from gaussiansplatting.scene.colmap_loader import (
        qvec2rotmat,
        read_extrinsics_text,
        read_intrinsics_text,
    )
    from gaussiansplatting.utils.graphics_utils import focal2fov

    intr = read_intrinsics_text(os.path.join(WHEAT_COLMAP_SPARSE, "cameras.txt"))
    extr = read_extrinsics_text(os.path.join(WHEAT_COLMAP_SPARSE, "images.txt"))

    # PINHOLE: params = [fx, fy, cx, cy]
    cam0 = list(intr.values())[0]
    assert cam0.model == "PINHOLE", f"expected PINHOLE, got {cam0.model}"
    fx, fy = cam0.params[0], cam0.params[1]
    FovX = focal2fov(fx, w)
    FovY = focal2fov(fy, h)

    # order by image_name (same as Wheat/LUDVIG sort)
    ordered = sorted(extr.values(), key=lambda e: e.name)
    assert len(ordered) == 36, f"expected 36 cameras, got {len(ordered)}"

    cameras = []
    for idx, e in enumerate(ordered):
        R = np.transpose(qvec2rotmat(e.qvec))
        T = np.array(e.tvec)
        qvec = np.array(e.qvec)
        image_name = os.path.basename(e.name).split(".")[0]
        cameras.append(
            ludvig_camera_cls(
                colmap_id=e.id,
                R=R,
                T=T,
                FoVx=FovX,
                FoVy=FovY,
                h=h,
                w=w,
                image_name=image_name,
                uid=idx,
                trans=np.zeros(3),
                scale=1.0,
                data_device="cuda",
                qvec=qvec,
            )
        )
    return cameras
