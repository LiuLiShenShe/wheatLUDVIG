"""
Task 1 adapter skeleton: Wheat -> LUDVIG Gaussian view.

Design intent (Task 2):
  The frozen Wheat PLY `output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply`
  is already graphdeco-format. LUDVIG's `GaussianModel.load_ply` (in
  integration/ludvig/upstream/gaussiansplatting/scene/gaussian_model.py:337) reads it
  directly, order-preserving (gaussian i == PLY vertex i), sets active_sh_degree=max_sh_degree.

  Therefore NO PLY rewrite is needed; this adapter is a thin zero-copy view so a
  Task-2 experiment can reference "the frozen Gaussian" without touching the bytes.

NOT IMPLEMENTED: no lifting, no feature generation, no pruning. Skeleton only.
"""
from __future__ import annotations

import os

WHEAT_FROZEN_PLY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "output", "vanilla_baseline", "plot_461",
    "point_cloud", "iteration_15000", "point_cloud.ply",
)
FROZEN_SHA256 = "34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9"


def gaussian_ply_path() -> str:
    """Absolute path to the frozen plot_461 Gaussian PLY."""
    return os.path.normpath(WHEAT_FROZEN_PLY)


def load_into_ludvig(gaussian_model, ply_path: str | None = None):
    """
    Load the frozen Wheat PLY into a LUDVIG `GaussianModel`.

    Args:
        gaussian_model: instance of `integration.ludvig.upstream.gaussiansplatting.scene.gaussian_model.GaussianModel`
        ply_path: optional override; defaults to the frozen plot_461 PLY.

    Returns:
        the same gaussian_model with `_xyz/_features_dc/_features_rest/_opacity/_scaling/_rotation`
        populated, ORDER-PRESERVING (row i == PLY vertex i).
    """
    ply = ply_path or gaussian_ply_path()
    gaussian_model.load_ply(ply)  # zero-copy parse; no rewrite, no sort
    return gaussian_model
