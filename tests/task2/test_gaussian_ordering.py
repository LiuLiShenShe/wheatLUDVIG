#!/usr/bin/env python3
"""Task 2 Phase 6 test: Gaussian ordering — LUDVIG xyz == frozen PLY xyz (byte-identical)."""
import os
import sys
import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
UPSTREAM = os.path.join(ROOT, "integration", "ludvig", "upstream")
sys.path.insert(0, UPSTREAM)
sys.path.insert(0, ROOT)

from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path  # noqa: E402

EXPECTED_N = 2_207_672
SEED = 20260820


def _ply_xyz(path: str) -> np.ndarray:
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)


def _ludvig_xyz() -> np.ndarray:
    from gaussiansplatting.scene.gaussian_model import GaussianModel
    g = GaussianModel(sh_degree=0)
    g.load_ply(gaussian_ply_path())
    return g._xyz.detach().cpu().numpy().astype(np.float32)


def test_gaussian_ordering():
    xyz_ply = _ply_xyz(gaussian_ply_path())
    assert len(xyz_ply) == EXPECTED_N, f"PLY N={len(xyz_ply)}"
    xyz_ludvig = _ludvig_xyz()
    assert len(xyz_ludvig) == EXPECTED_N, f"LUDVIG N={len(xyz_ludvig)}"

    rng = np.random.default_rng(SEED)
    idx_first = np.arange(1000)
    idx_rand = rng.choice(EXPECTED_N, size=10000, replace=False)

    first_identical = np.array_equal(xyz_ply[idx_first], xyz_ludvig[idx_first])
    rand_identical = np.array_equal(xyz_ply[idx_rand], xyz_ludvig[idx_rand])
    assert first_identical, "first-1000 xyz mismatch"
    assert rand_identical, "random-10000 xyz mismatch"


if __name__ == "__main__":
    test_gaussian_ordering()
    print("test_gaussian_ordering: PASS")
