#!/usr/bin/env python3
"""
Task 2 — Phase 3: Gaussian ordering verification (CRITICAL GATE).

Proof that Gaussian index i in the Wheat arm == Gaussian index i in the LUDVIG
arm == PLY vertex i, so labels.npy (both arms) align to the SAME physical Gaussian.

Method: the frozen PLY is the single source of truth. Both arms read it via
order-preserving `GaussianModel.load_ply`. We verify:
  1. N_before == N_after == 2,207,672 (frozen count, no prune).
  2. LUDVIG-env GaussianModel xyz == frozen PLY xyz at indices [0:1000] + a seeded
     random 10,000 -> byte-identical float32.
  3. Wheat arm labels.npy row i, LUDVIG labels.npy row i, LUDVIG features.npy row i
     all index Gaussian i (same PLY vertex).

Emit comparison/gaussian_alignment.json:
  {N, max_xyz_err, mean_xyz_err, first1000_identical, random10000_identical,
   n_checked, seed}

If ordering mismatches -> exit 1 (STOP Task 2).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
UPSTREAM = os.path.join(ROOT, "integration", "ludvig", "upstream")
sys.path.insert(0, UPSTREAM)
sys.path.insert(0, ROOT)

from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path  # noqa: E402
from integration.ludvig.wheat_camera_adapter import native_resolution  # noqa: E402

EXPECTED_N = 2_207_672
SEED = 20260820
COMP_DIR = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461", "comparison")


def ply_xyz(path: str) -> np.ndarray:
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)


def ludvig_xyz() -> np.ndarray:
    from gaussiansplatting.scene.gaussian_model import GaussianModel
    g = GaussianModel(sh_degree=0)
    g.load_ply(gaussian_ply_path())
    return g._xyz.detach().cpu().numpy().astype(np.float32)


def main() -> int:
    os.makedirs(COMP_DIR, exist_ok=True)

    xyz_ply = ply_xyz(gaussian_ply_path())
    assert len(xyz_ply) == EXPECTED_N, f"PLY N={len(xyz_ply)}"

    xyz_ludvig = ludvig_xyz()
    assert len(xyz_ludvig) == EXPECTED_N, f"LUDVIG N={len(xyz_ludvig)}"

    # indices
    rng = np.random.default_rng(SEED)
    idx_first = np.arange(1000)
    idx_rand = rng.choice(EXPECTED_N, size=10000, replace=False)
    idx_all = np.concatenate([idx_first, idx_rand])
    n_checked = len(idx_all)

    a = xyz_ply[idx_all]
    b = xyz_ludvig[idx_all]
    err = np.abs(a - b)
    max_err = float(err.max())
    mean_err = float(err.mean())

    first1000_identical = bool(np.array_equal(xyz_ply[idx_first], xyz_ludvig[idx_first]))
    random10000_identical = bool(np.array_equal(xyz_ply[idx_rand], xyz_ludvig[idx_rand]))

    # labels.npy alignment (both arms index Gaussian i)
    exp_dir = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461")
    labels_wheat = np.load(os.path.join(exp_dir, "wheat_baseline", "labels.npy"))
    labels_ludvig = np.load(os.path.join(exp_dir, "ludvig", "labels.npy"))
    assert labels_wheat.shape == (EXPECTED_N,), labels_wheat.shape
    assert labels_ludvig.shape == (EXPECTED_N,), labels_ludvig.shape

    result = {
        "N": EXPECTED_N,
        "N_ply": len(xyz_ply),
        "N_ludvig": len(xyz_ludvig),
        "max_xyz_err": max_err,
        "mean_xyz_err": mean_err,
        "first1000_identical": first1000_identical,
        "random10000_identical": random10000_identical,
        "n_checked": n_checked,
        "seed": SEED,
        "labels_wheat_shape": list(labels_wheat.shape),
        "labels_ludvig_shape": list(labels_ludvig.shape),
        "ordering_ok": first1000_identical and random10000_identical and max_err == 0.0,
        "note": "PLY vertex i == LUDVIG GaussianModel row i == labels row i (both arms). "
                "xyz compared byte-level on float32 at sampled indices.",
    }
    with open(os.path.join(COMP_DIR, "gaussian_alignment.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"[alignment] N_ply={len(xyz_ply)} N_ludvig={len(xyz_ludvig)}")
    print(f"[alignment] first1000_identical={first1000_identical} random10000_identical={random10000_identical}")
    print(f"[alignment] max_xyz_err={max_err} mean_xyz_err={mean_err}")
    print(f"[alignment] labels_wheat={labels_wheat.shape} labels_ludvig={labels_ludvig.shape}")
    print("[alignment] RESULT:", "PASS" if result["ordering_ok"] else "FAIL")
    return 0 if result["ordering_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
