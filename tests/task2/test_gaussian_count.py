#!/usr/bin/env python3
"""Task 2 Phase 6 test: Gaussian count = 2,207,672 in both Wheat and LUDVIG stacks."""
import os
import sys
import subprocess

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "integration", "ludvig", "upstream"))

from plyfile import PlyData
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path, FROZEN_SHA256

EXPECTED_N = 2_207_672


def test_gaussian_count_ply():
    v = PlyData.read(gaussian_ply_path())["vertex"]
    assert len(v) == EXPECTED_N, f"PLY N={len(v)}"


def test_gaussian_count_outputs():
    """Both arms' labels.npy / features.npy must have N rows."""
    exp = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461")
    import numpy as np

    wheat = np.load(os.path.join(exp, "wheat_baseline", "labels.npy"))
    assert wheat.shape == (EXPECTED_N,), f"wheat labels.npy shape {wheat.shape}"
    assert wheat.dtype.name == "int64", f"wheat dtype {wheat.dtype}"

    ludvig_labels = np.load(os.path.join(exp, "ludvig", "labels.npy"))
    assert ludvig_labels.shape == (EXPECTED_N,), f"ludvig labels.npy {ludvig_labels.shape}"
    assert ludvig_labels.dtype.name == "int64", ludvig_labels.dtype

    ludvig_features = np.load(os.path.join(exp, "ludvig", "features.npy"))
    assert ludvig_features.shape == (EXPECTED_N, 1), f"ludvig features.npy {ludvig_features.shape}"
    assert ludvig_features.dtype.name == "float32", ludvig_features.dtype


if __name__ == "__main__":
    test_gaussian_count_ply()
    print("test_gaussian_count_ply: PASS")
    try:
        test_gaussian_count_outputs()
        print("test_gaussian_count_outputs: PASS")
    except FileNotFoundError:
        print("test_gaussian_count_outputs: SKIP (B not run yet)")
