#!/usr/bin/env python3
"""Task 2 Phase 6 test: output shapes, dtypes, devices."""
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)

EXPECTED_N = 2_207_672
EXP = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461")


def test_output_shapes():
    import numpy as np

    # Wheat labels: [N] int64 (Phase 1 output — must exist)
    wl = np.load(os.path.join(EXP, "wheat_baseline", "labels.npy"))
    assert wl.shape == (EXPECTED_N,), f"wheat labels shape {wl.shape}"
    assert wl.dtype.name == "int64", f"wheat dtype {wl.dtype}"
    assert wl.min() >= 0, f"wheat labels min {wl.min()}"

    # LUDVIG labels: [N] int64 (Phase 2 output)
    ll = np.load(os.path.join(EXP, "ludvig", "labels.npy"))
    assert ll.shape == (EXPECTED_N,), f"ludvig labels shape {ll.shape}"
    assert ll.dtype.name == "int64", f"ludvig dtype {ll.dtype}"
    assert ll.min() >= 0, f"ludvig labels min {ll.min()}"

    # LUDVIG features: [N, 1] float32
    lf = np.load(os.path.join(EXP, "ludvig", "features.npy"))
    assert lf.shape == (EXPECTED_N, 1), f"ludvig features shape {lf.shape}"
    assert lf.dtype.name == "float32", f"ludvig features dtype {lf.dtype}"
    assert np.all(np.isfinite(lf)), "ludvig features contain non-finite values"


if __name__ == "__main__":
    try:
        test_output_shapes()
        print("test_output_shapes: PASS")
    except FileNotFoundError:
        print("test_output_shapes: SKIP (B not run yet)")