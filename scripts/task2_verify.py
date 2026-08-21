#!/usr/bin/env python3
"""
Task 2 — Phase 6 rollup: run all tests/task2/ in one shot.

Exit 0 only if every test passes. Prints a one-line summary per test.

Usage:
    conda run -n ludvig python scripts/task2_verify.py
"""
from __future__ import annotations

import subprocess
import sys

tests = [
    "tests/task2/test_frozen_sha.py",
    "tests/task2/test_gaussian_count.py",
    "tests/task2/test_rgb_camera_mask_alignment.py",
    "tests/task2/test_gaussian_ordering.py",
    "tests/task2/test_output_shapes.py",
]


def main() -> int:
    all_ok = True
    for t in tests:
        print(f"=== {t} ===")
        rc = subprocess.call([sys.executable, t])
        if rc != 0:
            print(f"  FAIL ({rc})")
            all_ok = False
        else:
            print(f"  ok")
    if all_ok:
        print("\nALL TESTS PASS")
        return 0
    print("\nSOME TESTS FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())