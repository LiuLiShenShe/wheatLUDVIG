#!/usr/bin/env python3
"""
Task 1 read-only check: Gaussian count.
Asserts the frozen PLY loads to 2,207,672 gaussians (via PLY header; no full load).
"""
import sys

try:
    from plyfile import PlyData
except Exception as e:
    print("[FAIL] plyfile not importable:", e); sys.exit(2)

PLY = "/data/fj/wheat3dgs结合LUDVIG/output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply"
EXPECT = 2207672

def main():
    d = PlyData.read(PLY)
    n = d.elements[0].count
    print(f"gaussian count = {n} (expect {EXPECT})")
    if n == EXPECT:
        print("[PASS] gaussian count matches baseline")
        return 0
    print("[FAIL] gaussian count MISMATCH")
    return 1

if __name__ == "__main__":
    sys.exit(main())