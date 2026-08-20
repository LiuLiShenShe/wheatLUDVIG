#!/usr/bin/env python3
"""
Task 1 read-only check: Gaussian metadata from PLY header.
Asserts: vertex count = 2,207,672; properties count = 63; contains `which_object`.
Uses plyfile (header parse is lazy/fast; reads only headers, not the binary body).
"""
import sys, glob

try:
    from plyfile import PlyData
except Exception as e:
    print("[FAIL] plyfile not importable:", e)
    sys.exit(2)

PLIES = {
    # FROZEN baseline output is ONLY iteration_15000 (official checkpoint).
    "iteration_15000": "/data/fj/wheat3dgs结合LUDVIG/output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply",
    # gaussians.ply = same cloud + which_object label field (segmentation output).
    "gaussians.ply":   "/data/fj/wheat3dgs结合LUDVIG/output/vanilla_baseline/plot_461/wheat-head/run1/gaussians.ply",
}
EXPECTED_N = 2207672
EXPECTED_PROPS = 63

def main():
    ok = True
    for tag, p in PLIES.items():
        try:
            d = PlyData.read(p)  # header only
            e = d.elements[0]
            props = [x.name for x in e.properties]
            cnt = e.count
            has_wo = "which_object" in props
            print(f"[{tag}] path={p}")
            print(f"    vertex_count = {cnt} (expect {EXPECTED_N})")
            print(f"    n_properties = {len(props)} (expect {EXPECTED_PROPS})")
            print(f"    has which_object = {has_wo}")
            print(f"    last 6 props = {props[-6:]}")
            if cnt == EXPECTED_N and len(props) == EXPECTED_PROPS and has_wo:
                print(f"    [PASS]")
            else:
                print(f"    [FAIL]")
                ok = False
        except Exception as ex:
            print(f"[{tag}] [ERROR] {ex}")
            ok = False
    print("\n=== RESULT:", "PASS" if ok else "FAIL", "===")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()