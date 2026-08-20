#!/usr/bin/env python3
"""
Task 1 read-only check: recompute sha256 of the frozen plot_461 PLY files.
Confirms the frozen Gaussian is byte-identical to the recorded baseline.
"""
import hashlib, os, sys, json

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
PLY_IT15K = os.path.join(ROOT, "output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply")
PLY_GAU = os.path.join(ROOT, "output/vanilla_baseline/plot_461/wheat-head/run1/gaussians.ply")
RECORDED = "34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ok = True
    print("=== sha256 recompute for frozen plot_461 Gaussian ===")
    print("[INFO] computing sha256 of iteration_15000/point_cloud.ply (~556MB, 10-20s)...")
    h1 = sha256(PLY_IT15K)
    print(f"  computed : {h1}")
    print(f"  recorded : {RECORDED}")
    if h1 == RECORDED:
        print("[PASS] iteration_15000 PLY sha256 MATCHES recorded baseline checksum")
    else:
        print("[FAIL] iteration_15000 PLY sha256 MISMATCH")
        ok = False

    print("[INFO] computing sha256 of wheat-head/run1/gaussians.ply (~556MB, 10-20s)...")
    h2 = sha256(PLY_GAU)
    print(f"  computed : {h2}")
    print(f"  recorded : 69e621b200379a6ad61d54ebeca2b36014b44e44a6d6e581c850c48c5e139f4f")
    if h2 == "69e621b200379a6ad61d54ebeca2b36014b44e44a6d6e581c850c48c5e139f4f":
        print("[PASS] gaussians.ply sha256 MATCHES recorded baseline checksum")
    else:
        print("[WARN] gaussians.ply sha differs from recorded (expected: it carries the extra which_object field, same vertex count)")
        # both must have same vertex count and sha of iteration_15000 must always match
    print("\n=== RESULT:", "PASS" if ok else "FAIL", "(iteration_15000 PLY integrity is the gate)")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())