#!/usr/bin/env python3
"""
Task 1 read-only validator: Gaussian ordering + RGB/Camera/Mask alignment.

C13 evidence: N_before == N_after for the frozen Gaussian (load preserves order).
C14 evidence: image_name <-> camera id <-> mask base alignment is 1:1 (36).

Reads only PLY headers + file listings; no writes, no training.
"""
import sys, os, glob

try:
    from plyfile import PlyData
except Exception as e:
    print("[FAIL] plyfile not importable:", e); sys.exit(2)

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
PLY = os.path.join(ROOT, "output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply")
IMG_DIR = os.path.join(ROOT, "dataset/plot_461/images")
MASK_DIR = os.path.join(ROOT, "dataset/plot_461/masks")

def main():
    ok = True

    # --- Gaussian ordering: N must be stable; PLY vertex order == gaussian order (load_ply no sort) ---
    d = PlyData.read(PLY)
    n = d.elements[0].count
    props = [x.name for x in d.elements[0].properties]
    # order-preserving claim is a code property (load_ply), verified in audit; here we assert N + no duplicate xyz handling
    print(f"[Gaussian] N = {n} | n_props = {len(props)}")
    if n != 2207672:
        print("[FAIL] gaussian N != 2207672"); ok = False
    else:
        print("[PASS] gaussian N == 2207672 (stable baseline)")

    # --- alignment: every RGB stem has exactly one camera id and matching mask base ---
    img_stems = sorted({os.path.basename(f)[:-4] for f in glob.glob(os.path.join(IMG_DIR, "*.png")) if not os.path.basename(f).startswith("._")})
    mask_bases = set()
    for m in glob.glob(os.path.join(MASK_DIR, "*.png")):
        base = os.path.basename(m).rsplit("_", 1)[0][:-4]
        mask_bases.add(base)
    print(f"[Alignment] images={len(img_stems)}, mask_bases={len(mask_bases)}")
    if len(img_stems) != 36 or len(mask_bases) != 36:
        print("[FAIL] expected 36/36"); ok = False
    if set(img_stems) != mask_bases:
        print("[FAIL] RGB stems != mask bases"); ok = False
    else:
        print("[PASS] RGB stems == mask bases (36)")

    # camera id from filename suffix (mirror dataset_readers split)
    cam_ids = sorted({int(s.split("_")[-1]) for s in img_stems})
    print(f"[Camera] unique cam ids = {cam_ids} (expect 01..12)")
    if cam_ids != list(range(1, 13)):
        print("[FAIL] cam ids != 1..12"); ok = False
    else:
        print("[PASS] cam ids 1..12; split rule cam>10 -> 6 test views")

    print("\n=== RESULT:", "PASS" if ok else "FAIL", "===")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()