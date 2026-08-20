#!/usr/bin/env python3
"""
Task 1 read-only check: RGB <-> camera <-> mask alignment for plot_461.
Verifies that mask base names, RGB stems, COLMAP images.txt names, and Camera
train/test assignment all map 1:1 (36 images). Also exposes ordering risks.
Reads only text/glob; no writes, no training.
"""
import sys, os, glob

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
IMG_DIR = os.path.join(ROOT, "dataset/plot_461/images")
MASK_DIR = os.path.join(ROOT, "dataset/plot_461/masks")
BBOX_DIR = os.path.join(ROOT, "dataset/plot_461/bboxes")
COLMAP_IMG = os.path.join(ROOT, "dataset/plot_461/sparse/0/images.txt")

def image_stems(dirpath, ext=".png"):
    return {os.path.basename(f)[: -len(ext)] for f in glob.glob(os.path.join(dirpath, "*" + ext))
            if not os.path.basename(f).startswith("._")}

def read_colmap_image_names(path):
    names = []
    with open(path) as f:
        lines = f.readlines()
    in_meta = True
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if in_meta:
            if ln.startswith(("Number",)):
                in_meta = False
                continue
            in_meta = False  # first non-comment non-number line is an image entry
        # image entries are 2-line pairs: first line is pose, second is points2D
        # The pose line format: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        parts = ln.split()
        if len(parts) == 10 and parts[0].isdigit():
            names.append(parts[9])
    return names

def main():
    ok = True
    img_stems = image_stems(IMG_DIR)
    # mask file format: <image_stem>_NNN.png  (NNN = 3-digit instance id)
    # base = image stem: strip extension, then the _NNN instance suffix
    mask_stems = {os.path.basename(f)[:-4].rsplit("_", 1)[0]
                  for f in glob.glob(os.path.join(MASK_DIR, "*.png"))}
    bbox_stems = image_stems(BBOX_DIR, ".pt")
    colmap_names = set(read_colmap_image_names(COLMAP_IMG))
    colmap_names = {n[:-4] if n.endswith(".png") else n for n in colmap_names}

    print(f"RGB stems          : {len(img_stems)}")
    print(f"mask bases         : {len(mask_stems)}")
    print(f"bbox stems         : {len(bbox_stems)}")
    print(f"COLMAP image names : {len(colmap_names)}")

    if len(img_stems) != 36: print(f"[FAIL] expected 36 RGB stems, got {len(img_stems)}"); ok=False
    if len(mask_stems) != 36: print(f"[FAIL] expected 36 mask bases, got {len(mask_stems)}"); ok=False
    if len(bbox_stems) != 36: print(f"[FAIL] expected 36 bbox stems, got {len(bbox_stems)}"); ok=False
    if len(colmap_names) != 36: print(f"[FAIL] expected 36 COLMAP names, got {len(colmap_names)}"); ok=False

    checks = [
        ("RGB==mask", img_stems, mask_stems),
        ("RGB==bbox", img_stems, bbox_stems),
        ("RGB==colmap", img_stems, colmap_names),
    ]
    for label, a, b in checks:
        diff = a ^ b
        if diff:
            print(f"[FAIL] {label} mismatch: {sorted(diff)[:8]}")
            ok = False
        else:
            print(f"[PASS] {label} identical (36)")

    # camera id / train-test split rule check (mirror dataset_readers.py:181-193)
    train, test = [], []
    for s in sorted(img_stems):
        cam = int(s.split("_")[-1])
        if cam > 10: test.append(s)
        else: train.append(s)
    print(f"[INFO] train cams (cam<=10) = {len(train)}, test cams (cam>10) = {len(test)}")
    if len(train) != 30 or len(test) != 6:
        print(f"[FAIL] expected 30 train / 6 test, got {len(train)}/{len(test)}")
        ok = False
    else:
        print("[PASS] train/test split matches baseline (30/6)")

    # ordering risk: os.listdir vs sorted differ? (LUDVIG & Wheat both sort by image_name)
    unsorted = os.listdir(IMG_DIR)
    print(f"[INFO] os.listdir order == sorted-by-name order? {unsorted[:5] == sorted(unsorted)[:5]}")
    # NOTE: both Wheat and LUDVIG sort by image_name, so this risk is mitigated; documented.

    print("\n=== RESULT:", "PASS" if ok else "FAIL", "===")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()