#!/usr/bin/env python3
"""
Task 1 read-only check: RGB vs Mask resolution + mask value stats + mask↔image base alignment.
Reads only image/mask metadata (PIL) - no writes, no training.
"""
import sys, os, glob
from collections import Counter

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
IMG_DIR = os.path.join(ROOT, "dataset/plot_461/images")
MASK_DIR = os.path.join(ROOT, "dataset/plot_461/masks")
EXPECT_H, EXPECT_W = 2996, 4095

try:
    from PIL import Image
except Exception as e:
    print("[FAIL] PIL not importable:", e); sys.exit(2)

def main():
    ok = True
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    masks = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))
    # exclude AppleDouble spam
    imgs = [i for i in imgs if not os.path.basename(i).startswith("._")]
    print(f"images: {len(imgs)} (excluding AppleDouble), masks: {len(masks)}")

    if not imgs:
        print("[FAIL] no images found"); return 1
    if not masks:
        print("[FAIL] no masks found"); return 1

    # RGB resolution (sample up to 3)
    img_sizes = set()
    for i in imgs[:3]:
        with Image.open(i) as im:
            img_sizes.add(im.size)
            if im.mode != "RGB":
                print(f"[WARN] image {os.path.basename(i)} mode {im.mode} not RGB"); ok = False
    print(f"RGB sizes (sampled 3) = {img_sizes}")
    if (EXPECT_W, EXPECT_H) not in img_sizes:
        print(f"[FAIL] expected RGB {EXPECT_W}x{EXPECT_H}, got {img_sizes}"); ok = False

    # mask resolution + mode (sample 40) + binary value stats (full scan of 3 masks)
    mask_sizes = set()
    mask_modes = set()
    full_mask_values = set()
    for i in masks[:40]:
        with Image.open(i) as im:
            mask_sizes.add(im.size)
            mask_modes.add(im.mode)
    # full-mask unique values on a few masks (wheat heads are sparse, so pixel
    # sampling can miss the 255 class entirely; a full scan confirms {0,255})
    try:
        import numpy as np
        for i in masks[:3]:
            with Image.open(i) as im:
                arr = np.asarray(im)
            full_mask_values.update(np.unique(arr).tolist())
        print(f"mask full unique values (3 masks) = {sorted(full_mask_values)}")
    except Exception as e:
        print(f"[WARN] numpy full-mask scan failed: {e}")
    print(f"mask sizes(sampled 40) = {mask_sizes}, modes = {mask_modes}")
    if (EXPECT_W, EXPECT_H) not in mask_sizes:
        print(f"[FAIL] expected mask {EXPECT_W}x{EXPECT_H}, got {mask_sizes}"); ok = False
    if mask_modes != {"L"}:
        print(f"[WARN] mask modes {mask_modes} != {{'L'}}"); ok = False
    # resolution match RGB vs Mask
    if (EXPECT_W, EXPECT_H) in img_sizes and (EXPECT_W, EXPECT_H) in mask_sizes:
        print("[PASS] RGB and Mask resolution MATCH (4095x2996)")
    else:
        print("[FAIL] RGB vs Mask resolution mismatch"); ok = False

    # Alignment: mask base names == image stems (36)
    img_stems = {os.path.basename(i)[:-4] for i in imgs}
    mask_bases = set()
    for m in masks:
        base = os.path.basename(m)[:-4]
        # strip trailing _NNN
        base = base.rsplit("_", 1)[0]
        mask_bases.add(base)
    missing = img_stems - mask_bases
    extra = mask_bases - img_stems
    print(f"image stems = {len(img_stems)}, mask bases = {len(mask_bases)}")
    print(f"  mask bases missing from images = {missing}")
    print(f"  mask bases not matching an image = {extra}")
    if not missing and not extra and len(img_stems) == 36:
        print("[PASS] mask bases <-> RGB stems align 1:1 (36)")
    else:
        print("[FAIL] mask<->RGB alignment")
        ok = False

    print("\n=== RESULT:", "PASS" if ok else "FAIL", "===")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()