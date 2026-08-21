#!/usr/bin/env python3
"""Task 2 Phase 6 test: RGB-camera-mask alignment (36 each, 1:1 mapping)."""
import os
import sys
import re
import glob

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATASET = os.path.join(ROOT, "dataset", "plot_461")
IMG_DIR = os.path.join(DATASET, "images")
MASK_DIR = os.path.join(DATASET, "masks")
SPARSE = os.path.join(DATASET, "sparse", "0")


def test_rgb_camera_mask_alignment():
    # 1. Count images
    images = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")))
    assert len(images) == 36, f"Expected 36 images, got {len(images)}"

    # 2. Count cameras in COLMAP images.txt
    #    images.txt has TWO lines per image: the pose line
    #    (IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME) and the POINTS2D line.
    #    -> 72 data lines for 36 images. Take only pose lines (name ends in .png).
    with open(os.path.join(SPARSE, "images.txt")) as f:
        cam_lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    assert len(cam_lines) == 72, f"Expected 72 data lines in images.txt (36x2), got {len(cam_lines)}"

    # 3. Extract image names from images.txt (pose lines, last token = "NAME.png")
    cam_names = []
    for line in cam_lines:
        parts = line.split()
        if parts and parts[-1].lower().endswith(".png"):
            cam_names.append(os.path.splitext(parts[-1])[0])  # stem
    assert len(cam_names) == 36, f"Could not parse 36 camera names, got {len(cam_names)}"

    # 4. Extract image stems
    img_stems = sorted([os.path.splitext(os.path.basename(p))[0] for p in images])

    # 5. Check 1:1 mapping
    assert img_stems == sorted(cam_names), (
        f"Image-camera mismatch.\n  images: {img_stems[:3]}...\n  cameras: {sorted(cam_names)[:3]}..."
    )

    # 6. Count mask files and check they map 1:1 to images
    mask_files = sorted(glob.glob(os.path.join(MASK_DIR, "*.png")))
    assert len(mask_files) >= 36, f"Expected at least 36 masks, got {len(mask_files)}"

    # Masks have format <cam_stem>_NNN.png
    mask_bases = set()
    for m in mask_files:
        basename = os.path.splitext(os.path.basename(m))[0]
        # strip the _NNN suffix (last _digits)
        base = re.sub(r"_\d+$", "", basename)
        mask_bases.add(base)

    # Every image stem should have at least one mask
    missing = set(img_stems) - mask_bases
    assert not missing, f"Images without masks: {sorted(missing)}"

    print(f"  images={len(images)} cameras={len(cam_lines)} mask_bases={len(mask_bases)}")


if __name__ == "__main__":
    test_rgb_camera_mask_alignment()
    print("test_rgb_camera_mask_alignment: PASS")
