#!/usr/bin/env python3
"""
Task 1 read-only check: baseline manifest consistency vs on-disk reality.
No writes, no training, no rendering. Reads manifests + a few PLY headers.
"""
import json, os, sys, hashlib

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
EXP = os.path.join(ROOT, "experiments/task1_baseline_freeze")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ok = True
    with open(os.path.join(EXP, "baseline_manifest.json")) as f:
        m = json.load(f)

    # numeric asset checks
    n_imgs = len(os.listdir(m["images"]))  # includes AppleDouble ._ files — count real PNGs
    import glob
    real_imgs = glob.glob(os.path.join(m["images"], "*.png"))
    if len(real_imgs) != m["image_count"]:
        print(f"[FAIL] image_count: manifest {m['image_count']}, on-disk real PNGs {len(real_imgs)}")
        ok = False
    else:
        print(f"[PASS] image_count {len(real_imgs)}")

    masks = glob.glob(os.path.join(m["sam_masks"], "*.png"))
    if len(masks) != m["sam_mask_count"]:
        print(f"[FAIL] sam_mask_count: manifest {m['sam_mask_count']}, on-disk {len(masks)}")
        ok = False
    else:
        print(f"[PASS] sam_mask_count {len(masks)}")

    bboxes = glob.glob(os.path.join(m["yolo_bbox"], "*.pt"))
    if len(bboxes) != m["yolo_bbox_count"]:
        print(f"[FAIL] yolo_bbox_count: manifest {m['yolo_bbox_count']}, on-disk {len(bboxes)}")
        ok = False
    else:
        print(f"[PASS] yolo_bbox_count {len(bboxes)}")

    # PLY existence + size + sha (sha256 of 556MB ~ takes 10-20s)
    ply = m["gaussian_ply"]
    if not os.path.exists(ply):
        print(f"[FAIL] frozen PLY missing: {ply}")
        return 1
    sz = os.path.getsize(ply)
    if sz != m["ply_size_bytes"]:
        print(f"[FAIL] ply_size_bytes: manifest {m['ply_size_bytes']}, on-disk {sz}")
        ok = False
    else:
        print(f"[PASS] ply_size_bytes {sz}")
    print("[INFO] computing sha256 of frozen PLY (10-20s)...")
    h = sha256(ply)
    if h != m["sha256"]:
        print(f"[FAIL] sha256 mismatch: manifest {m['sha256']}, computed {h}")
        ok = False
    else:
        print(f"[PASS] sha256 {h}")

    # struct check: camel: checkpoint exists
    ckpt = m["gaussian_checkpoint"]
    if os.path.exists(ckpt):
        print(f"[PASS] checkpoint exists {os.path.getsize(ckpt)} B")
    else:
        print(f"[WARN] checkpoint not found: {ckpt}")

    print("\n=== RESULT:", "PASS" if ok else "FAIL", "===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())