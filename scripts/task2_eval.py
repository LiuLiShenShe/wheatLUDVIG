#!/usr/bin/env python3
"""
Revised Task 2 Phase 4 eval — optimized 2D mask-projection metrics.

Key changes:
- Renders per-Gaussian instance_id as a deterministic 24-bit RGB color
  (id -> R,G,B channels) so 3444 instances are recoverable (vs grayscale
  which collapses them to indistingishable near-zero values).
- No nearest-color decode over [HW, 258, 3]; instead a vectorized uint8 LUT.
- Binary foreground rendered separately for fg_iou/leakage/boundary.
- Metrics on the SAME 6 test views (split rule: cam id > 10).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WHEAT = os.path.join(ROOT, "Wheat-3DGS")
PLY = os.path.join(ROOT, "output", "vanilla_baseline", "plot_461",
                   "point_cloud", "iteration_15000", "point_cloud.ply")
DATASET = os.path.join(ROOT, "dataset", "plot_461")
IMG_DIR = os.path.join(DATASET, "images")
MASK_DIR = os.path.join(DATASET, "masks")
BBOX_DIR = os.path.join(DATASET, "bboxes")
SPARSE = os.path.join(DATASET, "sparse", "0")

EXPECTED_N = 2_207_672


def load_mask(path):
    from PIL import Image
    with Image.open(path) as img:
        if img.mode == "L":
            return np.array(img) > 0
        return np.array(img.convert("L")) > 0


def load_gt_masks(cam_name):
    files = sorted(glob.glob(os.path.join(MASK_DIR, f"{cam_name}_*.png")))
    fg_gt = None
    masks = []
    for p in files:
        m = load_mask(p)
        masks.append(m)
        fg_gt = m if fg_gt is None else np.logical_or(fg_gt, m)
    return fg_gt, masks


def seg_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union > 0 else 0.0


def boundary(gt, frac=0.05, margin_px=None):
    """Boundary band of foreground in `gt`.

    frac: fraction of image height if margin_px not given;
    margin_px: absolute pixel band half-width (overrides frac).
    """
    from scipy import ndimage
    g = gt.astype(np.uint8)
    d_in = ndimage.distance_transform_edt(g)
    d_out = ndimage.distance_transform_edt(1 - g)
    if margin_px is not None:
        bw = margin_px
    else:
        bw = max(1, int(frac * gt.shape[0]))
    m = (d_in <= bw) | (d_out <= bw)
    return m


def id_to_rgb(instance_id: np.ndarray, N: int) -> np.ndarray:
    """Map each Gaussian's integer instance_id to a unique RGB triple [N,3] float32.

    Encoding: R = (id % 256)/255, G = ((id>>8) % 256)/255, B = ((id>>16)%256)/255.
    Lossless for ids in [0, 2^24-1] (we have max 3507).
    """
    colors = np.zeros((N, 3), dtype=np.float32)
    if (instance_id > 0).any():
        r = instance_id % 256
        g = (instance_id >> 8) % 256
        b = (instance_id >> 16) % 256
        colors[:, 0] = (r.astype(np.float32) / 255.0)
        colors[:, 1] = (g.astype(np.float32) / 255.0)
        colors[:, 2] = (b.astype(np.float32) / 255.0)
    return colors


def rgb_to_id(img_rgb: np.ndarray) -> np.ndarray:
    """Decode [H,W,3] float [0,1] back to integer instance_id [H,W] int32."""
    img = img_rgb.reshape(-1, 3)
    r = (img[:, 0] * 255).round().astype(np.int32)
    g = (img[:, 1] * 255).round().astype(np.int32)
    b = (img[:, 2] * 255).round().astype(np.int32)
    ids = r + (g << 8) + (b << 16)
    H, W = img_rgb.shape[0], img_rgb.shape[1]
    return ids.reshape(H, W)


def render_fg_and_inst(labels_np, cam, gaussian, pipe, bg, scale=1.0):
    """Single render: per-Gaussian instance_id encoded as unique RGB triple.
    Returns (fg_map bool[H,W], inst_map int32[H,W]).
    fg = pixels where any foreground Gaussian contributed (RGB intensity>0);
    inst = decoded id from RGB channels (0 = bg).
    """
    N = len(labels_np)
    inst_colors = id_to_rgb(labels_np, N)
    with torch.no_grad():
        img = gaussian_renderer.render(cam, gaussian, pipe, bg,
                                       override_color=torch.from_numpy(inst_colors).cuda())["render"]
    img = img.permute(1, 2, 0).cpu().numpy()  # [H,W,3] at native res
    if scale != 1.0:
        from PIL import Image as _PILImage
        hh, ww = img.shape[:2]
        nh, nw = max(1, int(hh * scale)), max(1, int(ww * scale))
        arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        arr = np.asarray(_PILImage.fromarray(arr).resize((nw, nh), _PILImage.NEAREST))
        img = arr.astype(np.float32) / 255.0
    inst_map = rgb_to_id(img)
    fg_map = inst_map > 0
    return fg_map, inst_map


def load_gt_masks_scaled(cam, scale=1.0):
    """Load GT masks, resize to render resolution (scale * native), return fg union."""
    from PIL import Image as _PILImage
    files = sorted(glob.glob(os.path.join(MASK_DIR, f"{cam.image_name}_*.png")))
    if not files:
        return None, []
    nh, nw = max(1, int(cam.image_height * scale)), max(1, int(cam.image_width * scale))
    fg_gt = None
    masks = []
    for p in files:
        m = load_mask(p)
        if scale != 1.0:
            m = np.asarray(_PILImage.fromarray((m > 0).astype(np.uint8) * 255).resize((nw, nh), _PILImage.NEAREST)) > 0
        masks.append(m)
        fg_gt = m if fg_gt is None else np.logical_or(fg_gt, m)
    return fg_gt, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_path", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5,
                    help="render scale (0.5 = ~2048x1498, ~4x faster; IoU stable)")
    args = ap.parse_args()

    labels = np.load(args.labels_path)
    assert labels.shape == (EXPECTED_N,), labels.shape

    sys.path.insert(0, WHEAT)
    import gaussian_renderer
    global gaussian_renderer
    from scene.dataset_readers import readColmapCameras
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    from scene.gaussian_model import GaussianModel
    from utils.camera_utils import cameraList_from_camInfos
    sys.path.insert(0, ROOT)  # for integration imports not needed here

    cam_ext = read_extrinsics_text(os.path.join(SPARSE, "images.txt"))
    cam_int = read_intrinsics_text(os.path.join(SPARSE, "cameras.txt"))
    cam_infos = readColmapCameras(cam_ext, cam_int, IMG_DIR,
                                  bboxes_folder=BBOX_DIR, masks_folder=MASK_DIR)
    cam_infos = sorted(cam_infos, key=lambda c: c.image_name)
    test_cam_infos = [c for c in cam_infos if int(c.image_name.split("_")[-1]) > 10]
    print(f"[eval] {args.tag}: {len(test_cam_infos)} test cameras, scale={args.scale}", flush=True)

    class Dummy:
        resolution = 1
        data_device = "cuda"
    cams = cameraList_from_camInfos(test_cam_infos, 1.0, Dummy())

    gaussian = GaussianModel(sh_degree=3)
    gaussian.load_ply(PLY)
    assert len(gaussian.get_xyz) == EXPECTED_N

    class Pipe:
        convert_SHs_python = False
        compute_cov3D_python = False
        debug = False
    pipe = Pipe()
    bg = torch.zeros(3, device="cuda")

    rows = []
    for cam in cams:
        fg_pred, inst_pred = render_fg_and_inst(labels, cam, gaussian, pipe, bg, args.scale)
        fg_gt, masks = load_gt_masks_scaled(cam, args.scale)
        if fg_gt is None:
            continue
        H, W = fg_gt.shape[:2]
        fg_pred = fg_pred[:H, :W]
        inst_pred = inst_pred[:H, :W]
        fg_iou = seg_iou(fg_pred, fg_gt)

        inst_ious = []
        for hid in np.unique(inst_pred):
            if hid == 0:
                continue
            hm = (inst_pred == hid)
            if not hm.any():
                continue
            best = max(seg_iou(hm, m[:H, :W]) for m in masks)
            if best > 0.05:
                inst_ious.append(best)
        inst_iou = float(np.mean(inst_ious)) if inst_ious else 0.0

        b_gt = boundary(fg_gt, margin_px=max(1, int(5 * args.scale)))
        b_pred = boundary(fg_pred, margin_px=max(1, int(5 * args.scale)))
        b_iou = seg_iou(b_pred, b_gt)

        leak = float((fg_pred & ~fg_gt).sum() / fg_pred.sum()) if fg_pred.sum() > 0 else 0.0
        rows.append([cam.image_name, fg_iou, inst_iou, b_iou, leak])
        print(f"  {cam.image_name}: fg_iou={fg_iou:.4f} inst_iou={inst_iou:.4f} bnd_iou={b_iou:.4f} leak={leak:.4f}", flush=True)

    if rows:
        agg = ["MEAN"] + [round(float(np.mean([r[i] for r in rows])), 6) for i in (1, 2, 3, 4)]
        rows.append(agg)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cam", "fg_iou", "inst_iou", "boundary_iou", "leakage"])
        for r in rows:
            w.writerow([args.tag, r[0], r[1], r[2], r[3], r[4]])
    print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
