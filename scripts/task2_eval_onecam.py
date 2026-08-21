#!/usr/bin/env python3
"""
Task 2 Phase 4 eval — SINGLE-CAMERA variant for parallel / resumable execution.

Usage:
  python task2_eval_onecam.py --labels_path <labels.npy> --tag <wheat|ludvig> \
      --cam <image_name> --out <row.csv> --scale 0.25

Writes a one-row (plus MEAN=row if single) CSV: method,cam,fg_iou,inst_iou,boundary_iou,leakage
so partial results can be concatenated and aggregated externally.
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


def id_to_rgb(instance_id: np.ndarray, N: int) -> np.ndarray:
    colors = np.zeros((N, 3), dtype=np.float32)
    if (instance_id > 0).any():
        r = instance_id % 256
        g = (instance_id >> 8) % 256
        b = (instance_id >> 16) % 256
        colors[:, 0] = r.astype(np.float32) / 255.0
        colors[:, 1] = g.astype(np.float32) / 255.0
        colors[:, 2] = b.astype(np.float32) / 255.0
    return colors


def rgb_to_id(img_rgb: np.ndarray) -> np.ndarray:
    img = img_rgb.reshape(-1, 3)
    r = (img[:, 0] * 255).round().astype(np.int32)
    g = (img[:, 1] * 255).round().astype(np.int32)
    b = (img[:, 2] * 255).round().astype(np.int32)
    ids = r + (g << 8) + (b << 16)
    H, W = img_rgb.shape[0], img_rgb.shape[1]
    return ids.reshape(H, W)


def render_fg_and_inst(labels_np, cam, gaussian, pipe, bg, scale=1.0):
    N = len(labels_np)
    inst_colors = id_to_rgb(labels_np, N)
    with torch.no_grad():
        img = gaussian_renderer.render(cam, gaussian, pipe, bg,
                                       override_color=torch.from_numpy(inst_colors).cuda())["render"]
    img = img.permute(1, 2, 0).cpu().numpy()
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


def seg_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / union) if union > 0 else 0.0


def boundary(gt, margin_px):
    from scipy import ndimage
    g = gt.astype(np.uint8)
    d_in = ndimage.distance_transform_edt(g)
    d_out = ndimage.distance_transform_edt(1 - g)
    m = (d_in <= margin_px) | (d_out <= margin_px)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_path", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cam", required=True, help="image_name stem, e.g. FPWW036_SR0461_1_FIP2_cam_11")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--device", type=int, default=1)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    labels = np.load(args.labels_path)
    assert labels.shape == (EXPECTED_N,), labels.shape

    sys.path.insert(0, WHEAT)
    global gaussian_renderer
    import gaussian_renderer
    from scene.dataset_readers import readColmapCameras
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    from scene.gaussian_model import GaussianModel
    from utils.camera_utils import cameraList_from_camInfos

    cam_ext = read_extrinsics_text(os.path.join(SPARSE, "images.txt"))
    cam_int = read_intrinsics_text(os.path.join(SPARSE, "cameras.txt"))
    cam_infos = readColmapCameras(cam_ext, cam_int, IMG_DIR,
                                  bboxes_folder=BBOX_DIR, masks_folder=MASK_DIR)
    cam_infos = sorted(cam_infos, key=lambda c: c.image_name)
    target = [c for c in cam_infos if c.image_name == args.cam]
    assert target, f"cam {args.cam} not found"

    class Dummy:
        resolution = 1
        data_device = "cuda"
    cams = cameraList_from_camInfos(target, 1.0, Dummy())

    gaussian = GaussianModel(sh_degree=3)
    gaussian.load_ply(PLY)
    assert len(gaussian.get_xyz) == EXPECTED_N

    class Pipe:
        convert_SHs_python = False
        compute_cov3D_python = False
        debug = False
    pipe = Pipe()
    bg = torch.zeros(3, device="cuda")

    cam = cams[0]
    fg_pred, inst_pred = render_fg_and_inst(labels, cam, gaussian, pipe, bg, args.scale)
    nh, nw = fg_pred.shape[:2]
    files = sorted(glob.glob(os.path.join(MASK_DIR, f"{cam.image_name}_*.png")))
    fg_gt = None
    masks = []
    for p in files:
        m = load_mask(p)
        if args.scale != 1.0:
            from PIL import Image as _PILImage
            m = np.asarray(_PILImage.fromarray((m > 0).astype(np.uint8) * 255).resize((nw, nh), _PILImage.NEAREST)) > 0
        masks.append(m)
        fg_gt = m if fg_gt is None else np.logical_or(fg_gt, m)
    assert fg_gt is not None, "no GT masks for cam"
    fg_iou = seg_iou(fg_pred, fg_gt)

    inst_ious = []
    for hid in np.unique(inst_pred):
        if hid == 0:
            continue
        hm = (inst_pred == hid)
        if not hm.any():
            continue
        best = max(seg_iou(hm, m[:nh, :nw]) for m in masks)
        if best > 0.05:
            inst_ious.append(best)
    inst_iou = float(np.mean(inst_ious)) if inst_ious else 0.0

    mp = max(1, int(5 * args.scale))
    b_iou = seg_iou(boundary(fg_pred, mp), boundary(fg_gt, mp))
    leak = float((fg_pred & ~fg_gt).sum() / fg_pred.sum()) if fg_pred.sum() > 0 else 0.0

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cam", "fg_iou", "inst_iou", "boundary_iou", "leakage"])
        w.writerow([args.tag, cam.image_name, fg_iou, inst_iou, b_iou, leak])
    print(f"[eval] {args.tag} {cam.image_name}: fg_iou={fg_iou:.4f} inst_iou={inst_iou:.4f} "
          f"bnd_iou={b_iou:.4f} leak={leak:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
