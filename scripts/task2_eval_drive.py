#!/usr/bin/env python3
"""In-process driver: evaluate ALL 6 test views at a given --scale for one or
both arms, writing <tag>_<cam>.csv into --outdir. Runs in the current process
(no subprocess/conda-run fork issues) so backgrounding via the task runner works.

Usage:
  conda run -n wheat3dgs_ludvig python scripts/task2_eval_drive.py \
      --wheat labels.npy --ludvig labels.npy --outdir rows05_ludvig --scale 0.5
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

sys.path.insert(0, WHEAT)
import gaussian_renderer  # noqa
from scene.dataset_readers import readColmapCameras
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
from scene.gaussian_model import GaussianModel
from utils.camera_utils import cameraList_from_camInfos
from task2_eval_onecam import (render_fg_and_inst, seg_iou, id_to_rgb, load_mask, boundary)  # noqa
import task2_eval_onecam as _onecam  # noqa
_onecam.gaussian_renderer = gaussian_renderer


def eval_labels(labels, tag, outdir, scale):
    cam_ext = read_extrinsics_text(os.path.join(SPARSE, "images.txt"))
    cam_int = read_intrinsics_text(os.path.join(SPARSE, "cameras.txt"))
    cam_infos = readColmapCameras(cam_ext, cam_int, IMG_DIR,
                                  bboxes_folder=BBOX_DIR, masks_folder=MASK_DIR)
    cam_infos = sorted(cam_infos, key=lambda c: c.image_name)
    test_cams = [c for c in cam_infos if int(c.image_name.split("_")[-1]) > 10]

    class Dummy:
        resolution = 1
        data_device = "cuda"
    cams = cameraList_from_camInfos(test_cams, 1.0, Dummy())

    gaussian = GaussianModel(sh_degree=3)
    gaussian.load_ply(PLY)
    assert len(gaussian.get_xyz) == EXPECTED_N

    class Pipe:
        convert_SHs_python = False
        compute_cov3D_python = False
        debug = False
    pipe = Pipe()
    bg = torch.zeros(3, device="cuda")

    for cam in cams:
        out_csv = os.path.join(outdir, f"{tag}_{cam.image_name}.csv")
        if os.path.exists(out_csv):
            print(f"  skip {tag} {cam.image_name}", flush=True)
            continue
        fg_pred, inst_pred = render_fg_and_inst(labels, cam, gaussian, pipe, bg, scale)
        files = sorted(glob.glob(os.path.join(MASK_DIR, f"{cam.image_name}_*.png")))
        from PIL import Image as _PILImage
        nh, nw = fg_pred.shape[:2]
        fg_gt = None
        masks = []
        for p in files:
            m = load_mask(p)
            if scale != 1.0:
                m = np.asarray(_PILImage.fromarray((m > 0).astype(np.uint8) * 255).resize((nw, nh), _PILImage.NEAREST)) > 0
            masks.append(m)
            fg_gt = m if fg_gt is None else np.logical_or(fg_gt, m)
        fg_iou = seg_iou(fg_pred, fg_gt)
        inst_ious = []
        for hid in np.unique(inst_pred):
            if hid == 0:
                continue
            hm = inst_pred == hid
            if not hm.any():
                continue
            best = max(seg_iou(hm, m) for m in masks)
            if best > 0.05:
                inst_ious.append(best)
        inst_iou = float(np.mean(inst_ious)) if inst_ious else 0.0
        mp = max(1, int(5 * scale))
        b_iou = seg_iou(boundary(fg_pred, mp), boundary(fg_gt, mp))
        leak = float((fg_pred & ~fg_gt).sum() / fg_pred.sum()) if fg_pred.sum() > 0 else 0.0
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "cam", "fg_iou", "inst_iou", "boundary_iou", "leakage"])
            w.writerow([tag, cam.image_name, fg_iou, inst_iou, b_iou, leak])
        print(f"  {tag} {cam.image_name}: fg={fg_iou:.4f} inst={inst_iou:.4f} bnd={b_iou:.4f} leak={leak:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheat", default=None, help="wheat labels.npy")
    ap.add_argument("--ludvig", default=None, help="ludvig labels.npy")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.wheat:
        wl = np.load(args.wheat)
        assert wl.shape == (EXPECTED_N,), wl.shape
        eval_labels(wl, "wheat", args.outdir, args.scale)
    if args.ludvig:
        ll = np.load(args.ludvig)
        assert ll.shape == (EXPECTED_N,), ll.shape
        eval_labels(ll, "ludvig", args.outdir, args.scale)
    print("DRIVE DONE")


if __name__ == "__main__":
    main()
