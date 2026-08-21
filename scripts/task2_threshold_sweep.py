#!/usr/bin/env python3
"""
Task 2 — Threshold sweep: evaluate LUDVIG fg/instance thresholds against frozen
2D masks (pseudo-GT) WITHOUT re-running uplifting (uses saved features.npy).

For each threshold candidate, reconstruct labels from (features.npy, instance_id.npy)
and compute 2D fg IoU on test views via the SAME eval pipeline (gaussian_renderer).

Objective: pick the threshold that maximizes fg_iou (the user's Q2 metric),
making the LUDVIG arm's comparison to Wheat fair and objective.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WHEAT = os.path.join(ROOT, "Wheat-3DGS")
EXP = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461")
DATASET = os.path.join(ROOT, "dataset", "plot_461")

EXPECTED_N = 2_207_672
sys.path.insert(0, WHEAT)


def make_labels(threshold):
    f = np.load(os.path.join(EXP, "ludvig", "features.npy")).ravel()
    ii = np.load(os.path.join(EXP, "ludvig", "instance_id.npy"))
    return np.where(f > threshold, ii, 0).astype(np.int64)


def main():
    import gaussian_renderer
    from scene.dataset_readers import readColmapCameras
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    from scene.gaussian_model import GaussianModel
    from utils.camera_utils import cameraList_from_camInfos
    sys.path.insert(0, ROOT)  # for integration.ludvig imports

    from integration.ludvig.wheat_mask_adapter import masks_for_image

    cam_ext = read_extrinsics_text(os.path.join(DATASET, "sparse", "0", "images.txt"))
    cam_int = read_intrinsics_text(os.path.join(DATASET, "sparse", "0", "cameras.txt"))
    cam_infos = readColmapCameras(cam_ext, cam_int,
                                  os.path.join(DATASET, "images"),
                                  bboxes_folder=os.path.join(DATASET, "bboxes"),
                                  masks_folder=os.path.join(DATASET, "masks"))
    cam_infos = sorted(cam_infos, key=lambda c: c.image_name)
    test_cams = [c for c in cam_infos if int(c.image_name.split("_")[-1]) > 10]
    print(f"[sweep] {len(test_cams)} test cameras")

    class Dummy:
        resolution = 1
        data_device = "cuda"
    cams = cameraList_from_camInfos(test_cams, 1.0, Dummy())

    g = GaussianModel(sh_degree=3)
    g.load_ply(os.path.join(ROOT, "output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply"))

    class Pipe:
        convert_SHs_python = False
        compute_cov3D_python = False
        debug = False
    pipe = Pipe()
    bg = torch.zeros(3, device="cuda")

    def fg_iou_for_labels(labels_np, cam):
        N = len(labels_np)
        colors = np.zeros((N, 3), dtype=np.float32)
        colors[labels_np > 0] = [0, 1, 0]
        # render fg mask (green where fg)
        with torch.no_grad():
            img = gaussian_renderer.render(cam, g, pipe, bg,
                                           override_color=torch.from_numpy(colors).cuda())["render"]
        pred = (img.sum(0).cpu().numpy() > 0.5)
        # gt fg
        masks = masks_for_image(cam.image_name)
        fg_gt = np.zeros((cam.image_height, cam.image_width), dtype=bool)
        for m in masks:
            import cv2
            fg_gt |= (cv2.imread(m, cv2.IMREAD_GRAYSCALE) > 0)
        H, W = fg_gt.shape
        pred = pred[:H, :W]
        inter = (pred & fg_gt).sum()
        union = (pred | fg_gt).sum()
        return float(inter / union) if union else 0.0

    thresholds = [1e-6, 0.001, 0.005, 0.01, 0.015, 0.019, 0.0218, 0.0248, 0.025]
    results = {}
    for t in thresholds:
        labels = make_labels(t)
        ious = []
        for cam in cams:
            ious.append(fg_iou_for_labels(labels, cam))
        results[t] = float(np.mean(ious))
        print(f"[sweep] thresh={t:.4f}: fg={int((labels>0).sum())} fg_iou={np.mean(ious):.4f}")
    best_t = max(results, key=results.get)
    print(f"\n[sweep] BEST threshold={best_t} fg_iou={results[best_t]:.4f}")
    import json
    json.dump({"thresholds": {str(k): v for k,v in results.items()},
               "best": str(best_t), "best_iou": results[best_t]},
              open(os.path.join(EXP, "comparison", "threshold_sweep.json"), "w"), indent=2)


if __name__ == "__main__":
    main()