#!/usr/bin/env python3
"""Task 2 Phase 5: lightweight visualization at reduced scale.

Renders RGB backdrop (downscaled) + Wheat vs LUDVIG label overlays for ALL
6 test views, no cherry-picking. Sampling rule for report crops: stated in report.

Output: comparison/visualization/overview_<cam>.png  (4-panel: RGB | Wheat-overlay | LUDVIG-overlay | SAM-mask)
"""
from __future__ import annotations

import argparse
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
SPARSE = os.path.join(DATASET, "sparse", "0")
EXP = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461")
VIS_DIR = os.path.join(EXP, "comparison", "visualization")

EXPECTED_N = 2_207_672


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
    flat = img_rgb.reshape(-1, 3)
    r = (flat[:, 0] * 255).round().astype(np.int32)
    g = (flat[:, 1] * 255).round().astype(np.int32)
    b = (flat[:, 2] * 255).round().astype(np.int32)
    ids = r + (g << 8) + (b << 16)
    H, W = img_rgb.shape[0], img_rgb.shape[1]
    return ids.reshape(H, W)


def render_labels_and_rgb(labels_np, cam, gaussian, pipe, bg, scale):
    """Render RGB [0,1] float + decoded int label map, both downscaled by `scale`."""
    N = len(labels_np)
    inst_colors = id_to_rgb(labels_np, N)
    with torch.no_grad():
        out = gaussian_renderer.render(cam, gaussian, pipe, bg,
                                       override_color=torch.from_numpy(inst_colors).cuda())
    rgb = out["render"].permute(1, 2, 0).cpu().numpy()
    inst = rgb_to_id(rgb)
    if scale != 1.0:
        from PIL import Image as _PILImage
        hh, ww = rgb.shape[:2]
        nh, nw = max(1, int(hh * scale)), max(1, int(ww * scale))
        arr = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        arr = np.asarray(_PILImage.fromarray(arr).resize((nw, nh), _PILImage.BILINEAR))
        rgb = arr.astype(np.float32) / 255.0
        inst = np.asarray(_PILImage.fromarray(inst.astype(np.uint32)).resize((nw, nh), _PILImage.NEAREST)).astype(np.int32)
    return rgb, inst


def overlay_labels(rgb, inst):
    """Random but deterministic colormap on foreground (id>0); bg = rgb untouched."""
    vis = (np.clip(rgb, 0, 1) * 255).astype(np.uint8).copy()
    uniq = np.unique(inst)
    uniq = uniq[uniq > 0]
    rng = np.random.RandomState(0)
    colors = np.zeros((vis.shape[0], vis.shape[1], 3), dtype=np.float32)
    for u in uniq:
        c = rng.randint(0, 255, 3).astype(np.float32)
        m = inst == u
        colors[m] = c / 255.0
    alpha = (inst > 0).astype(np.float32) * 0.55
    out = vis.astype(np.float32) * (1 - alpha)[..., None] + colors * alpha[..., None]
    return out.clip(0, 255).astype(np.uint8)


def load_gt_mask_union(cam_name, scale):
    import cv2
    from PIL import Image as _PILImage
    files = sorted(glob.glob(os.path.join(MASK_DIR, f"{cam_name}_*.png")))
    if not files:
        return None
    m = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE) > 0
    if scale != 1.0:
        m = np.asarray(_PILImage.fromarray((m > 0).astype(np.uint8) * 255).resize(
            (max(1, int(m.shape[1] * scale)), max(1, int(m.shape[0] * scale))),
            _PILImage.NEAREST)) > 0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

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
                                  bboxes_folder=os.path.join(DATASET, "bboxes"), masks_folder=MASK_DIR)
    cam_infos = sorted(cam_infos, key=lambda c: c.image_name)
    test_cams = [c for c in cam_infos if int(c.image_name.split("_")[-1]) > 10]
    if args.limit:
        test_cams = test_cams[:args.limit]
    print(f"[viz] {len(test_cams)} test views, scale={args.scale}")

    class Dummy:
        resolution = 1
        data_device = "cuda"
    cams = cameraList_from_camInfos(test_cams, 1.0, Dummy())

    labels_w = np.load(os.path.join(EXP, "wheat_baseline", "labels.npy"))
    labels_b = np.load(os.path.join(EXP, "ludvig", "labels.npy"))

    gaussian = GaussianModel(sh_degree=3)
    gaussian.load_ply(PLY)

    class Pipe:
        convert_SHs_python = False
        compute_cov3D_python = False
        debug = False
    pipe = Pipe()
    bg = torch.zeros(3, device="cuda")

    os.makedirs(VIS_DIR, exist_ok=True)
    import cv2
    for idx, cam in enumerate(cams):
        rgb_w, inst_w = render_labels_and_rgb(labels_w, cam, gaussian, pipe, bg, args.scale)
        rgb_b, inst_b = render_labels_and_rgb(labels_b, cam, gaussian, pipe, bg, args.scale)
        sam = load_gt_mask_union(cam.image_name, args.scale)
        panels = [rgb_w, overlay_labels(rgb_w, inst_w),
                  overlay_labels(rgb_b, inst_b)]
        if sam is not None:
            sam_vis = np.zeros((*sam.shape, 3), dtype=np.uint8)
            sam_vis[sam] = [0, 255, 0]
            panels.append(sam_vis.astype(np.float32) / 255.0)
        # stack horizontally (each panel same size via rgb shape)
        H, W = rgb_w.shape[:2]
        montage = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        out = os.path.join(VIS_DIR, f"overview_{cam.image_name}.png")
        cv2.imwrite(out, (montage * 255).clip(0, 255).astype(np.uint8))
        print(f"[viz] {idx+1}/{len(cams)} {cam.image_name} -> {out}")


if __name__ == "__main__":
    main()
