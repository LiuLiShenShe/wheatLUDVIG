#!/usr/bin/env python3
"""Check mask energy: for each of 36 cameras, verify some gaugausians land inside mask pixels."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "integration", "ludvig", "upstream"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import numpy as np
import cv2
from gaussiansplatting.scene.cameras import Simple_Camera
from gaussiansplatting.scene.gaussian_model import GaussianModel
from gaussiansplatting.utils.graphics_utils import getWorld2View2, getProjectionMatrix
from integration.ludvig.wheat_camera_adapter import build_simple_cameras
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path
from integration.ludvig.wheat_mask_adapter import masks_for_image

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MASK_DIR = os.path.join(ROOT, "dataset", "plot_461", "masks")

g = GaussianModel(sh_degree=0)
g.load_ply(gaussian_ply_path())
N = len(g._xyz)
xyz = g._xyz  # [N, 3]
cams = build_simple_cameras(Simple_Camera)

for ci, cam in enumerate(cams[:3]):  # first 3 cameras
    stem = cam.image_name
    masks = masks_for_image(stem)
    h, w = cam.image_height, cam.image_width

    # Project all gaussians to this camera
    W2C = getWorld2View2(cam.R, cam.T, np.zeros(3), 1.0)  # [4,4]
    focal_x = w / (2.0 * np.tan(cam.FoVx / 2.0))
    focal_y = h / (2.0 * np.tan(cam.FoVy / 2.0))
    xyz_homo = np.hstack([xyz.detach().cpu().numpy(), np.ones((N, 1))])  # [N, 4]
    cam_pts = (W2C @ xyz_homo.T).T[:, :3]  # [N, 3]
    depth = cam_pts[:, 2]
    valid = depth > 0.01
    px = ((cam_pts[:, 0] / depth) * focal_x + w / 2.0)
    py = ((cam_pts[:, 1] / depth) * focal_y + h / 2.0)
    px_i = px.astype(np.int32)
    py_i = py.astype(np.int32)
    visible = valid & (px_i >= 0) & (px_i < w) & (py_i >= 0) & (py_i < h)

    # For each mask, count how many visible gaussians land inside it
    for mi, mpath in enumerate(masks[:5]):
        m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
        assert m.shape == (h, w), f"mask {m.shape} != ({h},{w})"
        px_flat = py_i * w + px_i  # row-major: y*W + x
        m_flat = m.reshape(-1)
        in_mask = visible & (m_flat[np.clip(px_flat, 0, h*w-1)] > 0)
        n_inside = int(in_mask.sum())
        n_vis = int(visible.sum())
        print(f"  cam {stem} mask {os.path.basename(mpath)}: visible={n_vis} inside_mask={n_inside}" + (f" ({100*n_inside/n_vis:.4f}%)" if n_vis > 0 else ""))
    print(f"  cam {stem}: {len(masks)} masks total, {int(visible.sum())} visible gaussians\n")
