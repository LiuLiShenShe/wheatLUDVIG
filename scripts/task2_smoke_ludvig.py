#!/usr/bin/env python3
"""Smoke test: LUDVIG uplift on 1 camera (cam_01, 155 masks)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "integration", "ludvig", "upstream"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
import numpy as np
import cv2
from gaussiansplatting.scene.cameras import Simple_Camera
from gaussiansplatting.scene.gaussian_model import GaussianModel
from utils.solver import uplifting
from integration.ludvig.wheat_camera_adapter import build_simple_cameras
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path
from integration.ludvig.wheat_mask_adapter import masks_for_image

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

g = GaussianModel(sh_degree=0)
g.load_ply(gaussian_ply_path())
print(f"N = {len(g._xyz)}, xyz0 = {g._xyz[0].tolist()[:3]}")

cams = build_simple_cameras(Simple_Camera)
print(f"cams = {len(cams)}, first={cams[0].image_name} h={cams[0].image_height} w={cams[0].image_width}")

stem = cams[0].image_name
masks = masks_for_image(stem)
print(f"masks for {stem}: {len(masks)}")

h, w = 2996, 4095
k = min(len(masks), 512)
C = next(c for c in (1, 2, 3, 10, 20, 30, 40, 50, 100, 200, 256, 512) if c >= k)
feat = torch.zeros((C, h, w), dtype=torch.float32, device="cuda")
for ch in range(k):
    m = cv2.imread(masks[ch], cv2.IMREAD_GRAYSCALE)
    feat[ch] = torch.from_numpy((m.astype(np.float32) / 255.0).clip(0, 1)).cuda()
print(f"feat shape {feat.shape} k={k} C={C}")

t0 = time.time()
out, keep = uplifting([(feat, cams[0])], g, prune_gaussians=None)
elapsed = time.time() - t0
print(f"uplifting time {elapsed:.1f}s out shape {out.shape} keep {keep}")

scores = out[:, :k]
fg = int((scores.max(dim=1).values > 0.5).sum())
print(f"scores range [{float(scores.min()):.4f}, {float(scores.max()):.4f}]")
print(f"gaussians with any mask > 0.5: {fg}")
print("SMOKE OK")
