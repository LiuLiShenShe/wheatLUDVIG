#!/usr/bin/env python3
"""
Task 2 — MaskAsFeatureDataset: feed the frozen Wheat YOLO-SAM masks as 1-D (C=1)
feature maps into LUDVIG's `uplifting` solver.

STRICTEST CONTROL (user Q1 decision): LUDVIG uplifts the SAME per-instance SAM
masks as 1-D features. Each mask becomes one channel; a camera's masks are
stacked into a `[C, H, W]` feature map where C = batch_channel_count (zero-padded
to a channel count supported by the CUDA apply_weights dispatch, apply_weights.cu).
Zero-padded channels contribute 0 to accumulation, so the per-channel soft score
is identical to feeding each mask separately — but with ~36 rasterizer calls
instead of ~3,507.

The masks are loaded at NATIVE resolution (4095x2996), matching the resolution the
frozen Wheat lifting consumed (`arguments/__init__.py` overrides --resolution=1 to
prevent downscaling). Camera built via `wheat_camera_adapter.build_simple_cameras`
(identical R/T/FoV/ordering as Wheat COLMAP).

Semantics (the only allowed variable = lifting backend):
  - Wheat:  `flashsplat_render(gt_mask, obj_num=1)` -> used_count[obj_id, g] += alpha*T
            -> multi_instance_opt -> hard argmax -> which_object
  - LUDVIG: `uplifting(loader, gaussian)` -> apply_weights -> features_3d[:, ch] =
            mean of (mask_ch * alpha * T) over all pixels/views the Gaussian covers,
            soft weighted average (features_3d /= weights + 1e-8).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "integration", "ludvig", "upstream"))

from integration.ludvig.wheat_camera_adapter import build_simple_cameras  # noqa: E402
from integration.ludvig.wheat_mask_adapter import (  # noqa: E402
    batch_mask_channel_count,
    masks_for_image,
)
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path  # noqa: E402


class MaskAsFeatureDataset(Dataset):
    """
    Each item is (feat, cam) where feat = stacked masks [C, H, W] (C zero-padded),
    cam = Simple_Camera. Masks are {0,255} L-mode PNGs -> float [0,1].

    NOTE: `uplifting` uses a SINGLE shared accumulator across all loader items
    (features_3d [N,C]). To keep each camera's masks in SEPARATE channels we must
    call `uplifting` ONCE PER CAMERA (each call yields [N, C_cam]) and concatenate
    the results along the channel axis. For cams with >batch_channel_count masks we
    split into multiple chunks. See `task2_ludvig_uplift.py`.
    """

    def __init__(
        self,
        cameras,
        image_stems,
        mask_map,
        batch_channels=100,
        device="cuda",
    ):
        self.cameras = cameras          # list[Simple_Camera], ordered by image_name
        self.image_stems = image_stems  # parallel to cameras
        self.mask_map = mask_map        # {image_stem: [mask paths]}
        self.batch_channels = batch_channels
        self.device = device
        assert len(self.cameras) == len(self.image_stems) == len(self.mask_map)

    def __len__(self):
        return len(self.cameras)

    @torch.no_grad()
    def __getitem__(self, idx):
        cam = self.cameras[idx]
        stem = self.image_stems[idx]
        masks = self.mask_map[stem]
        # Load each mask at native resolution (no resize) -> [1,H,W] float
        H, W = cam.image_height, cam.image_width
        C = len(masks)
        assert C <= self.batch_channels, f"{stem}: {C} masks > batch {self.batch_channels}"
        feat = torch.zeros((self.batch_channels, H, W), dtype=torch.float32, device=self.device)
        for ch, mpath in enumerate(masks):
            import cv2

            m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
            assert m is not None, f"failed to read mask {mpath}"
            assert m.shape == (H, W), f"mask {mpath} shape {m.shape} != {(H, W)}"
            m = (m.astype(np.float32) / 255.0).clip(0.0, 1.0)
            feat[ch] = torch.from_numpy(m)
        return feat, cam
