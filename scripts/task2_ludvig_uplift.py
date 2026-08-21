#!/usr/bin/env python3
"""
Task 2 — Experiment B: LUDVIG uplifting with the SAME YOLO-SAM masks as 1-D features.

CONTROLLED comparison (user Q1: "Same masks as features, strictest control"):
  - Wheat  (A): per mask, `flashsplat_render(gt_mask, obj_num=1)` over its SOURCE
    camera -> used_count[1,g] += alpha*T  -> multi_instance_opt hard argmax -> which_object.
  - LUDVIG (B): per camera, uplift its k masks as channels (C=k, zero-padded to a
    supported channel count) via `utils.solver.uplifting` -> features_3d[g, ch] =
    mean over that camera's pixels of (mask_ch * alpha * T) / (weights + 1e-8),
    a SOFT weighted-average score in [0,1] (vs Wheat's hard argmax).

Per-Gaussian label: fg_score[g] = max over ALL masks (all cameras) of its soft
score; instance_id[g] = argmax over (camera, mask). Ordering preserved: index i
== Gaussian i == PLY vertex i (same frozen PLY, no pruning).

Outputs (ludvig/):
  features.npy   [N,1] float32  fg_score (soft foreground likelihood)
  labels.npy     [N]   int64    {0..3507}: 0 = bg, k = instance id (global mask idx)
  gaussian_labels.ply  frozen PLY copy + which_object filled from labels (bg=0)
  metrics.json         runtime breakdown + peak VRAM + gaussian count
  logs/run_B.log
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from plyfile import PlyData, PlyElement

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
UPSTREAM = os.path.join(ROOT, "integration", "ludvig", "upstream")
sys.path.insert(0, UPSTREAM)

from integration.ludvig.wheat_camera_adapter import build_simple_cameras  # noqa: E402
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path, FROZEN_SHA256  # noqa: E402
from integration.ludvig.wheat_mask_adapter import masks_for_image, SUPPORTED_CHANNELS  # noqa: E402

from gaussiansplatting.scene.cameras import Simple_Camera  # noqa: E402
from gaussiansplatting.scene.gaussian_model import GaussianModel  # noqa: E402
from utils.solver import uplifting  # noqa: E402

EXPECTED_N = 2_207_672
OUT_DIR = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461", "ludvig")
MASK_DIR = os.path.join(ROOT, "dataset", "plot_461", "masks")


def adaptive_channels(k: int):
    """Smallest supported channel count >= k (apply_weights.cu dispatch)."""
    for c in SUPPORTED_CHANNELS:
        if c >= k:
            return c
    raise ValueError(f"{k} masks exceeds max supported channels")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def otsu_threshold(scores):
    """Otsu foreground cutoff on the max-score histogram (bg-heavy 0 spike)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    lo, hi = s.min(), s.max()
    if hi <= lo:
        return hi
    hist, edges = np.histogram(s, bins=256, range=(np.float64(lo), np.float64(hi)))
    total = hist.sum()
    if total == 0:
        return float(hi)
    wB = np.cumsum(hist)
    wF = total - wB
    sumB = np.cumsum(hist * edges[:-1])
    muB = np.divide(sumB, wB, out=np.zeros_like(sumB, dtype=np.float64), where=wB > 0)
    muF = np.divide(total * (hi + lo) / 2.0 - sumB, wF, out=np.zeros_like(wF, dtype=np.float64), where=wF > 0)
    between = wB * wF * (muB - muF) ** 2
    k = int(np.argmax(between))
    return float(edges[k])


def write_ply_with_labels(src_ply: str, dst_ply: str, labels: np.ndarray) -> None:
    """Copy the frozen PLY verbatim, fill `which_object` from labels (never mutates src)."""
    ply = PlyData.read(src_ply)
    v = ply["vertex"]
    data = v.data.copy()
    assert len(data) == EXPECTED_N
    assert "which_object" in [e.name for e in v.properties]
    data["which_object"] = labels.astype(np.int32)
    out_v = PlyElement.describe(data, "vertex", comments=v.comments)
    out = PlyData([out_v], text=ply.text, byte_order="=")
    out.comments = ply.comments
    for el in ply.elements:
        if el.name != "vertex":
            out.add_element(el)
    os.makedirs(os.path.dirname(dst_ply), exist_ok=True)
    out.write(dst_ply)


def load_mask_channel(mask_path, h, w, device):
    import cv2
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    assert m is not None, f"failed to read {mask_path}"
    assert m.shape == (h, w), f"mask {mask_path} {m.shape} != {(h, w)}"
    return torch.from_numpy((m.astype(np.float32) / 255.0).clip(0, 1)).to(device)


def main() -> int:
    os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    device = "cuda"

    # ---- Pre-check frozen Gaussian ----
    sha_before = sha256(gaussian_ply_path())
    assert sha_before == FROZEN_SHA256, f"frozen PLY changed! {sha_before}"
    ply = PlyData.read(gaussian_ply_path())
    N = len(ply["vertex"])
    assert N == EXPECTED_N

    # ---- Load frozen Gaussian into LUDVIG (order-preserving) ----
    gaussian = GaussianModel(sh_degree=0)
    gaussian.load_ply(gaussian_ply_path())
    assert len(gaussian._xyz) == EXPECTED_N
    print(f"[B] loaded frozen Gaussian N={len(gaussian._xyz)} xyz[0]={gaussian._xyz[0].tolist()}")

    # ---- Cameras (native 2996x4095, same R/T/FoV as Wheat) ----
    cameras = build_simple_cameras(Simple_Camera)
    assert len(cameras) == 36
    stems = [c.image_name for c in cameras]
    print(f"[B] built {len(cameras)} Simple_Camera; first={stems[0]} last={stems[-1]}")

    # ---- Per-camera uplifting of masks as features ----
    h, w = 2996, 4095
    fg_score = torch.zeros(N, dtype=torch.float32, device=device)   # running max soft score
    instance_id = torch.zeros(N, dtype=torch.int64, device=device)  # argmax over (cam, mask)
    global_mask_idx = 0  # global mask id counter (1..3507)
    t_uplift = 0.0
    for ci, cam in enumerate(cameras):
        masks = masks_for_image(stems[ci])
        k = len(masks)
        C = adaptive_channels(k)  # smallest supported dispatch >= k (1,2,3,10,20,30,40,50,100,200,256,512)
        t_cam0 = time.time()

        # stack k masks into [C, H, W] (zero-padded to a supported channel count)
        feat = torch.zeros((C, h, w), dtype=torch.float32, device=device)
        for ch in range(k):
            feat[ch] = load_mask_channel(masks[ch], h, w, device)

        # one uplifting call per camera (single loader item) -> [N, C]
        feats_c, _ = uplifting([(feat, cam)], gaussian, prune_gaussians=None)
        assert feats_c.shape == (N, C), feats_c.shape

        # soft scores for the k real channels
        scores = feats_c[:, :k]  # [N, k] in [0,1] (soft weighted-mean of mask*alpha*T)
        cam_max, cam_arg = scores.max(dim=1)  # [N]
        # update running global max / argmax (ties keep earlier)
        upd = cam_max > fg_score
        fg_score = torch.where(upd, cam_max, fg_score)
        cam_global_ids = global_mask_idx + cam_arg
        instance_id = torch.where(upd, cam_global_ids, instance_id)
        global_mask_idx += k

        t_uplift += time.time() - t_cam0
        del feats_c, scores, feat
        gc.collect()
        torch.cuda.empty_cache()
        if (ci + 1) % 9 == 0 or ci == len(cameras) - 1:
            print(f"[B] camera {ci+1}/{len(cameras)} ({stems[ci]}) k={k} C={C} "
                  f"uplift_time={t_uplift:.1f}s fg_so_far={int((fg_score > 0.01).sum())}")

    # ---- Threshold -> labels ----
    # LUDVIG soft score semantics: fg_score[g] = max over (camera, mask) of
    #   Sigma(mask * alpha * T) / Sigma(alpha * T)
    # i.e. the largest fraction of Gaussian g's visibility-weighted footprint that
    # falls inside ANY instance mask across ALL views. For a true background
    # Gaussian the numerator is ~0 (no mask covers its footprint) => score ~0;
    # for a foreground Gaussian the fraction is high (footprint inside a plant).
    # A FIXED 0.5 threshold is wrong here (scores are footprint fractions, not
    # probabilities; sparse small masks yield fractions well below 0.5). Use a
    # data-driven foreground cutoff (Otsu on the max-score histogram) so the
    # assignment is principled and comparable to Wheat's hard argmax foreground.
    fg_cut = otsu_threshold(fg_score.cpu().numpy())
    THRESH = fg_cut
    labels = torch.where(fg_score > THRESH, instance_id, torch.zeros_like(instance_id)).to(torch.int64).cpu().numpy()
    fg = int((labels > 0).sum())
    inst = int(len(np.unique(labels[labels > 0])))

    print(f"[B] labels: N={N} fg={fg} instances={inst} threshold(Otsu)={THRESH:.4f} "
          f"fg_score range=[{float(fg_score.min()):.3f},{float(fg_score.max()):.3f}] "
          f"fg>1e-6={int((fg_score > 1e-6).sum())}")

    # ---- Save features.npy [N,1] (record shape/dtype/device) ----
    features_np = fg_score.cpu().numpy().astype(np.float32).reshape(-1, 1)
    np.save(os.path.join(OUT_DIR, "features.npy"), features_np)
    assert features_np.shape == (N, 1) and features_np.dtype == np.float32
    print(f"[B] features.npy shape={features_np.shape} dtype={features_np.dtype}")

    # ---- labels.npy [N] + instance_id.npy [N] (inspectable, reproducible) ----
    np.save(os.path.join(OUT_DIR, "labels.npy"), labels)
    np.save(os.path.join(OUT_DIR, "instance_id.npy"), instance_id.cpu().numpy())
    chk = np.load(os.path.join(OUT_DIR, "labels.npy"))
    assert chk.shape == (N,) and chk.dtype == np.int64

    # ---- gaussian_labels.ply (frozen copy + which_object) ----
    write_ply_with_labels(gaussian_ply_path(), os.path.join(OUT_DIR, "gaussian_labels.ply"), labels)

    runtime = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    sha_after = sha256(gaussian_ply_path())
    frozen_intact = sha_before == sha_after

    metrics = {
        "experiment": "B_ludvig_uplifting_masks_as_features",
        "feature_source": "SAME frozen YOLO-SAM masks, fed as 1-D (C=1 per mask) feature maps",
        "batch_channels": "adaptive (smallest supported dispatch >= per-camera mask count)",
        "uplift_semantics": "soft weighted-average: features_3d[g,ch] = (sum mask_ch*alpha*T)/(sum alpha*T + 1e-8)",
        "label_rule": f"labels = (max over masks of soft score) > {THRESH} ? argmax_mask_id : 0",
        "gaussian_count": N,
        "foreground_count": fg,
        "instance_count": inst,
        "features_shape": list(features_np.shape),
        "features_dtype": str(features_np.dtype),
        "features_device": "cuda (saved to cpu float32)",
        "threshold": THRESH,
        "total_inference_seconds": runtime,
        "uplift_time_seconds": t_uplift,
        "peak_vram_gb": peak_vram,
        "frozen_sha256_before": sha_before,
        "frozen_sha256_after": sha_after,
        "frozen_intact": frozen_intact,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(OUT_DIR, "logs", "run_B.log"), "w") as f:
        f.write(str(metrics) + "\n")

    print(f"[B] frozen_intact={frozen_intact} (before={sha_before[:12]}, after={sha_after[:12]})")
    print(f"[B] total={runtime:.1f}s uplift={t_uplift:.1f}s peak_vram={peak_vram:.2f}GB")
    assert frozen_intact, "FATAL: frozen PLY modified during Experiment B"
    print("\n[B] RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
