#!/usr/bin/env python3
"""
Task 2 — Post-hoc LUDVIG label derivation from saved features.npy + instance_id.npy.

B's uplifting is the expensive step (~46 min, already completed). This script
re-derives labels.npy / gaussian_labels.ply with a *corrected* threshold
without re-running uplifting.

Threshold selection principle:
  LUDVIG soft score s[g] = max over (cam, mask) of
      Sigma_v(mask_v * alpha_v * T_v) / Sigma_v(alpha * T_v)
  i.e. the fraction of Gaussian g's visibility-weighted footprint covered by
  the best instance mask. For sparse SAM masks (~0.2-2% image coverage), real
  foreground Gaussians have their footprint largely inside a mask -> high s;
  pure background -> s ≈ 0.

  The saved histogram has a continuous bg/transition mass in [0, ~0.011] and
  a clear dense FOREGROUND SPIKE at [0.019, 0.026] (max 0.026 = hard cap from
  alpha compositing normalization). We place the threshold at the midpoint of
  the largest empty gap within [0.005, max], separating the bg transition
  tail from the fg spike.

This replaces B's Otsu cutoff (which sits INSIDE the fg spike and over-prunes,
giving only 100k fg / 37 instances vs Wheat's 466k fg / 257).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "integration", "ludvig", "upstream"))

from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path, FROZEN_SHA256  # noqa: E402

EXPECTED_N = 2_207_672
OUT_DIR = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461", "ludvig")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gap_threshold(scores):
    """Largest-gap midpoint in [0.005, max]; fallback to 0.5 * max."""
    s = np.sort(scores[(scores > 0.005) & np.isfinite(scores)])
    if s.size < 2:
        return 0.5 * float(scores.max())
    # candidate gap boundaries = midpoints between consecutive sorted values
    midpoints = 0.5 * (s[:-1] + s[1:])
    gaps = s[1:] - s[:-1]
    # restrict candidate gaps to the fg transition region (>= 0.011)
    valid = midpoints >= 0.011
    if valid.sum() == 0:
        return 0.5 * float(scores.max())
    sel = gaps[valid]
    sel_mp = midpoints[valid]
    return float(sel_mp[int(np.argmax(sel))])


def write_ply_with_labels(src_ply, dst_ply, labels):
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


def main() -> int:
    sha_before = sha256(gaussian_ply_path())
    assert sha_before == FROZEN_SHA256, f"frozen PLY changed! {sha_before}"

    features = np.load(os.path.join(OUT_DIR, "features.npy")).ravel()
    instance_id = np.load(os.path.join(OUT_DIR, "instance_id.npy"))
    assert len(features) == EXPECTED_N, len(features)
    assert len(instance_id) == EXPECTED_N, len(instance_id)
    assert features.dtype == np.float32
    assert instance_id.dtype == np.int64

    THRESH = gap_threshold(features)
    labels = np.where(features > THRESH, instance_id, 0).astype(np.int64)
    fg = int((labels > 0).sum())
    inst = int(len(np.unique(labels[labels > 0])))

    print(f"[B-relabel] threshold(gap-midpoint)={THRESH:.5f}")
    print(f"[B-relabel] foreground={fg} ({100*fg/EXPECTED_N:.2f}%) instances={inst}")
    print(f"[B-relabel] features range=[{float(features.min())},{float(features.max())}]")

    # write labels.npy (overwrite B's Otsu-thresholded version)
    np.save(os.path.join(OUT_DIR, "labels.npy"), labels)
    assert np.load(os.path.join(OUT_DIR, "labels.npy")).shape == (EXPECTED_N,)

    # write gaussian_labels.ply (frozen copy + which_object)
    write_ply_with_labels(gaussian_ply_path(),
                          os.path.join(OUT_DIR, "gaussian_labels.ply"), labels)

    sha_after = sha256(gaussian_ply_path())
    frozen_intact = sha_before == sha_after
    assert frozen_intact, "FATAL: frozen PLY modified"

    # update metrics.json
    metrics_path = os.path.join(OUT_DIR, "metrics.json")
    metrics = json.load(open(metrics_path))
    metrics.update({
        "label_rule": f"labels = (max over masks of soft score) > {THRESH:.6f} ? argmax_mask_id : 0",
        "foreground_count": fg,
        "instance_count": inst,
        "threshold_method": "largest-gap midpoint in [0.005, max] separating bg transition from fg spike",
        "threshold": THRESH,
        "frozen_sha256_after": sha_after,
    })
    json.dump(metrics, open(metrics_path, "w"), indent=2)
    print(f"[B-relabel] frozen_intact={frozen_intact}")
    print("[B-relabel] RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())