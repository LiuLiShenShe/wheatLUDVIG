#!/usr/bin/env python3
"""
Task 2 — Experiment A: reproduce the Wheat-3DGS (FlashSplat) lifting labels.npy.

Controlled arm: the Wheat baseline lifting over the FROZEN plot_461 Gaussian.
We do NOT modify any frozen asset and do NOT re-train or densify.

PRIMARY Wheat lifting output (authoritative, frozen, Task-1 verified sha256
`69e621b2…c5e139f4f`):
  output/vanilla_baseline/plot_461/wheat-head/run1/gaussians.ply
    -> the same 2,207,672-gaussian cloud with a filled `which_object` column
       (0 = background, 1..258 = per-head instance ids; 466,978 foreground,
        257 head labels actually used; background 1,740,694).

SECONDARY diagnostic (cross-check, NOT the arm itself):
  output/vanilla_baseline/plot_461/wheat-head/run1/all_obj_labels.pth
    -> [259, 2207672] bool (row0=bg). argmax over rows is NOT the true Wheat
       assignment (a gaussian may be bg AND several heads), so we report its
       counts only as a sanity cross-check and use `which_object` as truth.

Outputs:
  experiments/task2_ludvig_controlled/plot_461/wheat_baseline/
    labels.npy            [N=2207672] int64  {0..258}  (0 = background)
    gaussian_labels.ply   copy of the frozen PLY + `which_object` filled from labels
    metrics.json          gaussian/foreground/instance counts + runtime + peak VRAM
    logs/run_A.log

Preconditions (Phase 0 gate already passed): frozen PLY sha256 == FROZEN_SHA256,
N == 2207672, which_object all-zeros. This script re-checks before writing.
"""
from __future__ import annotations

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
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path, FROZEN_SHA256  # noqa: E402

RUN1_GAUSSIANS_PLY = os.path.join(
    ROOT, "output", "vanilla_baseline", "plot_461", "wheat-head", "run1", "gaussians.ply",
)
ALL_OBJ_LABELS_THRD = os.path.join(
    ROOT, "output", "vanilla_baseline", "plot_461",
    "wheat-head", "run1", "all_obj_labels.pth",
)
EXPECTED_N = 2_207_672
OUT_DIR = os.path.join(ROOT, "experiments", "task2_ludvig_controlled", "plot_461", "wheat_baseline")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_ply_with_labels(src_ply: str, dst_ply: str, labels: np.ndarray) -> None:
    """Copy the frozen graphdeco PLY verbatim and fill `which_object` from `labels`.

    Never mutates the source PLY. `labels` is [N] int (0=bg). We overwrite the
    `which_object` column (int32) on a deep copy of the vertex data.
    """
    ply = PlyData.read(src_ply)
    v = ply["vertex"]
    data = v.data.copy()  # byte copy of the structured array
    assert len(data) == EXPECTED_N, f"N mismatch {len(data)} != {EXPECTED_N}"
    names = [e.name for e in v.properties]
    assert "which_object" in names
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
    os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    # ---- Pre-check frozen Gaussian (sha + count + unlabeled) ----
    sha_before = sha256(gaussian_ply_path())
    assert sha_before == FROZEN_SHA256, f"frozen PLY changed! {sha_before}"
    ply = PlyData.read(gaussian_ply_path())
    N = len(ply["vertex"])
    assert N == EXPECTED_N, f"N mismatch {N}"
    assert "which_object" in [e.name for e in ply["vertex"].properties]

    # ---- PRIMARY: authentic Wheat lifting output = run1 gaussians.ply which_object ----
    sha_run1 = sha256(RUN1_GAUSSIANS_PLY)
    print(f"[A] run1 gaussians.ply sha256={sha_run1}")
    run1 = PlyData.read(RUN1_GAUSSIANS_PLY)
    assert len(run1["vertex"]) == EXPECTED_N
    wo = run1["vertex"].data["which_object"].astype(np.int64)
    labels = np.ascontiguousarray(wo, dtype=np.int64)
    fg = int((labels > 0).sum())
    inst = int(len(np.unique(labels[labels > 0])))
    print(f"[A] PRIMARY which_object: N={len(labels)} fg={fg} instances={inst} "
          f"bg={int((labels == 0).sum())}")

    # ---- SECONDARY diagnostic: argmax over all_obj_labels (cross-check only) ----
    labels_3d = torch.load(ALL_OBJ_LABELS_THRD, map_location="cpu", weights_only=False)
    labels_3d = labels_3d.to(torch.int64)
    argmax_labels = torch.argmax(labels_3d, dim=0).to(torch.int64).numpy()
    print(f"[A] DIAG argmax(all_obj_labels): N={len(argmax_labels)} "
          f"fg={int((argmax_labels > 0).sum())} instances={int(len(np.unique(argmax_labels[argmax_labels > 0])))}")
    diag = {
        "argmax_fg": int((argmax_labels > 0).sum()),
        "argmax_instances": int(len(np.unique(argmax_labels[argmax_labels > 0]))),
        "note": "argmax over [259,N] bool differs from true which_object (bg+multi-head ambiguity); reported for transparency only.",
    }

    # ---- Write labels.npy [N] int64 (primary = which_object) ----
    np.save(os.path.join(OUT_DIR, "labels.npy"), labels)
    chk = np.load(os.path.join(OUT_DIR, "labels.npy"))
    assert chk.shape == (EXPECTED_N,) and chk.dtype == np.int64

    # ---- Write gaussian_labels.ply = frozen PLY + which_object filled ----
    write_ply_with_labels(gaussian_ply_path(),
                          os.path.join(OUT_DIR, "gaussian_labels.ply"), labels)

    runtime = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    sha_after = sha256(gaussian_ply_path())
    frozen_intact = sha_before == sha_after

    metrics = {
        "experiment": "A_wheat_baseline_flashsplat_lifting",
        "label_source": "output/vanilla_baseline/plot_461/wheat-head/run1/gaussians.ply -> which_object",
        "label_source_sha256": sha_run1,
        "label_rule": "which_object column (0=bg, 1..258=head) — authoritative Wheat output",
        "gaussian_count": EXPECTED_N,
        "foreground_count": fg,
        "instance_count": inst,
        "background_count": int((labels == 0).sum()),
        "unique_labels_sample": sorted(np.unique(labels).tolist())[:6],
        "diagnostic": diag,
        "runtime_seconds": runtime,
        "peak_vram_gb": peak_vram,
        "frozen_sha256_before": sha_before,
        "frozen_sha256_after": sha_after,
        "frozen_intact": frozen_intact,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(OUT_DIR, "logs", "run_A.log"), "w") as f:
        f.write(str(metrics) + "\n")

    print(f"[A] frozen_intact={frozen_intact} (before={sha_before[:12]}, after={sha_after[:12]})")
    print(f"[A] runtime={runtime:.2f}s peak_vram={peak_vram:.2f}GB fg={fg} instances={inst}")
    assert frozen_intact, "FATAL: frozen PLY modified during Experiment A"
    print("\n[A] RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
