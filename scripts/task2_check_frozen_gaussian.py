#!/usr/bin/env python3
"""
Task 2 — Phase 0 preflight gate (read-only).

Verify the frozen plot_461 Gaussian is intact and unlabeled BEFORE any Task-2
experiment runs:
  - sha256 of `point_cloud/iteration_15000/point_cloud.ply` == recorded FROZEN_SHA256
  - N == 2,207,672
  - `which_object` field present and all-zeros (frozen cloud is unlabeled)

Read-only: never writes, never modifies the PLY. If any check fails -> exit 1.
"""
from __future__ import annotations

import hashlib
import os
import sys
from plyfile import PlyData

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path, FROZEN_SHA256

PLY = gaussian_ply_path()
EXPECTED_N = 2_207_672


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ok = True
    cur = sha256(PLY)
    print(f"[sha256] current  = {cur}")
    print(f"[sha256] expected = {FROZEN_SHA256}")
    ok &= cur == FROZEN_SHA256

    ply = PlyData.read(PLY)
    v = ply["vertex"]
    names = [e.name for e in v.properties]
    print(f"[count] N = {len(v)} (expected {EXPECTED_N})")
    ok &= len(v) == EXPECTED_N
    print(f"[props] n_props = {len(names)}; has which_object = {'which_object' in names}")
    ok &= "which_object" in names

    if "which_object" in names:
        wo = v.data["which_object"]
        print(f"[which_object] unique = {sorted(set(wo.tolist()))[:5]} ... n_unique={len(set(wo.tolist()))}")
        ok &= len(set(wo.tolist())) == 1 and int(wo[0]) == 0

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
