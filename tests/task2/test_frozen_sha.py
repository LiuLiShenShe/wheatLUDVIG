#!/usr/bin/env python3
"""Task 2 Phase 6 test: frozen Gaussian SHA256 gate (before==after==recorded)."""
import os
import sys
import hashlib

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT))
sys.path.insert(0, os.path.join(ROOT, "integration", "ludvig", "upstream"))
from integration.ludvig.wheat_gaussian_adapter import gaussian_ply_path, FROZEN_SHA256

PLY = gaussian_ply_path()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_sha():
    cur = sha256(PLY)
    assert cur == FROZEN_SHA256, f"frozen PLY sha256 {cur} != {FROZEN_SHA256}"


if __name__ == "__main__":
    test_frozen_sha()
    print("test_frozen_sha: PASS")