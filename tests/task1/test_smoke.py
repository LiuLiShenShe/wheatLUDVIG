#!/usr/bin/env python3
"""
tests/task1/ minimal assert-based wrappers around the Task 1 check_* scripts.
No pytest dependency: run via `python tests/task1/test_smoke.py` or through
`scripts/verify_task1.py`. Each function asserts a PASS exit code from the
underlying read-only check.
"""
import subprocess, os, sys, json

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
PY = sys.executable or "python3"

def _run(script):
    r = subprocess.run([PY, script], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"{script} FAILED (rc={r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-800:]}"
    return r.stdout.strip()

def check_gaussian_metadata():
    out = _run("scripts/check_gaussian_metadata.py")
    assert "vertex_count = 2207672" in out
    assert "n_properties = 63" in out
    assert "has which_object = True" in out

def check_gaussian_count():
    out = _run("scripts/check_gaussian_count.py")
    assert "2207672" in out

def check_alignment():
    out = _run("scripts/check_alignment.py")
    assert "RGB==mask identical" in out
    assert "train/test split matches baseline (30/6)" in out
    assert "PASS" in out

def check_rgb_mask_resolution():
    out = _run("scripts/check_rgb_mask_resolution.py")
    assert "RGB and Mask resolution MATCH" in out
    assert "mask bases <-> RGB stems align 1:1 (36)" in out

def check_sha256():
    out = _run("scripts/check_sha256.py")
    assert "34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9" in out
    assert "MATCHES recorded baseline checksum" in out

def smoke_test_sha_unchanged():
    st = os.path.join(ROOT, "experiments/task1_baseline_freeze/smoke_test_out.json")
    assert os.path.exists(st), "smoke_test_out.json missing — run scripts/smoke_test.py first"
    with open(st) as f:
        d = json.load(f)
    assert d["sha_before"] == d["sha_after"], "Gaussian PLY changed during smoke test!"
    assert d["sha_before"] == "34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9"

def main():
    tests = [
        ("check_gaussian_metadata", check_gaussian_metadata),
        ("check_gaussian_count", check_gaussian_count),
        ("check_alignment", check_alignment),
        ("check_rgb_mask_resolution", check_rgb_mask_resolution),
        ("check_sha256", check_sha256),
        ("smoke_test_sha_unchanged", smoke_test_sha_unchanged),
    ]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
        except AssertionError as e:
            failed.append((name, str(e)))
            print(f"[FAIL] {name}: {e}")
    if failed:
        print(f"\n{len(failed)}/{len(tests)} tests FAILED")
        sys.exit(1)
    print(f"\nALL {len(tests)} tests PASS")
    sys.exit(0)

if __name__ == "__main__":
    main()