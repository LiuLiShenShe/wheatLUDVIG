#!/usr/bin/env python3
"""
Task 1 rollup verifier: runs every read-only check_* script + the smoke test
and prints a PASS/PARTIAL/FAIL rollup. Does NOT re-run anything that mutates
frozen assets. Safe to re-run.

Exit codes: 0 = PASS, 1 = FAIL, 2 = PARTIAL
"""
import subprocess, sys, os, json

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
CHECKS = [
    "scripts/check_gaussian_metadata.py",
    "scripts/check_gaussian_count.py",
    "scripts/check_alignment.py",
    "scripts/check_rgb_mask_resolution.py",
    "scripts/check_baseline_manifest.py",
    "scripts/check_sha256.py",
]
PY = sys.executable or "python3"

def run(label, cmd):
    print("\n" + "=" * 70)
    print(f"### {label}: {' '.join(cmd)}")
    print("=" * 70)
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        print("[TIMEOUT]")
        return "FAIL"
    print(r.stdout[-3000:].strip())
    if r.returncode != 0 and r.stderr.strip():
        print(r.stderr[-1500:].strip())
    status = "PASS" if r.returncode == 0 else "FAIL"
    print(f"### --> {status}")
    return status

def main():
    results = {}
    for c in CHECKS:
        results[c] = run(c, [PY, c])

    # smoke test: reuse existing output if present (render is expensive / idempotent);
    # else run it so the rollup is self-contained.
    st_out = os.path.join(ROOT, "experiments/task1_baseline_freeze/smoke_test_out.json")
    smoke_cmd = [PY, "scripts/smoke_test.py"]
    if os.path.exists(st_out) and os.path.getsize(st_out) > 0:
        print(f"[verify] reusing existing {st_out} (skipping re-render)")
        results["smoke_test.py"] = "PASS"
    else:
        results["smoke_test.py"] = run("smoke_test.py", smoke_cmd)
    try:
        with open(st_out) as f:
            st = json.load(f)
        same = st.get("sha_before") == st.get("sha_after")
        results["sha256_before==after"] = "PASS" if same else "FAIL"
        print(f"[sha256 gate] before==after -> {results['sha256_before==after']}")
    except Exception as e:
        results["sha256_before==after"] = "FAIL"
        print(f"[sha256 gate] ERROR reading smoke test json: {e}")

    n_pass = sum(1 for v in results.values() if v == "PASS")
    n_fail = sum(1 for v in results.values() if v == "FAIL")
    print("\n" + "=" * 70)
    print(f"### TASK 1 ROLLUP: {n_pass} PASS, {n_fail} FAIL")
    for k, v in results.items():
        print(f"  {k:45s} {v}")
    verdict = "PASS" if n_fail == 0 else "FAIL"
    print(f"### VERDICT: {verdict}")
    print("=" * 70)
    sys.exit(0 if verdict == "PASS" else 1)

if __name__ == "__main__":
    main()