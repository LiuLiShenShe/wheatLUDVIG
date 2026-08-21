#!/usr/bin/env python3
"""Build a matched-scale comparison CSV from two row directories (wheat & ludvig).

Usage:
  python task2_compare.py --wheat_dir <rows25> --ludvig_dir <ludvig_rows25> \
      --scale 0.25 --out <comparison/quantitative_results.csv>

Each dir contains <tag>_<cam>.csv rows: method,cam,fg_iou,inst_iou,boundary_iou,leakage
"""
import argparse
import csv
import glob
import os


def read_rows(d, tag):
    out = {}
    for fp in sorted(glob.glob(os.path.join(d, "*.csv"))):
        with open(fp) as f:
            rows = list(csv.reader(f))
        for r in rows[1:]:
            if r and r[0] == tag:
                out[r[1]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheat_dir", required=True)
    ap.add_argument("--ludvig_dir", required=True)
    ap.add_argument("--scale", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    W = read_rows(args.wheat_dir, "wheat")
    L = read_rows(args.ludvig_dir, "ludvig")
    cams = sorted(set(W) | set(L))
    assert set(W) == set(L), f"cam mismatch: wheat={len(W)} ludvig={len(L)}"

    w_data = [W[c] for c in cams]
    l_data = [L[c] for c in cams]

    def mean_rows(rows):
        n = len(rows)
        # returns a synthetic "MEAN" row with same col layout (method,cam, metrics, scale)
        vals = [round(sum(float(r[i]) for r in rows) / n, 6) for i in (2, 3, 4, 5)]
        mean_tag = rows[0][0]  # wheat or ludvig
        return [mean_tag, "MEAN", str(vals[0]), str(vals[1]), str(vals[2]), str(vals[3]), args.scale]

    wm = mean_rows(w_data)
    lm = mean_rows(l_data)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cam", "fg_iou", "inst_iou", "boundary_iou", "leakage", "scale"])
        for r in w_data:
            w.writerow(r + [args.scale])
        w.writerow(wm)
        for r in l_data:
            w.writerow(r + [args.scale])
        w.writerow(lm)

    print(f"[compare scale={args.scale}] {len(cams)} views")
    print(f"  fg_iou:   wheat={float(wm[2]):.4f}  ludvig={float(lm[2]):.4f}  (delta={float(lm[2])-float(wm[2]):+.4f})")
    print(f"  inst_iou: wheat={float(wm[3]):.4f}  ludvig={float(lm[3]):.4f}  (delta={float(lm[3])-float(wm[3]):+.4f})")
    print(f"  bnd_iou:  wheat={float(wm[4]):.4f}  ludvig={float(lm[4]):.4f}")
    print(f"  leakage:  wheat={float(wm[5]):.4f}  ludvig={float(lm[5]):.4f}")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
