#!/usr/bin/env python3
"""Aggregate per-view eval rows into a method CSV + combine wheat & ludvig into
comparison/quantitative_results.csv with a MEAN row each and a side-by-side table."""
import csv
import glob
import os

ROOT = "experiments/task2_ludvig_controlled/plot_461"
LUDVIG_ROWS = os.path.join(ROOT, "ludvig", "rows")
WHEAT_CSV = os.path.join(ROOT, "comparison", "wheat_results.csv")
COMP = os.path.join(ROOT, "comparison", "quantitative_results.csv")


def load_rows(pattern_tag):
    rows = []
    files = sorted(glob.glob(os.path.join(LUDVIG_ROWS, "*.csv")))
    for fp in files:
        with open(fp) as f:
            r = list(csv.reader(f))
        # skip header, take data row
        if len(r) >= 2 and r[1][0] == "ludvig":
            rows.append(r[1])
    return rows


def mean_row(tag, rows):
    n = len(rows)
    m = ["MEAN"]
    for i in (2, 3, 4, 5):
        m.append(round(sum(float(r[i]) for r in rows) / n, 6))
    return [tag] + m


# LUDVIG per-view -> ludvig_results.csv (with MEAN)
lud_rows = load_rows("ludvig")
lud_csv = os.path.join(ROOT, "comparison", "ludvig_results.csv")
with open(lud_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "cam", "fg_iou", "inst_iou", "boundary_iou", "leakage"])
    for r in lud_rows:
        w.writerow(r)
    w.writerow(mean_row("ludvig", lud_rows))

# Read wheat (already has MEAN)
wheat = []
with open(WHEAT_CSV) as f:
    wheat = list(csv.reader(f))
wheat_data = wheat[1:]  # header + rows

# Build combined quantitative_results.csv
with open(COMP, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "cam", "fg_iou", "inst_iou", "boundary_iou", "leakage"])
    for r in wheat_data:
        w.writerow(r)
    for r in lud_rows:
        w.writerow(r)
    w.writerow(mean_row("ludvig", lud_rows))

# Side-by-side summary table
def means(rows):
    n = len(rows)
    return [round(sum(float(r[i]) for r in rows)/n, 4) for i in (2, 3, 4, 5)]

w_mean = [r for r in wheat_data if r[1] == "MEAN"][0]
l_mean = mean_row("ludvig", lud_rows)
print("Per-view fg_iou LUDVIG:", [round(float(r[2]), 4) for r in lud_rows])
print(f"MEAN fg_iou:  wheat={float(w_mean[2]):.4f}  ludvig={float(l_mean[2]):.4f}")
print(f"MEAN inst_iou: wheat={float(w_mean[3]):.4f}  ludvig={float(l_mean[3]):.4f}")
print(f"MEAN bnd_iou:  wheat={float(w_mean[4]):.4f}  ludvig={float(l_mean[4]):.4f}")
print(f"MEAN leakage:  wheat={float(w_mean[5]):.4f}  ludvig={float(l_mean[5]):.4f}")
print(f"\nWrote: {lud_csv}\nWrote: {COMP}")
