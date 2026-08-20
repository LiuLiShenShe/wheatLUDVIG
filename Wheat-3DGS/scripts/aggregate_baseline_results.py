#!/usr/bin/env python3
"""
Aggregate all per-plot baseline results into summary CSVs.

Reads:
  - output/vanilla_baseline/plot_XXX/results.json          (PSNR/SSIM/LPIPS)
  - output/vanilla_baseline/plot_XXX/wheat-head/run1/results.csv (instances)
  - output/vanilla_baseline/plot_XXX/wheat-head/run1/count/*.pt   (counts)
  - baseline_results/seg_metrics_plot_XXX.csv               (seg metrics)
  - baseline_results/phenotyping/plot_XXX/*_traits.xlsx     (phenotypes)

Writes:
  - baseline_results/baseline_rgb_metrics.csv
  - baseline_results/baseline_instances.csv
  - baseline_results/baseline_all_counts.csv
  - baseline_results/baseline_segmentation_metrics.csv
  - baseline_results/baseline_phenotypes_all_plots.csv
  - baseline_results/baseline_summary.csv
"""
import csv, glob, json, os, sys, math, re

PROJ = "/data/fj/新课题-结合wheat3dgs和高斯压缩"
OUT_BASE = os.path.join(PROJ, "output", "vanilla_baseline")
BR = os.path.join(PROJ, "baseline_results")
PLOTS = ["461", "462", "463", "464", "465", "466", "467"]
PLOT_NAMES = [f"plot_{p}" for p in PLOTS]

os.makedirs(BR, exist_ok=True)

def safe(fn, default):
    try:
        return fn()
    except Exception:
        return default

def gaussian_count_from_ply(ply_path):
    """Read element vertex count from PLY header."""
    try:
        with open(ply_path, "rb") as f:
            for _ in range(15):
                line = f.readline().decode("latin-1").strip()
                if line.startswith("element vertex"):
                    return int(line.split()[-1])
                if line == "end_header":
                    break
    except Exception:
        pass
    return None

def main():
    rgb_rows, inst_rows, count_rows, seg_rows, pheno_rows = [], [], [], [], []
    summary_rows = []

    for plot in PLOTS:
        plot_name = f"plot_{plot}"
        mdl = os.path.join(OUT_BASE, plot_name)
        whead = os.path.join(mdl, "wheat-head", "run1")
        print(f"Processing {plot_name}...")

        # ---- RGB metrics ----
        psnr = ssim = lpips = None
        gs_count = None
        ply_size_mb = None
        results_json = os.path.join(mdl, "results.json")
        if os.path.exists(results_json):
            try:
                d = json.load(open(results_json))
                # structure: {"test/ours_7000": {"PSNR": .., "SSIM": .., "LPIPS": ..}}
                for method, m in d.items():
                    if isinstance(m, dict) and "PSNR" in m:
                        psnr = m["PSNR"]; ssim = m["SSIM"]; lpips = m["LPIPS"]
                        break
            except Exception as e:
                print(f"  WARN: results.json parse failed: {e}")
        # Gaussian count from final PLY
        final_ply = os.path.join(mdl, "point_cloud", "iteration_15000", "point_cloud.ply")
        if os.path.exists(final_ply):
            gs_count = gaussian_count_from_ply(final_ply)
            ply_size_mb = round(os.path.getsize(final_ply) / 1e6, 2)

        rgb_rows.append([plot_name, psnr, ssim, lpips, gs_count, ply_size_mb])

        # ---- Instances ----
        inst_csv = os.path.join(whead, "results.csv")
        num_heads = 0
        total_inst_ply_mb = 0.0
        num_count_files = 0
        if os.path.exists(inst_csv):
            with open(inst_csv) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    hid = row.get("id", "")
                    num_heads += 1
                    ply_path = os.path.join(whead, "ply", f"wh_{hid}.ply")
                    ply_size = os.path.getsize(ply_path) if os.path.exists(ply_path) else 0
                    total_inst_ply_mb += ply_size / 1e6
                    ngs = row.get("num_GS", "")
                    inst_rows.append([plot_name, hid, ply_path,
                                      ngs, ply_size])
        # count files
        count_dir = os.path.join(whead, "count")
        if os.path.isdir(count_dir):
            num_count_files = len(glob.glob(os.path.join(count_dir, "*.pt")))
            for cf in sorted(glob.glob(os.path.join(count_dir, "*.pt"))):
                fname = os.path.basename(cf)
                shape = dtype = None
                try:
                    import torch
                    t = torch.load(cf, map_location="cpu", weights_only=False)
                    shape = str(tuple(t.shape))
                    dtype = str(t.dtype)
                except Exception:
                    pass
                count_rows.append([plot_name, fname.replace(".pt", ""), cf, shape, dtype])

        # ---- Segmentation metrics ----
        seg_csv = os.path.join(BR, f"seg_metrics_plot_{plot}.csv")
        if os.path.exists(seg_csv):
            with open(seg_csv) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    seg_rows.append([plot_name] + [row.get(k, "") for k in
                        ("camera_name", "instance_id", "precision", "recall", "iou", "f1")])

        # ---- Phenotypes ----
        pheno_dir = os.path.join(BR, "phenotyping", plot_name)
        xlsx_files = glob.glob(os.path.join(pheno_dir, "*_traits.xlsx"))
        pheno_rows_for_plot = []
        valid_pheno = 0
        mean_len = mean_wid = mean_vol = 0.0
        if xlsx_files:
            try:
                import openpyxl
                wb = openpyxl.load_workbook(xlsx_files[0])
                ws = wb.active
                headers = [c.value for c in ws[1]]
                for r in ws.iter_rows(min_row=2, values_only=True):
                    rowd = dict(zip(headers, r))
                    if rowd.get("file_id") is None:
                        continue
                    length = rowd.get("length")
                    width = rowd.get("width")
                    volume = rowd.get("volume")
                    if all(v is not None for v in (length, width, volume)):
                        valid_pheno += 1
                        mean_len += float(length)
                        mean_wid += float(width)
                        mean_vol += float(volume)
                    # source ply mapping (fid may be '0019' or 'wh_0019' / 'wh_0019_a')
                    fid = rowd.get("file_id")
                    m = re.search(r"(\d{3,6})", str(fid))
                    _num = m.group(1) if m else "0000"
                    src_ply = os.path.join(whead, "ply", f"wh_{int(_num):04d}.ply")
                    pheno_rows.append([
                        plot_name, fid,
                        rowd.get("X"), rowd.get("Y"), rowd.get("Z"),
                        length, width, volume,
                        rowd.get("curvature"), rowd.get("inclination"),
                        src_ply, None  # num_gaussians filled below
                    ])
                    pheno_rows_for_plot.append(fid)
            except Exception as e:
                print(f"  WARN: phenotype xlsx parse failed: {e}")

        if valid_pheno > 0:
            mean_len /= valid_pheno
            mean_wid /= valid_pheno
            mean_vol /= valid_pheno

        # ---- Summary row ----
        seg_means = {"precision": None, "recall": None, "iou": None}
        if os.path.exists(seg_csv):
            vals = {"precision": [], "recall": [], "iou": []}
            with open(seg_csv) as f:
                for row in csv.DictReader(f):
                    for k in vals:
                        try:
                            vals[k].append(float(row[k]))
                        except Exception:
                            pass
            for k in vals:
                if vals[k]:
                    seg_means[k] = round(sum(vals[k]) / len(vals[k]), 4)

        summary_rows.append({
            "plot": plot_name,
            "status": "PASS" if (os.path.exists(results_json) and num_heads > 0) else "FAILED",
            "train_images": 30,
            "test_images": 6,
            "gaussian_count": gs_count,
            "vanilla_ply_size_mb": ply_size_mb,
            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips,
            "num_wheat_heads": num_heads,
            "total_instance_ply_size_mb": round(total_inst_ply_mb, 2),
            "num_all_counts_files": num_count_files,
            "num_valid_phenotype_instances": valid_pheno,
            "mean_length": round(mean_len, 4) if valid_pheno else None,
            "mean_width": round(mean_wid, 4) if valid_pheno else None,
            "mean_volume": round(mean_vol, 6) if valid_pheno else None,
            "training_time": None,
            "segmentation_time": None,
            "phenotyping_time": None,
            "seg_precision": seg_means["precision"],
            "seg_recall": seg_means["recall"],
            "seg_iou": seg_means["iou"],
        })

    # ---- Write CSVs ----
    def write_csv(path, headers, rows):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)
        print(f"  Wrote {len(rows)} rows -> {path}")

    write_csv(os.path.join(BR, "baseline_rgb_metrics.csv"),
              ["plot", "psnr", "ssim", "lpips", "gaussian_count", "ply_size_mb"], rgb_rows)
    write_csv(os.path.join(BR, "baseline_instances.csv"),
              ["plot", "instance_id", "ply_path", "num_gaussians", "ply_size_bytes"], inst_rows)
    write_csv(os.path.join(BR, "baseline_all_counts.csv"),
              ["plot", "instance_id", "file", "tensor_shape", "dtype"], count_rows)
    write_csv(os.path.join(BR, "baseline_segmentation_metrics.csv"),
              ["plot", "camera_name", "instance_id", "precision", "recall", "iou", "f1"], seg_rows)
    write_csv(os.path.join(BR, "baseline_phenotypes_all_plots.csv"),
              ["plot", "instance_id", "centroid_x", "centroid_y", "centroid_z",
               "length", "width", "volume", "curvature", "inclination",
               "source_ply", "num_gaussians"], pheno_rows)

    sum_headers = ["plot", "status", "train_images", "test_images",
                   "gaussian_count", "vanilla_ply_size_mb",
                   "psnr", "ssim", "lpips",
                   "num_wheat_heads", "total_instance_ply_size_mb",
                   "num_all_counts_files", "num_valid_phenotype_instances",
                   "mean_length", "mean_width", "mean_volume",
                   "training_time", "segmentation_time", "phenotyping_time",
                   "seg_precision", "seg_recall", "seg_iou"]
    with open(os.path.join(BR, "baseline_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_headers)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    print(f"  Wrote {len(summary_rows)} rows -> baseline_summary.csv")

    print("\n=== Aggregation complete ===")

if __name__ == "__main__":
    main()
