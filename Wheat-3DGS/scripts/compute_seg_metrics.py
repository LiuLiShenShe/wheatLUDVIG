#!/usr/bin/env python3
"""
Standalone quantitative segmentation metric extractor.
Post-hoc (no core Wheat3DGS modification).
Compares eval_wheatgs test/segmentation masks against GT SAM masks.
"""
import argparse, glob, os, sys
import numpy as np

def load_mask(path):
    from PIL import Image
    with Image.open(path) as img:
        return np.array(img) > 0 if img.mode == 'L' else np.array(img.convert('L')) > 0

def calculate_seg_iou(pred, gt):
    intersection = np.logical_and(pred, gt)
    union = np.logical_or(pred, gt)
    return float(np.sum(intersection) / np.sum(union)) if np.sum(union) > 0 else 0.0

def calculate_precision(pred, gt):
    intersection = np.logical_and(pred, gt)
    return float(np.sum(intersection) / np.sum(pred)) if np.sum(pred) > 0 else 0.0

def calculate_recall(pred, gt):
    intersection = np.logical_and(pred, gt)
    return float(np.sum(intersection) / np.sum(gt)) if np.sum(gt) > 0 else 0.0

def main():
    parser = argparse.ArgumentParser(description="Compute segmentation metrics: pred (2DSeg) vs GT (masks/)")
    parser.add_argument("--model_path", required=True, help="Model output dir (e.g. output/vanilla_baseline/plot_461)")
    parser.add_argument("--gt_masks_dir", required=True, help="GT masks dir (e.g. dataset/plot_461/masks)")
    parser.add_argument("--images_dir", required=True, help="Images dir for camera name resolution")
    parser.add_argument("--plot_id", required=True, help="Plot ID (e.g. 461)")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    # Find 2DSeg files for test cameras (cam_11, cam_12)
    seg2d_dir = os.path.join(args.model_path, "wheat-head", "run1", "2DSeg")
    if not os.path.isdir(seg2d_dir):
        print(f"ERROR: 2DSeg dir not found: {seg2d_dir}")
        sys.exit(1)

    seg_files = sorted(glob.glob(os.path.join(seg2d_dir, "*.pt")))
    # Filter to test cameras only (cam index > 10)
    test_seg_files = []
    for f in seg_files:
        basename = os.path.basename(f).replace(".pt", "")
        try:
            cam_idx = int(basename.split("_")[-1])
            if cam_idx > 10:
                test_seg_files.append(f)
        except (ValueError, IndexError):
            continue

    if not test_seg_files:
        print(f"ERROR: No test camera 2DSeg files found in {seg2d_dir}")
        sys.exit(1)

    print(f"Found {len(test_seg_files)} test camera 2DSeg files")
    results = []

    for seg_path in test_seg_files:
        import torch
        cam_name = os.path.basename(seg_path).replace(".pt", "")
        seg_2d = torch.load(seg_path, weights_only=False).cpu()
        head_ids = torch.unique(seg_2d).tolist()

        # Load all GT masks for this camera
        gt_mask_files = sorted(glob.glob(os.path.join(args.gt_masks_dir, f"{cam_name}_*.png")))
        if not gt_mask_files:
            print(f"  WARNING: No GT masks for {cam_name}, skipping")
            continue

        # For foreground (all wheat heads vs background) — overall metric
        fg_pred = (seg_2d > 0).numpy()
        # Union of all GT masks = foreground GT
        fg_gt = np.zeros_like(fg_pred, dtype=bool)
        for gt_path in gt_mask_files:
            fg_gt |= load_mask(gt_path)[:fg_gt.shape[0], :fg_gt.shape[1]]

        if not np.any(fg_pred) and not np.any(fg_gt):
            continue

        fg_iou = calculate_seg_iou(fg_pred, fg_gt)
        fg_prec = calculate_precision(fg_pred, fg_gt)
        fg_rec = calculate_recall(fg_pred, fg_gt)
        fg_f1 = 2*fg_prec*fg_rec/(fg_prec+fg_rec) if (fg_prec+fg_rec)>0 else 0.0

        results.append({
            "plot_id": f"plot_{args.plot_id}",
            "camera_name": cam_name,
            "instance_id": "ALL",
            "precision": round(fg_prec, 6),
            "recall": round(fg_rec, 6),
            "iou": round(fg_iou, 6),
            "f1": round(fg_f1, 6),
        })

        # Per-head metrics: for each head ID, find best-matching GT mask
        for head_id in head_ids:
            if head_id == 0:
                continue
            head_mask = (seg_2d == head_id).numpy()
            if not np.any(head_mask):
                continue

            best_iou = 0.0
            best_gt = None
            for gt_path in gt_mask_files:
                gt_mask = load_mask(gt_path)[:head_mask.shape[0], :head_mask.shape[1]]
                iou = calculate_seg_iou(head_mask, gt_mask)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt_mask

            if best_gt is not None and best_iou > 0.05:
                prec = calculate_precision(head_mask, best_gt)
                rec = calculate_recall(head_mask, best_gt)
                f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
                results.append({
                    "plot_id": f"plot_{args.plot_id}",
                    "camera_name": cam_name,
                    "instance_id": f"{int(head_id):04d}",
                    "precision": round(prec, 6),
                    "recall": round(rec, 6),
                    "iou": round(best_iou, 6),
                    "f1": round(f1, 6),
                })

        print(f"  {cam_name}: {len(head_ids)-1} heads, fg_iou={fg_iou:.4f}")

    # Write CSV
    with open(args.output, 'w') as f:
        f.write("plot_id,camera_name,instance_id,precision,recall,iou,f1\n")
        for r in results:
            f.write(f"{r['plot_id']},{r['camera_name']},{r['instance_id']},{r['precision']},{r['recall']},{r['iou']},{r['f1']}\n")

    print(f"Wrote {len(results)} rows to {args.output}")

if __name__ == "__main__":
    main()
