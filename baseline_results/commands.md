# plot_461 vanillla baseline — exact commands used

Reproduction of the Wheat3DGS paper's vanilla 3D-GS baseline for plot_461.
Constraints honored: no changes to loss / training params / train-test split /
`iou_threshold=0.6` / `exp_name=run1` / `resolution=1`.

Environment: conda `wheat3dgs` (torch 2.5.1+cu124), GPU1 (`CUDA_VISIBLE_DEVICES=1`).

Path shorthand used below:
- `SRC=/data/fj/新课题-结合wheat3dgs和高斯压缩/dataset/plot_461`
- `MDL=/data/fj/新课题-结合wheat3dgs和高斯压缩/output/vanilla_baseline/plot_461`
- `LOG=/data/fj/新课题-结合wheat3dgs和高斯压缩/baseline_results/logs/plot_461`

## Stage 1 — Train (vanilla 3D-GS, 15000 iters)
```
python -u train_vanilla_3dgs.py -s "$SRC" -m "$MDL" --resolution 1 --eval
```
Output: `$MDL/point_cloud/iteration_15000/point_cloud.ply` (556 MB, 2207672 vertices).
Duration ~20:04 → 21:20 (2026-08-18).

## Stage 2 — Render test views
```
python -u render.py -s "$SRC" -m "$MDL" --resolution 1 --eval --iteration 7000
```
Output: `$MDL/test/ours_7000/renders/*.png` (6 test views).

## Stage 3 — RGB metrics
```
python -u metrics.py -m "$MDL"
```
Output: `$MDL/results.json` — SSIM 0.566, PSNR 18.74, LPIPS 0.389.

## Stage 4 — FlashSplat 3D segmentation (same as paper)
```
python -u run_3d_seg.py -s "$SRC" -m "$MDL" --resolution 1 --eval \
    --iou_threshold 0.6 --exp_name run1
```
Output: `$MDL/wheat-head/run1/` → `ply/` (406 wh_XXXX.ply), `count/` (258 .pt),
`2DSeg/`, `results.csv`, `gaussians.ply`. Duration ~21:45 → 03:27 (next day).

## Stage 5 — 360° field render (also emits `all_counts.pth`)
```
python -u render_360.py -s "$SRC" -m "$MDL" --render_type field --exp_name run1 \
    --n_frames 200 --framerate 20 --elevation 45
```
Output: `$MDL/wheat-head/run1/wheat_field_360.mp4`, `all_counts.pth` (2.0 GB).

## Stage 6 — compatibility symlink (eval expects `.pt`)
```
cd $MDL/wheat-head/run1 && ln -sf all_counts.pth all_counts.pt
```

> **NOTE (recovery):** the `all_counts.pth` written by Stage 5 was truncated at
> 2,147,480,700 bytes (~2^31); its ZIP64 central directory points past EOF, so
> `torch.load(..., .pt)` failed with "not a ZIP archive". The tensor it should
> hold is float32[259, 2207672] = 2.287 GB. `eval_wheatgs.py --load_counts` was
> therefore re-run **without** `--load_counts`, which recomputes the identical
> tensor from the 30 train views via `opt_w_masks` (no semantic change).

## Stage 7 — 2D segmentation eval on novel views (RECOMPUTE path)
```
python -u eval_wheatgs.py -s "$SRC" -m "$MDL" --exp_name run1 --skip_train
```
Output: `$MDL/test/segmentation/*.png` (6), `$MDL/test/overlay/*.png`.

## Stage 8 — 360° per-head videos
```
python -u render_360.py -s "$SRC" -m "$MDL" --render_type head --exp_name run1 \
    --n_frames 100 --framerate 10 --elevation 30
```
Output: `$MDL/wheat-head/run1/wheat_head_360/*.mp4` (258).

## Stage 9 — Quantitative segmentation metrics
```
python -u scripts/compute_seg_metrics.py --model_path "$MDL" \
    --gt_masks_dir "$SRC/masks" --images_dir "$SRC/images" \
    --plot_id 461 --output baseline_results/seg_metrics_plot_461.csv
```
Output: `baseline_results/seg_metrics_plot_461.csv` (392 rows).

## Stage 10 — Phenotyping (wheatheadsmorphology)
```
cd $CODE/wheatheadsmorphology
python main.py -c baseline_results/phenotype_configs/plot_461.yaml
```
Output: `baseline_results/phenotyping/plot_461/ply_*_traits.xlsx` (406 rows).

> **Patches applied (no algorithm change):**
> 1. `wheatheadsmorphology/pipeline.py` lines 147-151: `int(file_path.stem)` on
>    `wh_XXXX[_variant].ply` crashed. Now extracts the numeric run via regex,
>    falling back to a stable md5 int strip — matches the code's existing
>    non-integer `file_id` support further down. (hashlib import added.)
> 2. `scripts/aggregate_baseline_results.py`: same `int(fid)` bug when mapping
>    xlsx `file_id` (`wh_0019`) back to `wh_XXXX.ply`; fixed with the same
>    numeric-run regex (added `re` import).

## Aggregation
```
python -u scripts/aggregate_baseline_results.py
```
Writes `baseline_results/baseline_{rgb_metrics,instances,all_counts,
segmentation_metrics,phenotypes_all_plots,summary}.csv`.