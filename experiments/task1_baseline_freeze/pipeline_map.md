# Wheat-3DGS plot_461 Pipeline Map — function-level (read-only)

All paths are relative to `/data/fj/wheat3dgs结合LUDVIG/Wheat-3DGS`. Line numbers = current file lines.

## Full pipeline (RGB → phenotyping)

```
 dataset/plot_461/{images,sparse,bboxes,masks}
            │
            ▼
 Scene / dataset_readers.py  (COLMAP load + train/test split)
            │
            ▼
 GaussianModel.load_ply  (frozen point_cloud/iteration_15000/point_cloud.ply)
            │
      ┌─────┴─────┐
      ▼           ▼
   render()   flashsplat_render()
  (vanilla)    (with gt_mask → used_count)
      │           │
      │           ▼
      │   multi_instance_opt  (2D-mask → 3D soft score argmax)
      │           │
      │           ▼
      │   reset_label  (commit _which_object)
      │           │
  metrics.py   │
  (PSNR/SSIM/   │
   LPIPS)       ▼
      │   per-head wh_XXXX.ply + count/*.pt + 2DSeg + gaussians.ply
      │           │
      │           ▼
      │   render_360.py  (field/head 360 videos; field re-runs lifting)
      │           │
      │           ▼
      │   eval_wheatgs.py  (project 3D labels → 2D test views)
      │           │
      ▼           ▼
 phenotyping  seg metrics.py  (2DSeg vs GT SAM masks → precision/recall/IoU)
 wheatheadsmorphology
 (traits.xlsx)
```

## Function-level mapping

| Step | File | Function | Input | Output |
|---|---|---|---|---|
| Train/seg entry | run_3d_seg.py:394–407 | main() (argparse) | -s/-m/--resolution/--eval/--iou_threshold/--exp_name/--load_iteration | dispatches to training() |
| Driver | run_3d_seg.py:182–392 | training(...) | model_path, opt, pipe, load_iteration, exp_name, iou_threshold | out dirs, results.csv, per-head PLYs, counts, gaussians.ply |
| Load frozen GS | run_3d_seg.py:197–204, scene/__init__.py:93–96 | Scene.load_ply → readColmapSceneInfo + load_ply(iteration_N) | point_cloud/iteration_15000/point_cloud.ply | GaussianModel tensors (2,207,672 G) |
| Load COLMAP cams | scene/dataset_readers.py:150–202 | readColmapSceneInfo(path, images, eval) | sparse/0/{cameras,images,points3D}.{bin,txt} | SceneInfo.train_cameras / test_cameras (sorted by image_name) |
| Split rule | scene/dataset_readers.py:181–193 | (inline, eval=True) | image_name suffix `cam_NN` | cam_NN>10 → test (6); ≤10 → train (30) |
| RGB load | scene/dataset_readers.py:104 | Image.open(image_path) | dataset/plot_461/images/*.png | tensor → Camera.original_image |
| YOLO bbox load | scene/dataset_readers.py:106–121 | (inline) | bboxes/<img>.pt | Camera.bbox_path |
| SAM mask load | scene/dataset_readers.py:121, run_3d_seg.py:223–232 | glob `masks/<base>_*.png` | masks/<base>_NNN.png | Camera.mask_paths |
| Height pre-filter | run_3d_seg.py:207–209 | pts_filter (z<mean) | gaussian xyz | bool mask (gaussians below mean height) |
| 2D→3D lift score | run_3d_seg.py:74–105 | opt_label_w_seg(...) | cam, mask PNG, gt_mask | used_count → all_counts |
| CUDA score kernel | submodules/flashsplat-rasterization/cuda_rasterizer/forward.cu:270–418 | renderCUDA | gt_mask (per-pixel obj id), per-Gaussian alpha*T | used_count[obj_id*P+g] += alpha*T |
| used_count alloc | submodules/flashsplat-rasterization/.../rasterize_points.cu:76 | (kernel) | (num_obj+1, P) | [P = num_gaussians] |
| Render call | gaussian_renderer/__init__.py:109 | flashsplat_render(...) | gt_mask, used_mask, unique_label, obj_num | dict incl. used_count (obj_num×P) |
| Label argmax | run_3d_seg.py:54–72; utils/wheatgs_helper.py:68–86 | multi_instance_opt(all_contrib, gamma) | all_counts (obj_num×P) | all_obj_labels (bool, obj_num×P) |
| Label commit | run_3d_seg.py:107–114, scene/gaussian_model.py:465–506 | counts_to_obj_labels / reset_label | all_counts, obj_used_mask | _which_object int per Gaussian |
| Multi-view match | run_3d_seg.py:116–172 | find_match(...) | other cams, obj_used_mask, iou_threshold | matched cams + mask paths |
| IoU helper | utils/wheatgs_utils.py:45–103 | get_bbox_from_mask/is_overlapping/calculate_seg_iou | masks/bboxes | xyxy box, bool, IoU |
| Per-head prune+save | run_3d_seg.py:329–347 | prune_points → save_ply | gaussians obj subset | whisker wh_XXXX.ply (+gaussians.ply) |
| count save | run_3d_seg.py:353–357 | torch.save(all_counts.cpu(), count/XXXX.pt) | all_counts | [P] tensor per head |
| 2DSeg save | run_3d_seg.py:361–377 | torch.save(...) | 2D label tensor | 2DSeg/<img>.pt |
| Eval render (novel) | eval_wheatgs.py:66–128 | render_set/render_sets + opt_w_masks | all_obj_labels | test/{segmentation,overlay}/*.png |
| 360 field video | render_360.py:139–188 | render_wheat_field | re-runs lifting | wheat_field_360.mp4 + all_counts.pth |
| 360 head videos | render_360.py:71–137 | render_wheat_head | wh_XXXX.ply | wheat_head_360/*.mp4 (258) |
| Vanilla render | render.py:24–49 | render_set/render_sets | model | test/ours_7000/{renders,gt}/*.png (6) |
| RGB metrics | metrics.py:36–93 | evaluate | renders vs gt | results.json (SSIM/PSNR/LPIPS) |
| Seg metrics | scripts/compute_seg_metrics.py:28–138 | main | 2DSeg/*.pt vs masks | seg_metrics_plot_461.csv |
| Aggregate | scripts/aggregate_baseline_results.py:50–249 | main | all results | 6 baseline_*.csv |
| Phenotyping | wheatheadsmorphology/main.py:133–148 → pipeline.py:36–196 | run_pipeline | wh_XXXX.ply + config.yaml | *_traits.xlsx (406 rows) |

## Current Wheat lifting backend (the part Task 2 swaps)

```
 2D YOLO-SAM mask   (dataset/plot_461/masks/<img>_NNN.png)
        ↓
 flashsplat_render (gaussian_renderer/__init__.py:109)    ← inverse render: alpha·T → used_count
        ↓  (soft per-Gaussian contribution, shape [num_obj+1, P])
 all_counts += used_count                                  (run_3d_seg.py:95–97)
        ↓
 multi_instance_opt (run_3d_seg.py:54–72)  ← L2-normalize [sum-other, this], argmax
        ↓  (hard assignment: Gaussian i → object id or background)
 reset_label (scene/gaussian_model.py:465–506)  ← commit _which_object
        ↓
 gaussians.ply / wh_XXXX.ply  (with which_object field)
        ↓
 phenotyping (wheatheadsmorphology) → traits.xlsx
```

## Task 2 allowed replacement boundary (read-only statement of intent)

KEEP UNCHANGED (same bytes/inputs):
- RGB (dataset/plot_461/images/*.png)
- cameras (COLMAP sparse/0, train/test split rule)
- Gaussian cloud (sha256 34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9)
- YOLO bboxes + SAM masks (dataset/{bboxes,masks})

SWAP:
- "mask → Gaussian lifting" backend: Wheat's flashsplat alpha·T + multi_instance_opt  →  LUDVIG `utils/solver.py:uplifting` (weighted feature aggregation) + graph diffusion.

KEEP (downstream): rendering/visualization/evaluation scripts (`render_360.py` field mode, `eval_wheatgs.py`, `compute_seg_metrics.py`, `wheatheadsmorphology`) so that the COMPARE stage has identical evaluation semantics on the two labeling backends.
