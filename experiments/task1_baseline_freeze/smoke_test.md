# Task 1 — Read-Only Smoke Test Result

**Status: PASS**
**Date:** 2026-08-20
**Env used:** `wheat3dgs_ludvig` (python 3.9, torch 2.5.1+cu124, RTX A6000)
**Script:** `scripts/smoke_test.py`

## What was tested (Task 1 mandated: load + render 1 view)

All operations were strictly read-only. Under `torch.no_grad()`. NO `backward()`, `optimizer.step()`, densify, prune, camera-opt, mask-opt, or threshold-search.

### Test view
`FPWW036_SR0461_FIP2_cam_11` (a test-view camera: id suffix `11` > 10 → test split per `dataset_readers.py:181-193`).

## Loaded assets

| Asset | Source (frozen) | Result |
|---|---|---|
| RGB image | `dataset/plot_461/images/FPWW036_SR0461_FIP2_cam_11.png` | 4095×2996, mode RGB ✓ |
| Camera | COLMAP `dataset/plot_461/sparse/0/images.txt` + `cameras.txt` | R (3×3), T (3,), FovX=0.3989, FovY=0.2936 |
| Camera matrix | `Camera(...)` from `utils/camera_util.py:loadCam` | `world_view_transform` (4×4), `projection_matrix` (4×4), `camera_center` = (0.1980, 0.2034, −0.2444) (normalized) |
| YOLO bboxes | `dataset/plot_461/bboxes/FPWW036_SR0461_FIP2_cam_11.pt` | `torch.Size([61, 4])` (float64 xyxy) |
| SAM masks | `dataset/plot_461/masks/FPWW036_SR0461_FIP2_cam_11_000..060.png` | 61 instance masks, L-mode, 4095×2996 |
| Frozen Gaussian | `output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply` | N = 2,207,672 × 63 props; loaded via `scene/gaussian_model.py:GaussianModel.load_ply` (order-preserving) |

## Render (read-only forward only)
- Renderer: `gaussian_renderer/__init__.py:render()` (vanilla, `convert_SHs_python=False`, `compute_cov3D_python=False`).
- Background: `torch.zeros(3)` (black).
- Output: `{"render": tensor}` → shape **(3, 2996, 4095)**, dtype float32, device cuda:0.
- No gradient computation. No model state written.

## Gaussian integrity gate (CRITICAL — Task 1 forbid modifying the frozen checkpoint)

| | sha256 |
|---|---|
| before smoke test | `34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9` |
| after smoke test  | `34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9` |
| recorded baseline | `34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9` |

**sha256 before == sha256 after == recorded** → the frozen Gaussian PLY is byte-for-byte unchanged by loading + rendering. Task 1 freeze integrity holds.

## Verdict
**SMOKE TEST PASS** — frozen plot_461 baseline RGB/camera/Gaussian/YOLO-SAM pipeline is loadable and renderable in read-only mode without altering any frozen asset.

## Output artifact
`experiments/task1_baseline_freeze/smoke_test_out.json` (machine-readable rollup).
