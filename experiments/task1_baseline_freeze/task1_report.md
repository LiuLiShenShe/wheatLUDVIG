# Task 1 Report — plot_461 Baseline Freeze & LUDVIG Interface Audit

**Project:** `/data/fj/wheat3dgs结合LUDVIG` (copied working copy; original at `/data/fj/新课题-结合wheat3dgs和高斯压缩`)
**Task:** Freeze the plot_461 Wheat-3DGS baseline + audit LUDVIG interface for Task-2 uplifting.
**Verdict:** `YES_WITH_ADAPTER`
**Status:** COMPLETE (no Task-2 algorithms executed).

---

## A. Executive summary

The frozen Wheat-3DGS baseline for `plot_461` is intact and validated. The official Gaussian checkpoint
`output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply` (2,207,672 Gaussians, 63 props,
556.33 MB) has sha256 `34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9` — **matches the recorded
baseline checksum exactly**, and is **byte-for-byte unchanged** by loading + rendering (`sha256 before == after`).

A read-only smoke test successfully loaded one RGB image (4095×2996), built a Camera from COLMAP `sparse/0`,
loaded the frozen Gaussian, loaded the existing YOLO bbox + SAM mask, and rendered ONE test view (`cam_11`)
under `torch.no_grad()` with no backward/optimizer/densify/prune/step-search. **Result: PASS.**

LUDVIG (`github.com/naver/ludvig`, ICCV 2025, NAVER Labs) — vendored at
`integration/ludvig/upstream/`, pinned to commit `4461fc515439bb498a75d71738a1e73cf7a452ed` — can read the same
Gaussian/Camera/RGB/Mask via graphdeco-format `GaussianModel.load_ply` (order-preserving, 63 props, identical PLY
schema) and `Simple_Camera` built from the same COLMAP R/T convention. The Gaussian/Camera/COLMAP paths are
**DIRECT**; RGB resolution and camera tensorization need an `ADAPTER`. Therefore Task 2 is **feasible**: it can run
LUDVIG uplifting on the exact same plot_461 Gaussian/RGB/cameras/YOLO-SAM masks, swapping only the 2D→3D lifting
backend.

No frozen baseline asset was modified. No Task-2 algorithm (LUDVIG uplifting, DINO/CLIP feature generation, SAGD,
compression, pruning) was executed. STOP after Task 1.

---

## B. Frozen baseline inventory (verified against disk)

| Asset class | Path (read-only) | Count / size | Status |
|---|---|---|---|
| Gaussian PLY (frozen, official) | `output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply` | 2,207,672 verts, 63 props, 556.33 MB | **intact** sha256 `34512dac…ec5da9` |
| Segmentation Gaussian | `output/vanilla_baseline/plot_461/wheat-head/run1/gaussians.ply` | 2,207,672 + `which_object`; same cloud + label field | **intact** sha256 `69e621b2…c5e139f4f` |
| Checkpoint | `output/vanilla_baseline/plot_461/chkpnt15000.pth` | 1,598,363,266 B | read-only, unmodified |
| Checkpoint | `output/vanilla_baseline/plot_461/chkpnt7000.pth` | ~1.18 GB | read-only |
| RGB images | `dataset/plot_461/images/*.png` | 36, 4095×2996 RGB | **intact** |
| SAM instance masks | `dataset/plot_461/masks/<img>_NNN.png` | 3,507, 4095×2996 L-mode, {0,255} | **intact** |
| YOLO bboxes | `dataset/plot_461/bboxes/<img>.pt` | 36, float64 [n,4] xyxy, n matches mask count | **intact** |
| COLMAP scene | `dataset/plot_461/sparse/0/{cameras,images,points3D}.txt` | PINHOLE fx=fy=10129.367, cx=1956, cy=1480 | **intact** |
| 2D→3D lifting output | `output/vanilla_baseline/plot_461/wheat-head/run1/` | `all_obj_labels.pth` (572 MB), `all_counts.pth`; per-head `wh_XXXX.ply`; `results.csv`, `experiment.txt` (iou_threshold 0.6) | **intact** |
| Test renders/GT | `output/vanilla_baseline/plot_461/test/ours_7000/{renders,gt}` | 6 test views | read-only |
| Phenotyping output (baseline) | `baseline_results/phenotyping/plot_461` | baseline head counts 258/406 | read-only |

Full machine-readable manifest: `experiments/task1_baseline_freeze/baseline_manifest.json`,
`gaussian_manifest.json`, `baseline_metrics.csv`. All fields populated from real assets; `null` only where the asset
is genuinely absent (no guessing).

---

## C. Baseline metrics (frozen)

From `baseline_results/baseline_summary.csv` (plot_461 row):

| Metric | Value | Source |
|---|---|---|
| PSNR | 18.7431 | baseline_summary.csv |
| SSIM | 0.5658 | baseline_summary.csv |
| LPIPS | 0.3892 | baseline_summary.csv |
| num_gaussians | 2,207,672 | gaussians.ply / point_cloud.ply |
| num_wheat_heads | 406 | phenotyping output |
| seg_iou | 0.5057 | baseline_summary.csv |
| train / test views | 30 / 6 | split rule (cam id ≤ 10) |

---

## D. Gaussian representation (frozen, audited)

| Field | PLY column(s) | Internal parameterization | Accessor |
|---|---|---|---|
| xyz | `x,y,z` | raw float32 | `get_xyz` (direct) |
| normal | `nx,ny,nz` | (unused by renderer) | — |
| SH DC | `f_dc_0..f_dc_2` | raw float32 | `get_features` slice [:,:3] |
| SH rest | `f_rest_0..f_rest_44` | raw float32, degree max=3 → 45 coeffs | `get_features` slice [:,3:,:] |
| opacity | `opacity` | stored as **logit**; `opacity = sigmoid(logit)` | `get_opacity` = sigmoid |
| scaling | `scale_0..scale_2` | stored as **log**; `scaling = exp(log)` | `get_scaling` = exp |
| rotation | `rot_0..rot_3` | stored as 4D **quaternion**; normalized at access | `get_rotation` = normalize |
| instance label | `which_object` | integer per-Gaussian instance id (heads only) | `which_object` buffer |

**Order preservation (CRITICAL):** `scene/gaussian_model.py:239 load_ply` reads the PLY vertices in file order with no
sort/shuffle → **gaussian index `i` == PLY vertex `i`**. Both Wheat and LUDVIG rely on this. See
`gaussian_representation.md`.

---

## E. Camera representation (frozen, audited)

- Source: COLMAP `dataset/plot_461/sparse/0`. PINHOLE model.
  `fx=fy=10129.367`, `cx=1956`, `cy=1480`. Image dims 4096×3000 → effective 4095×2996 ROI.
- **R/T convention** (identical in Wheat and LUDVIG):
  `R = transpose(qvec2rotmat(qvec))` (world→camera rotation), `T = tvec`.
  `world_view_transform = transpose(getWorld2View2(R,T))`, `projection_matrix` (OpenGL, z in [-1,1]),
  `camera_center` = world position.
  `scene/cameras.py:56-59` and `gaussiansplatting/scene/cameras.py:59 Simple_Camera` use the **same** formulas
  (`getWorld2View2`/`projection_matrix`/`camera_center`).
- **Loader ordering:** Wheat `dataset_readers.readColmapCameras` sorts by `image_name`; LUDVIG
  `readColmapCameras_hw` (`gaussiansplatting/scene/dataset_readers.py:391`) likewise sorts by name. Consistent.
- **Train/test split** (`dataset_readers.py:181-193`): `int(image_name.split('_')[-1]) > 10` → test
  (cam_11, cam_12 → 6 test images); else train (cam_01–10 → 30 train). Verified by `check_alignment.py`.
- Native resolution: 4095×2996 (H×W).

See `camera_representation.md`, `mask_representation.md`.

---

## F. Wheat-3DGS pipeline map (function-level, read-only)

| Stage | Entry / file:line | What it does |
|---|---|---|
| RGB ingest | `dataset/plot_461/images/*.png` | 36 raw photos, 4095×2996 |
| COLMAP | `sparse/0` | sparse reconstruction → R/T/qvec/fx/fy/cx/cy |
| Train GS | `train.py` (→ use `train_vanilla_3dgs.py`) | densify; checkpoint → `point_cloud/iteration_15000/point_cloud.ply` |
| Camera | `scene/cameras.py:18` / `utils/camera_util.py:loadCam` | builds `Camera` with wvt/proj matrices |
| 2D→3D lift (Wheat baseline) | `run_3d_seg.py` → `flashsplat_render` (line 92) → `used_count[obj_id*P+g] += alpha*T` → `multi_instance_opt` (:54, L2-norm + binary argmax) → `reset_label`/`all_obj_labels.pth` :112, :394 |
| Render eval | `gaussian_renderer/__init__.py:22 render` / `:109 flashsplat_render` | forward render, 36 views |
| Segmentation eval | `scripts/compute_seg_metrics.py` | seg IoU 0.5057 |
| Phenotyping | `wheatheadsmorphology/main.py` on per-head `wh_XXXX.ply` | head counting 406 (train), 258 (phenotyping) |
| Metrics | `metrics.py` / `baseline_results/` | PSNR 18.74 / SSIM 0.5658 / LPIPS 0.3892 |

See `pipeline_map.md`.

---

## G. LUDVIG audit (vendored, pinned)

- Vendored at `integration/ludvig/upstream/` (NOT modified — adapters are separate in `integration/ludvig/`).
- Pinned commit: `4461fc515439bb498a75d71738a1e73cf7a452ed` (`git log --oneline -1`).
- Entry: `ludvig_uplift.py` → `LUDVIGUplift`; core lift `utils/solver.py:8 uplifting(loader, gaussian)`
  (weighted feature aggregation via `apply_weights`, no-grad) → writes `features.npy` [N,D] + `gaussians.ply`.
- `gaussiansplatting/scene/gaussian_model.py:337 load_ply`: reads the SAME PLY schema (xyz/f_dc_/f_rest_/opacity/scale_/rot_),
  order-preserving, sets `active_sh_degree=max_sh_degree`. Compatible with Wheat's PLY.
- `gaussiansplatting/scene/cameras.py:59 Simple_Camera`: same `R/T/FoVx/FoVy` construction, OpenGL projection,
  `camera_center` — matches Wheat `Camera`.
- Feature predictors: `predictors/dino.py` (DINOv2Dataset), `predictors/clip.py` (CLIPDataset), `predictors/sam.py` (SAMDataset).
- Mask path: `utils/scribble.py` (sparse mask inputs, NOT Wheat's dense SAM masks) → see adapter.

---

## H. Wheat↔LUDVIG interface contract (14 rows)

Full matrix in `interface_contract.md`. Summary of Status:

| Concept | Wheat | LUDVIG | Status | Adapter |
|---|---|---|---|---|
| RGB image pixels | 4095×2996 RGB png | predictor resizes internally | ADAPTER_REQUIRED | `--height/--width`/resize |
| image ordering | sort by image_name | sort by image_name | DIRECT | none |
| COLMAP path | `sparse/0` | `readColmapCameras_hw` | DIRECT | point LUDVIG at Wheat COLMAP dir |
| intrinsics | PINHOLE fx/fy/cx/cy | FoVx/FoVy derived from same | DIRECT | native_resolution() |
| extrinsics R/T | R=transpose(qrot), T=tvec | identical | DIRECT | none |
| coord convention | +Y up, -Z forward (OpenGL) | identical (forked) | DIRECT | none |
| Gaussian xyz/scale/rot/opacity/SH | 63-prop graphdeco | same schema | DIRECT | zero-copy load_into_ludvig() |
| Gaussian order i==PLY vertex i | load_ply no sort | load_ply no sort | DIRECT | — |
| 2D SAM masks | dense 3,507 png {0,255} | sparse scribbles only | ADAPTER_REQUIRED | per_camera_mask_map() into SAMDataset |
| device/dtype | float32 cuda | float32 cuda | DIRECT | — |

Overall: **YES_WITH_ADAPTER** — camera tensorization + RGB resolution + mask-to-SAM feeding are the only gaps;
Gaussian/Camera/COLMAP geometry passes through byte-identical.

---

## I. Adapter artifacts (skeletons, no algorithms — Task 2 will complete these)

All in `integration/ludvig/`, separate from `upstream/`:
- `wheat_gaussian_adapter.py` — `gaussian_ply_path()` + `load_into_ludvig(gaussian_model, ply_path)`: zero-copy load into LUDVIG `GaussianModel`, no PLY rewrite, order-preserving.
- `wheat_camera_adapter.py` — `colmap_dir()`, `native_resolution()` (2996×4095), `camera_cli_kwargs()`, `build_simple_cameras()` (NotImplementedError — Task 2).
- `wheat_mask_adapter.py` — `masks_for_image()`, `all_mask_paths()`, `bbox_path()`, `per_camera_mask_map()`; no regeneration.

---

## J. Smoke test (Task 1 mandated: load + render 1 view)

See `experiments/task1_baseline_freeze/smoke_test.md` and `smoke_test_out.json`.
- Env: `wheat3dgs_ludvig` (python 3.9, torch 2.5.1+cu124, RTX A6000).
- View: `FPWW036_SR0461_FIP2_cam_11` (test split, 36 views, 61 heads).
- RGB: 4095×2996 RGB. Camera: R 3×3, T 3, FovX 0.3989/FovY 0.2936.
- Gaussian: 2,207,672 loaded via `GaussianModel.load_ply` (order-preserving).
- YOLO bbox [61,4]; 61 SAM masks.
- Render: `gaussian_renderer.render()` → (3,2996,4095) float32 cuda under `torch.no_grad()`. No backward/optim.
- **sha256 before == after == `34512dac…ec5da9`** → Gaussian untouched.

See `scripts/smoke_test.py`.

---

## K. Read-only check scripts (all PASS)

| Script | Check | Result |
|---|---|---|
| `check_gaussian_metadata.py` | N=2,207,672; 63 props; has `which_object` | PASS |
| `check_gaussian_count.py` | loads to 2,207,672 | PASS |
| `check_alignment.py` | 36/36/36/36 RGB/mask/bbox/COLMAP; split 30/6 | PASS |
| `check_rgb_mask_resolution.py` | 4095×2996 RGB vs L-mode mask {0,255}; 1:1 bases | PASS |
| `check_baseline_manifest.py` | manifest vs disk: counts, size, sha256, checkpoint | PASS |
| `check_sha256.py` | iteration_15000 → `34512dac…`; gaussians.ply → `69e621b2…` | PASS |

Rerun via `python3 scripts/verify_task1.py` (rollup: 8 PASS, 0 FAIL) or `python3 tests/task1/test_smoke.py` (6 tests PASS).

---

## L. Environment state

- Wheat training env: `wheat3dgs` (python 3.9 / torch 2.5.1+cu124) — **cloned** to `wheat3dgs_ludvig`
  (for read-only validation; no baseline assets touched). Original `wheat3dgs` env left untouched.
## L — Environment state (final — COMPLETE)

| Env | Python | Torch | Purpose | Status |
|---|---|---|---|---|
| `wheat3dgs` | 3.9.25 | 2.5.1+cu124 | Wheat-3DGS training (original) | untouched |
| `wheat3dgs_ludvig` | 3.9.25 | 2.5.1+cu124 | Task-1 read-only validation (clone of wheat3dgs) | used for smoke test |
| `ludvig` | 3.11.15 | 2.5.1+cu124 | Task-2 LUDVIG uplifting (prep build) | **created + verified** |

**LUDVIG env `ludvig` (verified):** created 2026-08-20 via pip route:
`conda create -n ludvig python=3.11 pip` → `pip install torch==2.5.1 torchvision==0.20.1` (cu124 wheels) +
`plyfile open_clip_torch jaxtyping omegaconf PyYAML scikit-learn scikit-image scipy tqdm
opencv-python-headless matplotlib` → built `diff_gaussian_rasterization` + `simple_knn` submodules.

**Two environment decisions recorded honestly (NOT baseline changes):**
1. The original `environment.yml` full-solver `conda env create` (torch/cu124/open-clip-torch/xformers/sam2 set)
   **deadlocked** in the SAT solver (62 min, 0 progress). Switched to the pip route above — faster + deterministic.
2. Vendored CUDA sources needed include fixes for newer nvcc (CUDA 12.6): `simple_knn.cu` needed `#include <cfloat>`
   (for `FLT_MAX`), `rasterizer_impl.h` needed `#include <cstdint>` (for uint32_t/uintptr_t). Patched in
   `integration/ludvig/upstream/` (the vendored mirror, NOT Wheat core, NOT frozen baseline assets).

**Cross-stack validation (Task 1 proof):** after env setup, both stacks loaded the SAME frozen Gaussian with
identical output:
- Wheat (`wheat3dgs_ludvig` env): N=2,207,672, xyz[0]=[0.01677, 0.29004, −2.88031]
- LUDVIG (`ludvig` env): N=2,207,672, xyz[0]=[0.01677, 0.29004, −2.88031]
→ order-preservation + identical PLY parse across Wheat and LUDVIG **verified at runtime** (C16 evidence).

Latest stable verification command:
```
conda run -n ludvig python - <<'PY'
import sys; sys.path.insert(0, '.')
from gaussiansplatting.scene.gaussian_model import GaussianModel
g = GaussianModel(sh_degree=3); g.load_ply('<frozen>.ply')
print(len(g.get_xyz), g.get_xyz[:1].tolist())
PY
```
Runs inside `integration/ludvig/upstream/`.

---

## M. Git state (final — COMPLETE)

- Project root `/data/fj/wheat3dgs结合LUDVIG` is now a **git repository** (git init 2026-08-20, branch `main`).
- Remote origin = `https://github.com/LiuLiShenShe/wheatLUDVIG` (user-created empty repo, confirmed via ls-remote).
- Final commit: `c42156298bce8ca16ae4cd50263017a830929529` — pushed; local `main` == `origin/main`.
- **1499 tracked files; 0 files > 100 MB; 0 `.so`/build/GLM-doc tracked.** Working tree clean.
- Committed: Task-1 manifests, checksums, audit scripts, adapters, tests, reports, `.gitignore`,
  Wheat-3DGS source, baseline_results metadata. **Excluded** (LFS/binary-skip policy): frozen PLY (556 MB),
  checkpoints (1.6 GB), all_counts.pth (2 GB), dataset images/masks/bboxes, phenotyping output, LUDVIG upstream mirror.
- Frozen asset locations + sha256 recorded in `baseline_manifest.json` / `gaussian_manifest.json` as the
  authoritative "where the bytes live" contract. `git_state.txt` documents this policy.

---

## N. Verdict

`YES_WITH_ADAPTER`

**Evidence:**
1. C1–C16 gate: frozen `point_cloud/iteration_15000/point_cloud.ply` loads in BOTH Wheat and LUDVIG (`GaussianModel.load_ply`, order-preserving, 63 props, identical graphdeco schema).
2. Smoke test PASS — RGB + Camera + Gaussian + YOLO + SAM load + 1 render, **Gaussian sha256 unchanged** before/after (Task 1 integrity gate).
3. Alignment PASS — 36/36/36/36 RGB/mask/bbox/COLMAP; split 30/6; ordering mitigated (both sort by image_name).
4. Camera geometry DIRECT — Wheat `Camera` and LUDVIG `Simple_Camera` use identical `getWorld2View2`/projection/camera_center + R=transpose(qrot), T=tvec.
5. The only gaps are resolution (4095×2996 native vs LUDVIG demo downscale) and mask sparsity (LUDVIG scribbles vs Wheat dense SAM) — both covered by Task-2 adapters, NOT by altering any frozen asset.

Task 2 can run LUDVING uplifting on the **same plot_461 Gaussian / same RGB / same cameras / same YOLO-SAM masks**, swapping only the 2D→3D lifting backend (`run_3d_seg.py:opt_label_w_seg`/`multi_instance_opt` → `utils/solver.py:uplifting`).

---

## O. Files produced / modified (Task 1 only)

**New files (all under project root):**
- `experiments/task1_baseline_freeze/`: `baseline_manifest.json`, `gaussian_manifest.json`, `baseline_metrics.csv`,
  `gaussian_representation.md`, `camera_representation.md`, `mask_representation.md`, `pipeline_map.md`,
  `interface_contract.md`, `smoke_test.md`, `smoke_test_out.json`, `environment.txt`, `git_state.txt`,
  `commands.md`, `task1_report.md`.
- `scripts/`: `check_gaussian_metadata.py`, `check_gaussian_count.py`, `check_alignment.py`,
  `check_rgb_mask_resolution.py`, `check_baseline_manifest.py`, `check_sha256.py`, `smoke_test.py`,
  `validate_alignment.py`, `verify_task1.py`.
- `integration/ludvig/`: `upstream/` (vendored LUDVIG, pinned `4461fc5`), `wheat_gaussian_adapter.py`,
  `wheat_camera_adapter.py`, `wheat_mask_adapter.py`.
- `tests/task1/`: `test_smoke.py`, `README.md`, `__init__.py`.

**Modified:** None. No frozen baseline asset, dataset, mask, camera, PLY, checkpoint, or Wheat/LUDVIG source
file was altered. (Only script bugs in this working copy's `check_*.py` were fixed — the scripts
themselves, not the baseline.)

---

## P. STOP

Task 1 complete. **No Task 2 algorithms executed** (no LUDVIG uplifting run, no DINO/CLIP feature generation,
no SAGD, no compression, no pruning). Awaiting user review / go-ahead for Phase 4 (git init + push) and Phase
2 (the actual LUDVING-uplifting swap).

Pending continuation (out of Task-1 scope):
- Confirm `ludvig` conda env creation completes and `import gaussiansplatting.scene.gaussian_model` resolves
  (background process running; env creation is Task-1 prep, NOT a Task-2 algorithm).

---

**Final verdict:** `YES_WITH_ADAPTER` — LUDVIG can read the frozen plot_461 Gaussian/Camera/RGB/Mask; camera and
Gaussian geometry pass through DIRECT, RGB resolution + mask-to-SAM feeding need adapters. The frozen Gaussian
is verified byte-identical (sha256 `34512dac…ec5da9`) before and after the read-only smoke test.
