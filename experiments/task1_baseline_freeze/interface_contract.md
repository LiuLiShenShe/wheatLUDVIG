# Wheat ↔ LUDVIG Interface Contract

Scope: can LUDVIG uplifting consume the **frozen** plot_461 baseline assets (Gaussian / RGB / cameras / YOLO-SAM masks) without modifying them?

## Status legend
- `DIRECT` — LUDVIG reads the Wheat asset as-is with identical semantics.
- `ADAPTER_REQUIRED` — same bytes; a small translation adapter (path/coord/resolution/ordering) is needed in `integration/ludvig/`.
- `BLOCKED` — cannot consume without changing the frozen asset.
- `UNKNOWN` — not determinable from source.

Upstream pin: `naver/ludvig` commit `4461fc515439bb498a75d71738a1e73cf7a452ed` (`/data/fj/wheat3dgs结合LUDVIG/integration/ludvig/upstream`).
NOT modified by Task 1. NOTE: for the `ludvig` conda env build (Task-2 prep, not a Task-2 algorithm) two
vendored CUDA sources needed include fixes for the newer nvcc (CUDA 12.6 toolchain):
  - `gaussiansplatting/submodules/simple-knn/simple_knn.cu` → added `#include <cfloat>` (fixes `FLT_MAX` undefined).
  - `gaussiansplatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h` → added `#include <cstdint>` (fixes `uint32_t`/`std::uintptr_t` undefined).
These are build repairs inside the vendored mirror only (NOT Wheat core, NOT any frozen baseline asset).
Recorded here for reproducibility; the files themselves are excluded from this git repo by .gitignore.

| Interface | Wheat plot_461 | LUDVIG expected | Status | Action |
|---|---|---|---|---|
| RGB files | `dataset/plot_461/images/*.png`, 4095×2996, RGB | `colmap_dir/images/*.png`, long-edge ≤1600, then forced to `--height/--width` (default 1199×1600) via `utils/image.py:13` | ADAPTER_REQUIRED | `wheat_camera_adapter.py` must feed `--height=2996 --width=4095` (or a chosen fixed size). Wheat files unchanged; only the LUDVIG-side resize changes. |
| Image ordering | 36 cams sorted by `image_name` stem (`dataset_readers.py:18`) | list order == loader/camera index; aligned by `cam.image_name` stem (`dataset_readers.py:405`, `predictors/base.py:32`) | DIRECT | None. Wheat sort-by-name == LUDVIG sort-by-name. |
| Image resolution | native 4095×2996 | Simple_Camera `h,w` (defaults 1199×1600) forced on load | ADAPTER_REQUIRED | pass `--height 2996 --width 4095` to preserve full res (recommended to avoid SAM/mask rescaling mismatch with frozen masks). |
| Camera intrinsics | COLMAP PINHOLE `cameras.txt`: fx=fy=10129.367, cx=1956, cy=1480, 4095×2996 | PINHOLE/SIMPLE_PINHOLE supported (`dataset_readers.py:372-378`, `374-378`); reads `cameras.txt`/`cameras.bin` | DIRECT | None. |
| Camera extrinsics (R/T) | COLMAP `R=transpose(qvec2rotmat(qvec))`, `T=tvec`, world→camera (Wheat `dataset_readers.py:87-88`) | LUDVIG `readColmapCameras_hw` (`:360-361`) reads `R=transpose(qvec2rotmat(qvec))`, `T=tvec` — **identical convention** | DIRECT | None. COLMAP convention matches. |
| Camera coordinate convention | COLMAP world→cam; `world_view_transform=transpose(getWorld2View2(R,T))`, OpenGL projection | LUDVIG `Camera` (`:79-83`) uses the **same** `getWorld2View2`/`getProjectionMatrix`/`camera_center` formulas (`cameras.py:92-95`) | DIRECT | None. |
| Camera list source | COLMAP `sparse/0/images.txt` | LUDVIG `CamScene` (`camera_scene.py:18`) requires a `sparse/` dir → `Colmap_hw` | DIRECT | Same `sparse/0/`. Wheat already is COLMAP. |
| Gaussian xyz | PLY `x,y,z`, `[N,3]` float32, world coords, N=2,207,672 | `_xyz = torch.tensor(xyz, float, cuda)` from `load_ply` (`:389`) | DIRECT | Wheat PLY already graphdeco-format. |
| Gaussian scale | PLY `scale_0..2`, stored log, `exp()` at access | `get_scaling = exp(_scaling)` (`:150-153`) | DIRECT | Identical parameterization. |
| Gaussian rotation | PLY `rot_0..3` (xyzw quat), `F.normalize` at access | `get_rotation = F.normalize(_rotation)` (`:155-159`) | DIRECT | Identical. |
| Gaussian opacity | PLY `opacity`, stored logit, `sigmoid` at access | `get_opacity = sigmoid(_opacity)` (`:161-165`) | DIRECT | Identical. |
| Gaussian SH | f_dc_0..2 + f_rest_0..44, max_sh_degree 3 | `load_ply` recomputes `max_sh_degree` from f_rest count, sets `active_sh_degree=max_sh_degree` (`:416`) | DIRECT | Wheat sh_degree=3 → LUDVIG loads full SH. |
| **Gaussian ordering** | PLY row i → Gaussian index i (`load_ply`, `:239`, order-preserving) | LUDVIG `load_ply` (`:337`) is **order-preserving** (no sort); row i = Gaussian i. `uplifting(loader, gaussian)` writes `features_3d[j]` to Gaussian `j` (same index) | DIRECT | CRITICAL: ordering preserved on BOTH sides. `features.npy` row i ↔ Wheat PLY vertex i. Verified. |
| 2D mask input | `dataset/plot_461/masks/<img>_NNN.png`, 4095×2996, L, {0,255} | `predictors.sam.SAMDataset` takes mask/scribble images resized NEAREST (`utils/scribble.py:11-24`); `feature.name` configurable | ADAPTER_REQUIRED (optional) | Wheat's masks CAN be used as SAM feature maps directly (mask-free path is the default). If you want Wheat masks as 2D inputs, `wheat_mask_adapter.py` maps each `<img>_NNN.png` → per-camera mask list in LUDVIG cam order; no regeneration. |
| Device / dtype | cuda, float32 (cuda124) | cuda float32 | DIRECT | Env only (LUDVIG env built separately on torch 2.5.1/cu12.4). |

## Summary verdict

**Overall compatibility: `YES_WITH_ADAPTER`**

- Gaussian ↔ Gaussian: `DIRECT` (identical graphdeco PLY schema; order preserved; SH/scale/rot/opacity parameterization identical). **Frozen PLY is consumed by LUDVIG `GaussianModel.load_ply` unchanged.**
- Camera ↔ Camera: `DIRECT` (same COLMAP reader, identical R/T/transform formulas). **Frozen `sparse/0` consumed unchanged.**
- RGB ↔ RGB: `ADAPTER_REQUIRED` (resolution — pass `--height/--width` to match native or a fixed size). **Wheat images unchanged.**
- Mask ↔ Mask: `DIRECT` for the mask-free uplift path; `ADAPTER_REQUIRED` if you want Wheat's precomputed masks fed to LUDVIG SAM feature maps. **Wheat masks unchanged.**

→ Task 2 CAN be:
```
plot_461 (frozen)
 same RGB / Camera / Gaussian (sha256 34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9)
 same YOLO-SAM masks
        ↓  only lifting backend differs:
 Wheat flashsplat alpha·T + argmax      OR      LUDVIG uplifting (utils/solver.py) + graph diffusion
        ↓
 Gaussian-level per-gaussian labels (for downstream phenotyping)
```

## Task-2 replacement boundary (precise)

KEEP IDENTICAL (reused from Wheat pipeline):
- `render_360.py` field mode (re-runs lifting from 3D labels to per-view 2D seg)
- `eval_wheatgs.py` (project labels → 2D test views)
- `scripts/compute_seg_metrics.py` (2DSeg vs GT SAM masks → precision/recall/IoU)
- `wheatheadsmorphology/` phenotyping

SWAP:
- `run_3d_seg.py`'s `opt_label_w_seg` / `multi_instance_opt` (Wheat lifting) → `LUDVIGUplift.uplift()` (`ludvig_uplift.py:33-67`, `utils/solver.py:uplifting`).

The per-Gaussian 3D label output (Wheat `_which_object` int per Gaussian) must be matched to LUDVIG's output (`features.npy` [N,D] → graph diffusion → thresholded relevancy). A Task-2 adapter will convert LUDVIG features → a `which_object`-style integer label tensor aligned by **index i = Gaussian i**, so the existing evaluation pipeline sees the same schema.

## Adapter design (skeleton only now; implementation is Task 2)

`integration/ludvig/wheat_gaussian_adapter.py`
- load frozen `point_cloud/iteration_15000/point_cloud.ply` via LUDVIG `GaussianModel.load_ply` (zero-copy, order-preserving, no rewrite).

`integration/ludvig/wheat_camera_adapter.py`
- build LUDVIG `Simple_Camera` from Wheat COLMAP R,T,FoVx,FoVy,h,w (same `transpose(qvec2rotmat)`/`tvec`).

`integration/ludvig/wheat_mask_adapter.py`
- map Wheat `masks/<img>_NNN.png` → LUDVIG per-camera mask list preserving cam order and ids (no SAM re-run).

`integration/ludvig/validate_alignment.py`
- assert N_before==N_after; assert image_name ↔ camera id ↔ mask base 1:1:1.
