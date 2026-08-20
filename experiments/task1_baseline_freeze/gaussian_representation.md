# Gaussian Representation — plot_461 (frozen baseline)

Source code: `Wheat-3DGS/scene/gaussian_model.py` (class `GaussianModel`, `:24`).

## Frozen file

| Field | Value |
|---|---|
| PLY | `output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply` |
| iteration | 15000 |
| N (vertices) | 2,207,672 |
| size | 556,334,904 B (556.33 MB) |
| sha256 | `34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9` |
| n_properties | 63 |

`gaussians.ply` (`wheat-head/run1/gaussians.ply`) = identical cloud + `which_object` instance label (same N, 63 props, sha256 `69e621b2…39f4f`).

## Per-field representation (runtime)

| Attribute | Accessor (file:line) | Stored as | Runtime activation | PLY field(s) | Shape | dtype/device |
|---|---|---|---|---|---|---|
| xyz | `get_xyz` (`scene/gaussian_model.py:109`) | world coords | none | `x`,`y`,`z` | `[N,3]` | float32, cuda |
| opacity | `get_opacity` (`:119`) | **logit** (pre-sigmoid) | `torch.sigmoid` | `opacity` | `[N,1]` | float32, cuda |
| scaling | `get_scaling` (`:101`) | **log-scale** | `torch.exp` | `scale_0..2` | `[N,3]` | float32, cuda |
| rotation | `get_rotation` (`:105`) | raw 4D quaternion | `F.normalize` | `rot_0..3` | `[N,4]` | float32, cuda |
| SH dc | `get_features` (`:113`) | SH DC coeff | (SH basis) | `f_dc_0..2` | `[N,1,3]`→`[N,3]` after cat | float32, cuda |
| SH rest | `get_features` (`:113`) | SH rest coeff | (SH basis) | `f_rest_0..44` | `[N,45,3]`→`[N,135]` | float32, cuda |
| instance label | `get_which_object` (`:127`) | int id | none | `which_object` | `[N,1]` | int (float in PLY) |

## Internal parameterization details

- **Scale**: `_scaling` stores `log(scale)`; `get_scaling` returns `exp(_scaling)`.
- **Opacity**: `_opacity` stores logit; `get_opacity` returns `sigmoid(_opacity)`. PLY `opacity` field is the raw logit (a.k.a. inverse sigmoid of 0.1 init).
- **Rotation**: `_rotation` is a raw 4D quaternion; `get_rotation` returns `F.normalize(_rotation)` (i.e. normalized quaternion at access time).
- **SH**: `max_sh_degree = 3` (`arguments/__init__.py:49`). DC isolated to `_features_dc` (`[N,1,3]`), rest to `_features_rest` (`[N,45,3]`). Combined feature tensor `[N, 3*(3+1)^2] = [N, 48]` used by rasterizer.
- `setup_functions` (`:26`): `scaling_activation=exp`, `opacity_activation=sigmoid`, `rotation_activation=normalize`, inverse pairings.

## Order preservation (critical for Task 2)

`load_ply` (`scene/gaussian_model.py:239`) reads fields via `np.stack([x,y,z], axis=1)` and the other arrays, **without sorting/filtering/deleting**. PLY vertex `i` → gaussian index `i`. This is the same property LUDVIG relies on (its `GaussianModel.load_ply` at `gaussiansplatting/scene/gaussian_model.py:337` is order-preserving too), so a frozen Wheat PLY loaded by LUDVIG yields identical gaussian ordering.

## Coordinate convention

World coordinates = COLMAP SfM world frame (centered around plot; see `dataset/plot_461/cam_centroid.npy` ≈ [2.69e6, 1.26e6, 558] in UTM-ish units, while the trained Gaussians live near the origin because COLMAP was run relative — `cameras.json` positions are ±1 range). The rasterizer uses `camera_center = world_view_transform.inverse()[3,:3]`.
