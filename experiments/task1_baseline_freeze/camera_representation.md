# Camera Representation — plot_461 (frozen baseline)

Source: `Wheat-3DGS/scene/cameras.py` (class `Camera`, `:18`); COLMAP reader `Wheat-3DGS/scene/dataset_readers.py` (`readColmapCameras` `:73`, `readColmapSceneInfo` `:150`).

## Data source

- COLMAP `sparse/0/` (text format): `cameras.txt`, `images.txt`, `points3D.txt`, `points3D.ply`.
- Single shared camera model: `0 PINHOLE 4095 2996 10129.366668731178 10129.366668731178 1956 1480`
  - fx = fy = **10129.367**
  - cx = **1956**, cy = **1480**
  - width = **4095**, height = **2996**
- 36 images, all mapped to camera_id 0. 31,949 SfM points.

## Camera object construction

`Camera.__init__` (`scene/cameras.py:19`) builds (verbatim, `:56-59`):
```python
self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale).astype(np.float32)).transpose(0, 1).cuda()
self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
self.camera_center = self.world_view_transform.inverse()[3, :3]
```
with `zfar=100.0`, `znear=0.01`.

COLMAP R/T (from `readColmapCameras`, `:87-88`):
```python
R = np.transpose(qvec2rotmat(extr.qvec))
T = np.array(extr.tvec)
```
So R/T are **COLMAP world-to-camera** convention.

`getWorld2View2` (`utils/graphics_utils.py:38`) builds `Rt[:3,:3]=R.T`, `Rt[:3,3]=t`, gets `C2W=inv(Rt)`, re-centers, returns W2C. Thus:
- `world_view_transform` = transpose of the world→view matrix (stored in the rasterizer's view→world orientation).
- `camera_center` = inverse row-3 → world position of camera center.

## Fields summary

| Field | Meaning | Value/type |
|---|---|---|
| `R` | COLMAP rotation (world→cam) | np array `[3,3]` float64 |
| `T` | COLMAP translation (world→cam) | np array `[3]` float64 |
| `FoVx`,`FoVy` | horizontal/vertical FOV | derived from fx/fy,width/height |
| `image_name` | filename stem (no ext) | `FPWW036_SR0461_…_cam_NN` |
| `image_width`,`image_height` | 4095×2996 (at resolution=1) | int |
| `world_view_transform` | 4×4 view matrix (transposed) | torch float32 cuda |
| `projection_matrix` | OpenGL perspective | torch float32 cuda |
| `full_proj_transform` | `w2v @ proj` | torch float32 cuda |
| `camera_center` | world pos | torch `[3]` cuda |
| `colmap_id`,`uid` | COLMAP id / index | int |

## Train/test split (the critical rule)

From `readColmapSceneInfo` (`dataset_readers.py:181-193`), when `--eval` is set:
```python
cam_idx = int(cam_info.image_name.split('_')[-1])
if cam_idx > 10:
    test_cam_infos.append(cam_info)
else:
    train_cam_infos.append(cam_info)
```
- **Test views**: 6 = `cam_11`, `cam_12` across the 3 variants (`1`, `6`, empty).
- **Train views**: 30 = `cam_01`…`cam_10` across the 3 variants.

## Ordering

- `readColmapSceneInfo` sorts cameras by `image_name`: `cam_infos = sorted(cam_infos_unsorted, key=lambda x: x.image_name)` (`dataset_readers.py:18`).
- `cameraList_from_camInfos` (`utils/camera_utils.py:56`) maps list order → camera id (no re-sort).
- So camera index in the train/test list = sorted-by-filename order, NOT COLMAP id order.

## Coordinate convention (needed for LUDVIG alignment)

- World frame: COLMAP SfM.
- Camera frame: X right, Y down, Z forward (OpenCV-ish), matching COLMAP.
- `R=transpose(qvec2rotmat(qvec))`, `T=tvec` — exactly the same convention LUDVIG's `readColmapCameras_hw` uses (`gaussiansplatting/scene/dataset_readers.py:360-361`).

## camera_to_JSON (`utils/camera_utils.py:64`)

`cameras.json` at `output/vanilla_baseline/plot_461/cameras.json` stores per-cam `position` (C2W translation) and `rotation` (3×3 orthonormal) + `fx`,`fy`. IDs 0–5 = the 6 test views (cam_11/12), IDs 6–35 = the 30 train views.
