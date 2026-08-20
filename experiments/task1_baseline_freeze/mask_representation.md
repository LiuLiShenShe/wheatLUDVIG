# YOLO-SAM Mask Representation — plot_461 (frozen baseline)

Inputs are **precomputed** (not regenerated). No YOLO/SAM inference lives in the repo (verified by grep). They are loaded by `scene/dataset_readers.py` (`:106-121`, `:165-178`) and consumed by `run_3d_seg.py`.

## YOLO bboxes

| Field | Value |
|---|---|
| Path | `dataset/plot_461/bboxes/` |
| Count | 36 files (`FPWW036_SR0461_{1|6|}_FIP2_cam_01..12.pt`) |
| Format | `torch.Tensor`, float64, shape `[n_det, 4]`, xyxy pixel coords |
| Example | `..._1_FIP2_cam_01.pt` → shape `[62,4]` |
| n_det per image | equals that image's SAM mask count (e.g. 62) |

## SAM masks

| Field | Value |
|---|---|
| Path | `dataset/plot_461/masks/` |
| Count | 3,507 PNG files |
| Pattern | `<image_base>_NNN.png` where `<image_base>` = one of the 36 image names |
| Image base distribution | 36 distinct bases (exactly 1 base per source image); per-image 37–207 masks (mean ~97.4) |
| Resolution | 4095 × 2996 |
| Mode | grayscale `L`, uint8 |
| Unique values | {0, 255} — binary fore/background (255 = wheat head instance) |
| Interpolation warning | Must never use an interpolation that mixes instance IDs (use NEAREST for any resize of mask/ID tensors) |

## Alignment: mask ↔ RGB ↔ camera

- **Mask base name == RGB filename (without `.png`)** — e.g. `FPWW036_SR0461_1_FIP2_cam_01_000.png` belongs to image `FPWW036_SR0461_1_FIP2_cam_01.png`.
- **RGB filename stem == COLMAP `images.txt` image name == `Camera.image_name`** — verified 36/36.
- **Camera id** for train/test split = `int(image_name.split('_')[-1])` (cam_01..10 = train, cam_11/12 = test).
- **Bbox file stem == image stem** — verified 36/36.
- Counts: 36 images / 36 bbox files / 36 mask-image-bases / 36 camera entries / 36 `sparse/images.txt` entries — **all 36, consistent**.

## Resolution consistency

- RGB: 4095×2996 (3-channel RGB)
- Mask: 4095×2996 (L)
- Renderer: `Camera` at `resolution=1` uses 4095×2996
- All equal. The 64×-reduced visualization dirs `yolo_vis/`, `sam_vis/` (36 JPGs each) are for display only.