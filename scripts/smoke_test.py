#!/usr/bin/env python3
"""
Task 1 read-only smoke test for the frozen plot_461 baseline.

Loads (read-only):
  - one RGB image (4095x2996)
  - one Camera from COLMAP sparse/0 (no training)
  - the frozen Gaussian PLY (iteration_15000, 2,207,672 gaussians)
  - one existing YOLO bbox + one existing SAM mask
Then renders ONE test view via the vanilla renderer under torch.no_grad().

FORBIDDEN: backward(), optimizer.step(), densify, prune, camera-opt, mask-opt, threshold-search.
Verifies Gaussian NOT changed: recompute sha256 of the frozen PLY before and after.

Usage:
  python smoke_test.py [--view cam_11] [--no-render] [--sha-before <hex>]

Runs in conda env `wheat3dgs_ludvig` (torch 2.5.1+cu124, diff-gaussian-rasterization installed).
"""
import argparse, hashlib, os, sys, glob, json

ROOT = "/data/fj/wheat3dgs结合LUDVIG"
WHEAT = os.path.join(ROOT, "Wheat-3DGS")
PLY = os.path.join(ROOT, "output/vanilla_baseline/plot_461/point_cloud/iteration_15000/point_cloud.ply")
DATASET = os.path.join(ROOT, "dataset/plot_461")
IMG_DIR = os.path.join(DATASET, "images")
MASK_DIR = os.path.join(DATASET, "masks")
BBOX_DIR = os.path.join(DATASET, "bboxes")
SPARSE = os.path.join(DATASET, "sparse", "0")
RECORDED_SHA = "34512dac8c6560e3b0825ecd8cd27bb1b8ff9c4db7d40cc18fc7884b90ec5da9"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="FPWW036_SR0461_FIP2_cam_11")
    ap.add_argument("--no-render", action="store_true", help="skip the GPU render (load-only)")
    ap.add_argument("--sha-before", default=None, help="precomputed sha256 to compare (else compute now)")
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments/task1_baseline_freeze/smoke_test_out.json"))
    args = ap.parse_args()

    report = {"view": args.view, "steps": []}
    ok = True

    # --- sha BEFORE (compute unless passed) ---
    sha_before = args.sha_before or sha256(PLY)
    print(f"[sha-before] {sha_before}")
    report["sha_before"] = sha_before
    if sha_before != RECORDED_SHA:
        print(f"[FAIL] sha-before != recorded {RECORDED_SHA}")
        ok = False

    # --- load RGB ---
    from PIL import Image
    img_path = os.path.join(IMG_DIR, args.view + ".png")
    if not os.path.exists(img_path):
        print(f"[FAIL] image not found {img_path}"); sys.exit(1)
    with Image.open(img_path) as im:
        rgb_size = im.size; rgb_mode = im.mode
    print(f"[RGB] {args.view} size={rgb_size} mode={rgb_mode}")
    report["steps"].append({"step": "load RGB", "size": rgb_size, "mode": rgb_mode})
    if rgb_size != (4095, 2996) or rgb_mode != "RGB":
        print("[FAIL] RGB not 4095x2996 RGB"); ok = False

    # --- load camera from COLMAP ---
    sys.path.insert(0, WHEAT)
    try:
        from scene import dataset_readers as dr
        from utils.camera_utils import loadCam
        from arguments import ModelParams
        import torch
        torch.set_grad_enabled(False)

        cam_info = None
        # Use the repo's own COLMAP reader (read-only) to get the camera for this image
        cameras, images, points = dr.read_colmap_scene_components(SPARSE) if hasattr(dr, "read_colmap_scene_components") else (None, None, None)
        # fallback: use readColmapCameras directly
        from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
        cam_extrinsics = read_extrinsics_text(os.path.join(SPARSE, "images.txt"))
        cam_intrinsics = read_intrinsics_text(os.path.join(SPARSE, "cameras.txt"))
        cam_infos = dr.readColmapCameras(cam_extrinsics, cam_intrinsics, IMG_DIR,
                                          bboxes_folder=BBOX_DIR, masks_folder=MASK_DIR)
        match = [c for c in cam_infos if c.image_name == args.view]
        if not match:
            print(f"[FAIL] no camera for {args.view}"); sys.exit(1)
        cam_info = match[0]
        print(f"[CAM] {cam_info.image_name} R.shape={cam_info.R.shape} T.shape={cam_info.T.shape} "
              f"FovX={float(cam_info.FovX):.4f} FovY={float(cam_info.FovY):.4f}")
        report["steps"].append({"step": "load camera", "image_name": cam_info.image_name,
                                "R_shape": list(cam_info.R.shape), "T_shape": list(cam_info.T.shape)})

        # build the real Camera (moves to cuda) - read-only
        import numpy as np
        from utils.graphics_utils import focal2fov, fov2focal
        class Dummy:
            def __init__(self): self.resolution = 1; self.data_device="cuda"
        d = Dummy()
        cam = loadCam(d, 0, cam_info, 1.0)  # resolution_scale=1 (full res)
        print(f"[CAM] world_view_transform={tuple(cam.world_view_transform.shape)} "
              f"projection={tuple(cam.projection_matrix.shape)} "
              f"camera_center={cam.camera_center.detach().cpu().tolist()}")
        report["steps"].append({"step": "build Camera",
                                "wvt_shape": tuple(cam.world_view_transform.shape),
                                "center": cam.camera_center.detach().cpu().tolist()})

        # --- load YOLO bbox + SAM mask (existing, read-only) ---
        bbox_path = os.path.join(BBOX_DIR, args.view + ".pt")
        import torch as T2
        bboxes = T2.load(bbox_path, map_location="cpu", weights_only=False)
        print(f"[YOLO] {bbox_path} -> {bboxes.shape if hasattr(bboxes,'shape') else bboxes}")
        mask_paths = sorted(glob.glob(os.path.join(MASK_DIR, args.view + "_*.png")))
        print(f"[SAM] {len(mask_paths)} masks for {args.view}; first={os.path.basename(mask_paths[0]) if mask_paths else None}")
        report["steps"].append({"step": "load YOLO+SAM", "bbox_shape": list(bboxes.shape),
                                "n_masks": len(mask_paths)})

        # --- load frozen Gaussian (read-only, no training) ---
        from scene.gaussian_model import GaussianModel
        g = GaussianModel(sh_degree=3)
        g.load_ply(PLY)
        print(f"[GAUSSIAN] N={len(g.get_xyz)} xyz={tuple(g.get_xyz.shape)} "
              f"opacity={tuple(g.get_opacity.shape)} scaling={tuple(g.get_scaling.shape)} "
              f"rotation={tuple(g.get_rotation.shape)}")
        report["steps"].append({"step": "load frozen Gaussian", "N": len(g.get_xyz)})
        if len(g.get_xyz) != 2207672:
            print("[FAIL] Gaussian N != 2207672"); ok = False

        # --- optional render one test view (no backward) ---
        if not args.no_render:
            import torch
            from gaussian_renderer import render
            from arguments import PipelineParams
            pp = PipelineParams([]) if False else None
            # minimal pipeline settings (same defaults as repo)
            from utils.general_utils import safe_state
            bg = torch.zeros(3, device="cuda")
            # build a minimal pipe object
            class Pipe:
                convert_SHs_python = False
                compute_cov3D_python = False
                debug = False
            pipe = Pipe()
            rendered = render(cam, g, pipe, bg)
            img = rendered["render"]
            print(f"[RENDER] output shape={tuple(img.shape)} dtype={img.dtype} device={img.device}")
            report["steps"].append({"step": "render 1 test view",
                                    "render_shape": list(img.shape)})
            # no backward, no optimizer
        else:
            print("[RENDER] skipped (--no-render)")
            report["steps"].append({"step": "render", "skipped": True})

    except Exception as e:
        import traceback
        print(f"[ERROR] smoke test failed: {e}")
        traceback.print_exc()
        ok = False

    # --- sha AFTER ---
    if not args.no_render:
        sha_after = sha256(PLY)
        print(f"[sha-after] {sha_after}")
        report["sha_after"] = sha_after
        if sha_after != sha_before:
            print("[FAIL] Gaussian PLY CHANGED after smoke test (Task 1 FAIL)")
            ok = False
        else:
            print("[PASS] Gaussian PLY unchanged (sha before == after)")

    report["status"] = "PASS" if ok else "FAIL"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== SMOKE TEST:", report["status"], "===")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()