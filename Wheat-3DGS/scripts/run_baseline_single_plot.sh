#!/usr/bin/env bash
set -eo pipefail

# ===========================================================================
# run_baseline_single_plot.sh
# Full baseline pipeline for a single wheat plot.
#
# Usage:  bash scripts/run_baseline_single_plot.sh <PLOT_ID>
#   e.g.  bash scripts/run_baseline_single_plot.sh 461
#
# Resume: each stage writes a .stage_N_done marker in the log dir.
#   If the marker exists AND the output check passes, the stage is skipped.
#   If the marker is missing but the output already exists (from a prior run),
#   the marker is created and the stage is also skipped.
# ===========================================================================

# ---------------------------------------------------------------------------
# 0. Argument validation
# ---------------------------------------------------------------------------
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <PLOT_ID>   (numeric, e.g. 461)"
    exit 1
fi

PLOT_ID="$1"
if ! [[ "$PLOT_ID" =~ ^[0-9]+$ ]]; then
    echo "ERROR: PLOT_ID must be numeric, got: $PLOT_ID"
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------------------------
source /home/test/biosoft/enter/etc/profile.d/conda.sh && conda activate wheat3dgs
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES=1

# ---------------------------------------------------------------------------
# 2. Path definitions
# ---------------------------------------------------------------------------
PROJECT_ROOT="/data/fj/新课题-结合wheat3dgs和高斯压缩"
CODE_DIR="${PROJECT_ROOT}/Wheat-3DGS"
SRC="${PROJECT_ROOT}/dataset/plot_${PLOT_ID}"
MDL="${PROJECT_ROOT}/output/vanilla_baseline/plot_${PLOT_ID}"
LOG="${PROJECT_ROOT}/baseline_results/logs/plot_${PLOT_ID}"

# Change to code directory (all python commands run from here)
cd "${CODE_DIR}"

echo "============================================================"
echo "  Baseline pipeline for plot_${PLOT_ID}"
echo "  Source:   ${SRC}"
echo "  Model:    ${MDL}"
echo "  Logs:     ${LOG}"
echo "  GPU:      ${CUDA_VISIBLE_DEVICES}"
echo "  $(date)"
echo "============================================================"

# ---------------------------------------------------------------------------
# 3. Helper functions
# ---------------------------------------------------------------------------

# stage_done N  -- returns 0 if marker exists
stage_done() {
    local n="$1"
    [[ -f "${LOG}/.stage_${n}_done" ]]
}

mark_done() {
    local n="$1"
    touch "${LOG}/.stage_${n}_done"
}

# record_stage STAGE_NUM START_SECONDS END_SECONDS
record_stage() {
    local n="$1" t0="$2" t1="$3"
    local elapsed=$(( t1 - t0 ))
    local mm=$(( elapsed / 60 ))
    local ss=$(( elapsed % 60 ))
    echo "  Stage ${n}: ${mm}m${ss}s (${elapsed}s total)"
}

# This associative array stores wall-clock seconds per stage (bash 4+)
declare -A STAGE_TIMES

# ---------------------------------------------------------------------------
# Stage 0  --  Setup: create log directory
# ---------------------------------------------------------------------------
echo ""
echo "--- Stage 0: Setup ---"
mkdir -p "${LOG}"
mkdir -p "${MDL}"
echo "  Log directory ready: ${LOG}"

# ---------------------------------------------------------------------------
# Stage 1  --  Train (vanilla 3DGS)
# ---------------------------------------------------------------------------
STAGE=1
STAGE_NAME="train"
echo ""
echo "--- Stage ${STAGE}: Train ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    CHECK_PLY="${MDL}/point_cloud/iteration_15000/point_cloud.ply"
    if [[ -f "$CHECK_PLY" ]] && [[ -s "$CHECK_PLY" ]]; then
        echo "  [SKIP] Output already present: ${CHECK_PLY}"
        mark_done "${STAGE}"
    else
        echo "  Running: train_vanilla_3dgs.py ..."
        t0=$(date +%s)
        python -u train_vanilla_3dgs.py \
            -s "${SRC}" \
            -m "${MDL}" \
            --resolution 1 \
            --eval \
            2>&1 | tee "${LOG}/stage01_train.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        if [[ -f "$CHECK_PLY" ]] && [[ -s "$CHECK_PLY" ]]; then
            echo "  [OK] Training output verified."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] Expected output not found: ${CHECK_PLY}"
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 2  --  Render test views
# ---------------------------------------------------------------------------
STAGE=2
STAGE_NAME="render"
echo ""
echo "--- Stage ${STAGE}: Render ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    RENDERS_DIR="${MDL}/test/ours_7000/renders"
    PNG_COUNT=$(find "${RENDERS_DIR}" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l) || true
    if (( PNG_COUNT >= 1 )); then
        echo "  [SKIP] ${PNG_COUNT} render(s) already present in ${RENDERS_DIR}"
        mark_done "${STAGE}"
    else
        echo "  Running: render.py ..."
        t0=$(date +%s)
        python -u render.py \
            -s "${SRC}" \
            -m "${MDL}" \
            --resolution 1 \
            --eval \
            --iteration 7000 \
            2>&1 | tee "${LOG}/stage02_render.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        PNG_COUNT=$(find "${RENDERS_DIR}" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l) || true
        if (( PNG_COUNT >= 1 )); then
            echo "  [OK] ${PNG_COUNT} render(s) produced."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] No PNGs found in ${RENDERS_DIR}"
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 3  --  Compute metrics (PSNR / SSIM / LPIPS)
# ---------------------------------------------------------------------------
STAGE=3
STAGE_NAME="metrics"
echo ""
echo "--- Stage ${STAGE}: Metrics ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    if [[ -f "${MDL}/results.json" ]]; then
        echo "  [SKIP] results.json already exists."
        mark_done "${STAGE}"
    else
        echo "  Running: metrics.py ..."
        t0=$(date +%s)
        python -u metrics.py \
            -m "${MDL}" \
            2>&1 | tee "${LOG}/stage03_metrics.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        if [[ -f "${MDL}/results.json" ]]; then
            echo "  [OK] results.json produced."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] results.json not created."
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 4  --  3D segmentation
# ---------------------------------------------------------------------------
STAGE=4
STAGE_NAME="segment"
echo ""
echo "--- Stage ${STAGE}: 3D Segmentation ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    SEG_DIR="${MDL}/wheat-head/run1"
    CSV_EXISTS=false
    PLY_EXISTS=false
    [[ -f "${SEG_DIR}/results.csv" ]] && CSV_EXISTS=true
    [[ -f "${SEG_DIR}/gaussians.ply" ]] && PLY_EXISTS=true

    if $CSV_EXISTS && $PLY_EXISTS; then
        echo "  [SKIP] results.csv and gaussians.ply already present."
        mark_done "${STAGE}"
    else
        echo "  Running: run_3d_seg.py ..."
        t0=$(date +%s)
        python -u run_3d_seg.py \
            -s "${SRC}" \
            -m "${MDL}" \
            --resolution 1 \
            --eval \
            --iou_threshold 0.6 \
            --exp_name run1 \
            2>&1 | tee "${LOG}/stage04_seg.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        CSV_EXISTS=false
        PLY_EXISTS=false
        [[ -f "${SEG_DIR}/results.csv" ]] && CSV_EXISTS=true
        [[ -f "${SEG_DIR}/gaussians.ply" ]] && PLY_EXISTS=true
        if $CSV_EXISTS && $PLY_EXISTS; then
            echo "  [OK] Segmentation outputs verified."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] Missing: results.csv=${CSV_EXISTS}, gaussians.ply=${PLY_EXISTS}"
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 5  --  Render 360-degree field video + counts
# ---------------------------------------------------------------------------
STAGE=5
STAGE_NAME="render360_field"
echo ""
echo "--- Stage ${STAGE}: Render 360 (field) ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    COUNTS_PTH="${MDL}/wheat-head/run1/all_counts.pth"
    if [[ -f "$COUNTS_PTH" ]]; then
        echo "  [SKIP] all_counts.pth already exists."
        mark_done "${STAGE}"
    else
        echo "  Running: render_360.py (field) ..."
        t0=$(date +%s)
        python -u render_360.py \
            -s "${SRC}" \
            -m "${MDL}" \
            --render_type field \
            --exp_name run1 \
            --n_frames 200 \
            --framerate 20 \
            --elevation 45 \
            2>&1 | tee "${LOG}/stage05_render360_field.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        if [[ -f "$COUNTS_PTH" ]]; then
            echo "  [OK] all_counts.pth produced."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] all_counts.pth not created."
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 6  --  Compatibility symlink: all_counts.pth -> all_counts.pt
# ---------------------------------------------------------------------------
STAGE=6
STAGE_NAME="compat_link"
echo ""
echo "--- Stage ${STAGE}: Compatibility symlink ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    COUNTS_DIR="${MDL}/wheat-head/run1"
    PTH_FILE="${COUNTS_DIR}/all_counts.pth"
    PT_FILE="${COUNTS_DIR}/all_counts.pt"

    if [[ -f "$PTH_FILE" ]] && [[ ! -f "$PT_FILE" ]]; then
        echo "  Creating symlink: all_counts.pt -> all_counts.pth"
        t0=$(date +%s)
        ln -sf all_counts.pth "${PT_FILE}"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))
        mark_done "${STAGE}"
    elif [[ -f "$PTH_FILE" ]] && [[ -f "$PT_FILE" ]]; then
        echo "  [SKIP] Both .pth and .pt already present."
        mark_done "${STAGE}"
    else
        echo "  [FAIL] all_counts.pth does not exist; cannot create symlink."
        exit 1
    fi
fi

# ---------------------------------------------------------------------------
# Stage 7  --  Evaluate segmentation (2D masks on novel views)
# ---------------------------------------------------------------------------
STAGE=7
STAGE_NAME="eval"
echo ""
echo "--- Stage ${STAGE}: Evaluation ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    SEG_PATH="${MDL}/test/segmentation"
    SEG_COUNT=$(find "${SEG_PATH}" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l) || true
    if (( SEG_COUNT >= 1 )); then
        echo "  [SKIP] ${SEG_COUNT} segmentation PNG(s) already present."
        mark_done "${STAGE}"
    else
        echo "  Running: eval_wheatgs.py ..."
        t0=$(date +%s)
        python -u eval_wheatgs.py \
            -s "${SRC}" \
            -m "${MDL}" \
            --exp_name run1 \
            --skip_train \
            --load_counts \
            2>&1 | tee "${LOG}/stage07_eval.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        SEG_COUNT=$(find "${SEG_PATH}" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l) || true
        if (( SEG_COUNT >= 1 )); then
            echo "  [OK] ${SEG_COUNT} segmentation PNG(s) produced."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] No PNGs found in ${SEG_PATH}"
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 8  --  Render 360-degree head videos
# ---------------------------------------------------------------------------
STAGE=8
STAGE_NAME="render360_head"
echo ""
echo "--- Stage ${STAGE}: Render 360 (head) ---"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    HEAD_360_DIR="${MDL}/wheat-head/run1/wheat_head_360"
    MP4_COUNT=$(find "${HEAD_360_DIR}" -maxdepth 1 -name '*.mp4' 2>/dev/null | wc -l) || true
    if (( MP4_COUNT >= 1 )); then
        echo "  [SKIP] ${MP4_COUNT} .mp4 file(s) already present."
        mark_done "${STAGE}"
    else
        echo "  Running: render_360.py (head) ..."
        t0=$(date +%s)
        python -u render_360.py \
            -s "${SRC}" \
            -m "${MDL}" \
            --render_type head \
            --exp_name run1 \
            --n_frames 100 \
            --framerate 10 \
            --elevation 30 \
            2>&1 | tee "${LOG}/stage08_render360_head.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        MP4_COUNT=$(find "${HEAD_360_DIR}" -maxdepth 1 -name '*.mp4' 2>/dev/null | wc -l) || true
        if (( MP4_COUNT >= 1 )); then
            echo "  [OK] ${MP4_COUNT} .mp4 file(s) produced."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] No .mp4 files found in ${HEAD_360_DIR}"
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 9  --  Compute segmentation metrics
# ---------------------------------------------------------------------------
STAGE=9
STAGE_NAME="seg_metrics"
echo ""
echo "--- Stage ${STAGE}: Segmentation Metrics ---"
SEG_METRICS_CSV="${PROJECT_ROOT}/baseline_results/seg_metrics_plot_${PLOT_ID}.csv"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    if [[ -f "$SEG_METRICS_CSV" ]]; then
        echo "  [SKIP] ${SEG_METRICS_CSV} already exists."
        mark_done "${STAGE}"
    else
        echo "  Running: scripts/compute_seg_metrics.py ..."
        t0=$(date +%s)
        python -u scripts/compute_seg_metrics.py \
            --model_path "${MDL}" \
            --gt_masks_dir "${SRC}/masks" \
            --images_dir "${SRC}/images" \
            --plot_id "${PLOT_ID}" \
            --output "${SEG_METRICS_CSV}" \
            2>&1 | tee "${LOG}/stage09_seg_metrics.log"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        if [[ -f "$SEG_METRICS_CSV" ]]; then
            echo "  [OK] ${SEG_METRICS_CSV} produced."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] Segmentation metrics CSV not created."
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 10  --  Phenotyping (morphology trait extraction)
# ---------------------------------------------------------------------------
STAGE=10
STAGE_NAME="phenotype"
echo ""
echo "--- Stage ${STAGE}: Phenotyping ---"
PHENO_CFG="${PROJECT_ROOT}/baseline_results/phenotype_configs/plot_${PLOT_ID}.yaml"
PHENO_OUT="${PROJECT_ROOT}/baseline_results/phenotyping/plot_${PLOT_ID}"
if stage_done "${STAGE}"; then
    echo "  [SKIP] Marker .stage_${STAGE}_done exists."
else
    # Check if traits xlsx already exists in the output folder
    XLSX_COUNT=$(find "${PHENO_OUT}" -maxdepth 1 -name '*_traits.xlsx' 2>/dev/null | wc -l) || true
    if (( XLSX_COUNT >= 1 )); then
        echo "  [SKIP] Traits xlsx already exists (${XLSX_COUNT} file(s))."
        mark_done "${STAGE}"
    else
        # Create output directory
        mkdir -p "${PHENO_OUT}"
        mkdir -p "$(dirname "${PHENO_CFG}")"

        # Create the phenotyping config with absolute paths
        DATA_FOLDER="${MDL}/wheat-head/run1/ply"

        if [[ ! -d "$DATA_FOLDER" ]]; then
            echo "  [FAIL] Data folder does not exist: ${DATA_FOLDER}"
            echo "  Cannot run phenotyping without individual wheat head PLY files."
            exit 1
        fi

        echo "  Creating config: ${PHENO_CFG}"
        cat > "${PHENO_CFG}" <<YAML
# Phenotyping config for plot_${PLOT_ID} - auto-generated by run_baseline_single_plot.sh
data_folder: "${DATA_FOLDER}"
output_folder: "${PHENO_OUT}"
file_format: "ply"

# Tuning
subsampling_threshold: 5000

clusterer_definition:
  type: "hdbscan"
  epsilon: 15
  min_samples: 15
  min_cluster_size: 250
  epsilon_hdbscan: 0.015

sor_parameters:
  k: 200
  std_ratio: 3

splines_smoothing_value: 1
distance_percentile: 99

get_bboxes: true
get_processed_pcd: true
YAML

        echo "  Running: wheatheadsmorphology/main.py ..."
        t0=$(date +%s)
        cd "${CODE_DIR}/wheatheadsmorphology"
        python main.py \
            -c "${PHENO_CFG}" \
            2>&1 | tee "${LOG}/stage10_phenotype.log"
        cd "${CODE_DIR}"
        t1=$(date +%s)
        record_stage "${STAGE}" "$t0" "$t1"
        STAGE_TIMES["${STAGE}"]=$(( t1 - t0 ))

        # Verify
        XLSX_COUNT=$(find "${PHENO_OUT}" -maxdepth 1 -name '*_traits.xlsx' 2>/dev/null | wc -l) || true
        if (( XLSX_COUNT >= 1 )); then
            echo "  [OK] Traits xlsx produced (${XLSX_COUNT} file(s))."
            mark_done "${STAGE}"
        else
            echo "  [FAIL] No *_traits.xlsx found in ${PHENO_OUT}"
            exit 1
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"

# Collect training time
TRAIN_TIME="N/A"
if [[ -n "${STAGE_TIMES[1]:-}" ]]; then
    TRAIN_TIME="${STAGE_TIMES[1]}s"
fi

# Gaussian count from gaussians.ply
GAUSSIAN_COUNT="N/A"
if [[ -f "${MDL}/wheat-head/run1/gaussians.ply" ]]; then
    # Count Gaussians by reading the vertex count from the PLY header
    # The 4th line of a standard 3DGS PLY header contains "element vertex N"
    GAUSSIAN_COUNT=$(head -10 "${MDL}/wheat-head/run1/gaussians.ply" 2>/dev/null \
        | grep "element vertex" \
        | awk '{print $3}' || echo "N/A")
fi

# PLY file size
PLY_SIZE="N/A"
if [[ -f "${MDL}/point_cloud/iteration_15000/point_cloud.ply" ]]; then
    PLY_SIZE=$(du -h "${MDL}/point_cloud/iteration_15000/point_cloud.ply" | cut -f1)
fi

# PSNR / SSIM / LPIPS from results.json
METRICS_LINE="N/A"
if [[ -f "${MDL}/results.json" ]]; then
    PSNR=$(python3 -c "import json; d=json.load(open('${MDL}/results.json')); vals=list(d.values())[0]; m=list(vals.values())[0]; print(f\"{m.get('PSNR','N/A'):.4f}\")" 2>/dev/null || echo "N/A")
    SSIM=$(python3 -c "import json; d=json.load(open('${MDL}/results.json')); vals=list(d.values())[0]; m=list(vals.values())[0]; print(f\"{m.get('SSIM','N/A'):.4f}\")" 2>/dev/null || echo "N/A")
    LPIPS=$(python3 -c "import json; d=json.load(open('${MDL}/results.json')); vals=list(d.values())[0]; m=list(vals.values())[0]; print(f\"{m.get('LPIPS','N/A'):.4f}\")" 2>/dev/null || echo "N/A")
    METRICS_LINE="PSNR=${PSNR}  SSIM=${SSIM}  LPIPS=${LPIPS}"
fi

echo "=== plot_${PLOT_ID} COMPLETE ==="
echo "  Training time: ${TRAIN_TIME}"
echo "  Gaussian count: ${GAUSSIAN_COUNT}"
echo "  PLY size: ${PLY_SIZE}"
echo "  ${METRICS_LINE}"
echo "  $(date)"
echo "============================================================"
