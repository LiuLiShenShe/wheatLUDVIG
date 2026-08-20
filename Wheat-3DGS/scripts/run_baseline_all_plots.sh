#!/usr/bin/env bash
set -eo pipefail

# ─── Wheat3DGS Vanilla Baseline - All Plots Runner ──────────────────────────
# Usage: bash run_baseline_all_plots.sh [first_plot]
# Runs plot_461 first (gate), then batches 462-467.
# ──────────────────────────────────────────────────────────────────────────────

PROJ="/data/fj/新课题-结合wheat3dgs和高斯压缩"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Optional: start from a given plot id (e.g. 463 to skip 461/462)
FIRST_PLOT="${1:-461}"

echo "=== Wheat3DGS Vanilla Baseline - All Plots ==="
echo "  Starting from plot_${FIRST_PLOT}"
echo "  $(date)"

PLOTS=""
for pid in 461 462 463 464 465 466 467; do
    if (( pid >= FIRST_PLOT )); then
        PLOTS="${PLOTS} ${pid}"
    fi
done

echo "  Plots to process:${PLOTS}"
echo ""

FAILED=""
for pid in $PLOTS; do
    echo ""
    echo "############################################################"
    echo "##  PROCESSING plot_${pid}"
    echo "############################################################"
    if ! bash "${SCRIPT_DIR}/run_baseline_single_plot.sh" "${pid}"; then
        echo "!! plot_${pid} FAILED"
        FAILED="${FAILED} ${pid}"
    else
        echo "!! plot_${pid} PASSED"
    fi
done

echo ""
echo "=== ALL PLOTS COMPLETE ==="
if [[ -n "$FAILED" ]]; then
    echo "  FAILED plots:${FAILED}"
    exit 1
else
    echo "  All plots PASSED."
fi

# Generate summary CSVs
echo ""
echo "=== Generating aggregated CSVs ==="
python3 "${SCRIPT_DIR}/aggregate_baseline_results.py" \
    || echo "WARNING: aggregate_baseline_results.py failed (continuing)"

echo ""
echo "=== Done: $(date) ==="
