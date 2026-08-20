#!/usr/bin/env bash
# monitor_baseline.sh
# Polls plot_461 pipeline state every 10 min; appends to status file.
# Exits when Stage 4 marker appears (seg done) OR process dies.
PROJ="/data/fj/新课题-结合wheat3dgs和高斯压缩"
STATUS="${PROJ}/baseline_results/monitor_plot461_status.txt"
SEGLOG="${PROJ}/baseline_results/logs/plot_461/stage04_seg.log"
SEGDIR="${PROJ}/output/vanilla_baseline/plot_461/wheat-head/run1"
echo "=== monitor start $(date '+%F %T') ===" > "$STATUS"
while true; do
  seg_pid=$(pgrep -f "run_3d_seg.py -s ${PROJ}/dataset/plot_461" || true)
  cnt=$(ls "${SEGDIR}/count/" 2>/dev/null | wc -l)
  ply=$(ls "${SEGDIR}/ply/" 2>/dev/null | wc -l)
  mask=$(grep -aoE "[0-9]+/3071" "$SEGLOG" 2>/dev/null | tail -1)
  proc=$(grep -aoE "Processed masks [0-9]+ / [0-9]+" "$SEGLOG" 2>/dev/null | tail -1)
  stage=$(ls "${PROJ}/baseline_results/logs/plot_461/" | grep -c "stage.*_done" || true)
  {
    echo "$(date '+%T') mask=$mask proc=[$proc] heads=$cnt plies=$ply stage_markers=$stage alive=${seg_pid:+yes}"
  } >> "$STATUS"
  # exit conditions
  if [[ -f "${PROJ}/baseline_results/logs/plot_461/.stage_4_done" ]]; then
    echo "=== SEG STAGE DONE at $(date '+%F %T') ===" >> "$STATUS"; break
  fi
  if [[ -z "$seg_pid" ]]; then
    echo "=== run_3d_seg process gone at $(date '+%F %T') ===" >> "$STATUS"; break
  fi
  sleep 600
done
echo "monitor finished $(date '+%F %T')" >> "$STATUS"