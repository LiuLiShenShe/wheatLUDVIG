#!/bin/bash
# Serial LUDVIG eval at scale=0.5 (single process per GPU to avoid OOM).
cd /data/fj/wheat3dgs结合LUDVIG
EXP=experiments/task2_ludvig_controlled/plot_461
LAB=$EXP/ludvig/labels.npy
ROWS=$EXP/rows05_ludvig; mkdir -p $ROWS
CAMS="FPWW036_SR0461_1_FIP2_cam_11 FPWW036_SR0461_1_FIP2_cam_12 FPWW036_SR0461_6_FIP2_cam_11 FPWW036_SR0461_6_FIP2_cam_12 FPWW036_SR0461_FIP2_cam_11 FPWW036_SR0461_FIP2_cam_12"
for c in $CAMS; do
  if [ -f "$ROWS/ludvig_$c.csv" ]; then echo "skip $c"; continue; fi
  echo "=== $c ==="
  CUDA_VISIBLE_DEVICES=1 conda run -n wheat3dgs_ludvig python scripts/task2_eval_onecam.py \
    --labels_path $LAB --tag ludvig --cam $c --out $ROWS/ludvig_$c.csv --scale 0.5 --device 0 \
    2>&1 | tr '\r' '\n' | grep -E "fg_iou|Error|Traceback|CUDA|OutOfMemory"
done
echo "ALL DONE"
