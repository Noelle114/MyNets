#!/bin/bash
# ScanNet v2 语义分割：训练后自动在验证集上评估。
set -u
cd "$(dirname "$0")/../.." || exit 1
export PATH=/home/vipuser/miniconda3/bin:$PATH
RUN="$1"
if [ -z "$RUN" ]; then RUN=experiments/scannet/runs/pointnetpp_segmentation/$(date +%Y%m%d-%H%M%S); fi
mkdir -p "$RUN"
python -u -B experiments/scannet/run.py train --model pointnetpp.segmentation \
  --epochs 100 --batch-size 16 --num-points 4096 --workers 8 --device cuda \
  --run-dir "$RUN" >> "$RUN/console.log" 2>&1
echo "TRAIN_RC=$?" >> "$RUN/console.log"
python -u -B experiments/scannet/run.py validate --checkpoint "$RUN/checkpoints/best_model.pth" \
  --batch-size 16 --workers 8 --device cuda >> "$RUN/console.log" 2>&1
echo VALIDATE_ALL_DONE >> "$RUN/console.log"
