#!/bin/bash
# SHREC15 非刚性形状分类：训练后在留出集上评估。
set -u
cd "$(dirname "$0")/../.." || exit 1
export PATH=/home/vipuser/miniconda3/bin:$PATH
RUN="$1"
if [ -z "$RUN" ]; then RUN=experiments/shrec15/runs/pointnetpp_classification/$(date +%Y%m%d-%H%M%S); fi
mkdir -p "$RUN"
python -u -B experiments/shrec15/run.py train --model pointnetpp.classification \
  --epochs 100 --batch-size 16 --num-points 1024 --workers 8 --device cuda \
  --run-dir "$RUN" >> "$RUN/console.log" 2>&1
echo "TRAIN_RC=$?" >> "$RUN/console.log"
python -u -B experiments/shrec15/run.py test --checkpoint "$RUN/checkpoints/best_model.pth" \
  --batch-size 16 --workers 8 --device cuda >> "$RUN/console.log" 2>&1
echo TRAIN_ALL_DONE >> "$RUN/console.log"
