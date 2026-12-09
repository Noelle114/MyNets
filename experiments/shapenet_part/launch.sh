#!/usr/bin/env bash
# ShapeNetPart 分割实验的 Linux 启动脚本，对应同目录的 launch.cmd。
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_exe="${PYTHON:-python}"
script="$here/run.py"

case "${1:-}" in
    quick) train_options=(--epochs 1 --batch-size 4 --max-batches 2); eval_options=(--batch-size 4 --max-batches 2) ;;
    train|"") train_options=(); eval_options=() ;;
    *) echo "Usage: $0 [quick or train]" >&2; exit 2 ;;
esac

run_path="$here/runs/pointnet/$(date +%Y%m%d-%H%M%S-%3N)"
checkpoint="$run_path/checkpoints/best_model.pth"

echo "Run directory: $run_path"
"$python_exe" -B "$script" train --run-dir "$run_path" "${train_options[@]}"
"$python_exe" -B "$script" validate --checkpoint "$checkpoint" "${eval_options[@]}"
"$python_exe" -B "$script" test --checkpoint "$checkpoint" "${eval_options[@]}"

echo "Finished. Best checkpoint: $checkpoint"
