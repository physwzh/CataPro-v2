#!/usr/bin/env bash
# Train dual-residual on kcat using the released configuration for each fold.
# Run with --help for options. Examples from this directory:
#   bash train.sh --fold 3 --device cuda:0
#   bash train.sh --all-folds --device cuda:0
set -euo pipefail

task="kcat"
method="dual-residual"
method_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_executable="${PYTHON:-python}"

# The shared launcher reads foldN/run_config.json and starts common.train.
exec "$python_executable" "$method_dir/../../run_training.py" "$@" \
    --task "$task" --method "$method"
