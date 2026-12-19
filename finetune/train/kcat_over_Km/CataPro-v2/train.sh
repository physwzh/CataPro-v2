#!/usr/bin/env bash
# Train CataPro-v2 on kcat_over_Km using the released configuration for each fold.
# Run with --help for options. Examples from this directory:
#   bash train.sh --fold 3 --device cuda:0
#   bash train.sh --all-folds --device cuda:0
set -euo pipefail

task="kcat_over_Km"
method="CataPro-v2"
method_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_executable="${PYTHON:-python}"

# The shared launcher reads foldN/run_config.json and starts common.train.
exec "$python_executable" "$method_dir/../../run_training.py" "$@" \
    --task "$task" --method "$method"
