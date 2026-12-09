#!/usr/bin/env bash
set -euo pipefail

# Configure train.sh with the student, launch settings, and data containing teacher_scores.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/train_focal.sh" --use_kl True --lambda_w 0.3 --temperature 0.05 "$@"
