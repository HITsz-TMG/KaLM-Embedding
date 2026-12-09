#!/usr/bin/env bash
set -euo pipefail

# Configure the model, data, and launch settings in train.sh first.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/train.sh" --use_focal True --gamma 0.5 "$@"
