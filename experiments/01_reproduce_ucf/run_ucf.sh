#!/usr/bin/env bash
set -euo pipefail

experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${UCF_PYTHON:-/home/naeem/miniconda3/envs/deepfake-week5/bin/python}
cd -- "$experiment_dir/DeepfakeBench"

export PYTHONPATH="$PWD/.runtime/packages${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1

exec "$python_bin" training/train.py \
    --detector_path training/config/detector/ucf.yaml \
    --no-save_feat "$@"
