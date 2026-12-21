#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TZ=Asia/Taipei PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
PY=${UCF_PYTHON:-"$HOME/miniconda3/envs/deepfake-week5/bin/python"}
mkdir -p runs/{paper,sbi} "$MPLCONFIGDIR"
exec 9>runs/service.lock
flock -n 9 || exit 1
exec >>runs/pipeline.log 2>&1
trap 'echo "$(date -Is) failed at line $LINENO"' ERR
echo "$(date -Is) start"
if [[ ! -s cache/train_landmarks.npy ]]; then "$PY" data.py; fi
for variant in paper sbi; do
    echo "$(date -Is) train $variant"
    "$PY" fit.py "$variant" >> "runs/$variant/train.log" 2>&1
    test -s "runs/$variant/trained.json"
done
echo "$(date -Is) score both checkpoints"
"$PY" score.py
"$PY" summarize.py
echo "$(date -Is) complete"
