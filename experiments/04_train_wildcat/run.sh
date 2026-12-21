#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TZ=Asia/Taipei
export MPLCONFIGDIR="$PWD/cache/matplotlib"
PY=${UCF_PYTHON:-"$HOME/miniconda3/envs/deepfake-week5/bin/python"}
DATA=${UCF_DATA:-"$HOME/datasets"}
OUT="$PWD/runs/ff_all_1024"
E3="$PWD/../03_ucf_wildcat"
mkdir -p "$OUT" "$MPLCONFIGDIR"
exec >> "$OUT/pipeline.log" 2>&1
exec 9>"$OUT/run.lock"
flock -n 9 || exit 1
trap 'echo "$(date -Is) failed at line $LINENO"' ERR
echo "$(date -Is) start"
if [[ ! -f "$OUT/trained.json" ]]; then
    "$PY" prepare.py "$DATA"
    resume=()
    if [[ -f "$OUT/latest.pt" ]]; then resume=(--resume); fi
    "$PY" train.py "$OUT" "${resume[@]}" >> "$OUT/train.log" 2>&1
fi
test -f "$OUT/trained.json"
test -f "$OUT/best.pth"
"$PY" -c 'import json, hashlib, pathlib, sys
p = pathlib.Path(sys.argv[1])
if hashlib.sha256((p / "best.pth").read_bytes()).hexdigest() != json.loads((p / "trained.json").read_text())["checkpoint_sha256"]:
    raise ValueError("Checkpoint does not match completed training")' "$OUT"
echo "$(date -Is) external evaluation"
if [[ ! -f "$OUT/runs/DFDC.npz" ]]; then
    "$PY" "$E3/extract.py" --output "$OUT/runs" --checkpoint "$OUT/best.pth" --rgb-root "$DATA/rgb"
fi
"$PY" "$E3/evaluate.py" --input "$OUT/runs" --output "$OUT/heads.json"
"$PY" "$E3/holdout.py" "$DATA" --output "$OUT/runs" --checkpoint "$OUT/best.pth"
"$PY" compare.py "$OUT"
echo "$(date -Is) complete"
