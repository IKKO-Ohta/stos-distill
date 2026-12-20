#!/usr/bin/env bash
# 3. PHerc0841 surface benchmark (human labels) for one checkpoint; about 46 min on a GPU.
#    bench.sh <checkpoint.pt>      expected for the released distilled weights: 9.4 um band max ~0.67
set -euo pipefail
source "$(dirname "$0")/env.sh"
python "$HERE/stos_distill/prefetch.py" bench --root "$ROOT/vols" --cache-dir "$ROOT/cache/bench"
VOLS=($(python -c "import json;d=json.load(open('$ROOT/vols/bench_volumes.json'));print(' '.join(f'--volume {k}={v}' for k,v in d.items()))"))
python -m vesuvius.ink_detection.stos.surface_benchmark --checkpoint "$1" --out "$ROOT/bench_$(basename "$1" .pt).json" \
  --cache-dir "$ROOT/cache/bench" "${VOLS[@]}"
