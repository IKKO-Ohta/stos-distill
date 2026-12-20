#!/usr/bin/env bash
# 1. Pseudo-labels from the published reader-v3 / reader-v4 maps + local copies of the CT chunks training reads.
#    The exact 40 segments of the released model are in data/training_segments.csv (37 train, 3 held out).
set -euo pipefail
source "$(dirname "$0")/env.sh"
D="$ROOT/pseudo/v34w"
python "$HERE/stos_distill/gen_pseudo.py" --out "$D" --cache "$ROOT/cache/pseudo" --cache-root "$ROOT/cache/vc" \
  --teacher reader-v3 --teacher2 reader-v4 --tiles 8 --tile-px 640 --per-segment 6000 --hires-window 96 \
  --segment-list "$HERE/data/training_segments.csv" \
  --holdout 20250926165636-auto_trace_20250926165636789 20250919125754-auto_grown_20250919055754487_inp_hr 20250905172054-1_b2
python "$HERE/stos_distill/prefetch.py" manifest "$D/manifest_holdout.json" "$D/manifest_holdout_local.json" --root "$ROOT/vols" --margin 128
python "$HERE/stos_distill/prefetch.py" manifest "$D/manifest_train.json" "$D/manifest_train_local.json" --root "$ROOT/vols" --margin 128
# keep the 9 um scans only (the released model was trained without the 2.4 um copies)
python - "$D/manifest_train_local.json" "$D/manifest_train_9um.json" <<'PY'
import json, re, sys
es = json.load(open(sys.argv[1]))
res = lambda e: float((re.search(r"-(\d+\.\d+)um", e.get("source_volume", e["volume"])) or [0, 0])[1])
keep = [e for e in es if res(e) >= 3.0]
print("training entries:", [e["name"] for e in keep])
json.dump(keep, open(sys.argv[2], "w"), indent=1)
PY
