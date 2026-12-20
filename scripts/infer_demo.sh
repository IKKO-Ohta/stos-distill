#!/usr/bin/env bash
# Smallest end-to-end check: fetch the weights, check their sha256, run stos' own inference on a 256^3 box of a public
# 9.362 um scan (PHerc0139, inside a segment with human ink labels). A few minutes on a GPU, longer on a CPU.
#    infer_demo.sh [weights.pt]
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="${1:-$ROOT/models/stos-distill-9um.pt}"
[ -s "$W" ] || { mkdir -p "$(dirname "$W")"; curl -L -o "$W" "$WEIGHTS_URL"; }
python "$HERE/stos_distill/check_sha256.py" "$W"
BBOX="${BBOX:-4377 2484 3822 4633 2740 4078}"   # z y x start, z y x end (segment w041)
python -m vesuvius.ink_detection.stos.infer --checkpoint "$W" \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr \
  --bbox $BBOX --cache-dir "$ROOT/cache/vc" --out "$ROOT/demo_ink.npz"
python - "$ROOT/demo_ink.npz" <<'PY'
import sys, numpy as np
p = np.load(sys.argv[1])["prob_DHW"]
print("ink probability", p.shape, "mean %.3f, 99th percentile %.3f, max %.3f" % (p.mean(), np.percentile(p, 99), p.max()))
PY
