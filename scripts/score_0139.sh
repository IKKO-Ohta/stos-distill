#!/usr/bin/env bash
# PHerc0139 check (not in the released model's training): 5 segments with human ink labels on the 9.362 um scan.
#    score_0139.sh <checkpoint.pt> [name]
set -euo pipefail
source "$(dirname "$0")/env.sh"
P="$ROOT/points/PHerc0139.npz"
[ -s "$P" ] || python "$HERE/stos_distill/points_s3seg.py" --scroll PHerc0139 --volume-id 20250728140407 --label-date 20260918 \
  --out "$P" --root "$ROOT/vols"
python "$HERE/stos_distill/eval_points.py" --checkpoint "$1" --points "$P" \
  --volume "$ROOT/vols/PHerc0139-20250728140407-9.362um-1.2m-113keV-masked.zarr" --out "$ROOT/PHerc0139_${2:-$(basename "$1" .pt)}.json"
