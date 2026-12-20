#!/usr/bin/env bash
# 2. Fine-tune the released stos on the pseudo-labels (about 1 h on an RTX 3090 Ti).
#    train.sh <run-name> [extra stos train args, e.g. --seed 1]
#    Faster, same result within the seed spread: replace "--batch-size 8 --parts 2" by "--batch-size 16 --parts 1 --compile".
set -euo pipefail
source "$(dirname "$0")/env.sh"
RUN="$ROOT/runs/$1"; shift
python -m vesuvius.ink_detection.stos.train --run "$RUN" --manifest "$ROOT/pseudo/v34w/manifest_train_9um.json" \
  --init-from "$STOS_RELEASED" --updates 10000 --batch-size 8 --parts 2 --learning-rate 1e-4 --final-learning-rate 1e-5 \
  --warmup 200 --cooldown-from 8000 --cooldown-updates 2000 "$@"
# agreement with the teacher on the 3 held-out segments (used only to pick checkpoints; not accuracy)
python "$HERE/stos_distill/holdout_eval.py" --checkpoints "$STOS_RELEASED" "$RUN"/checkpoint-*.pt \
  --manifest "$ROOT/pseudo/v34w/manifest_holdout_local.json" --out "$RUN/holdout_eval.json"
