# Shared settings for the scripts. ROOT holds caches, local CT copies, pseudo-labels and runs (~190 GB at most).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$HERE/work}"
STOS_RELEASED="${STOS_RELEASED:-$ROOT/models/stos-25.57m-linear-fs4.pt}"   # huggingface.co/scrollprize/stos
mkdir -p "$ROOT"
WEIGHTS_URL="${WEIGHTS_URL:-https://github.com/IKKO-Ohta/stos-distill/releases/download/v1.0.0/stos-distill-9um.pt}"
