"""Check a weights file against weights.sha256 at the repository root."""
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
want = {}
for line in (Path(__file__).resolve().parents[1] / "weights.sha256").read_text().splitlines():
    if line.strip():
        h, name = line.split()
        want[name.lstrip("*")] = h
h = hashlib.sha256()
with open(path, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
got = h.hexdigest()
if want.get(path.name) != got:
    sys.exit(f"{path}: sha256 {got} does not match weights.sha256 ({want.get(path.name)})")
print(f"{path.name}: sha256 ok")
