"""Per-tile AUC on PHerc0841 (9.366 um band max) from saved ens_bench bands, to pick figure windows honestly,
including places where the distilled model is worse than the released one. Reads only saved predictions.
  python tile_auc.py --npz distilled=bands/distilled.npz --npz stos=bands/stos.npz --cache-dir cache/bench --out t.json"""
import argparse
import json
from pathlib import Path

import numpy as np
from vesuvius.ink_detection.stos import surface_benchmark as sb

ap = argparse.ArgumentParser()
ap.add_argument("--npz", action="append", required=True)
ap.add_argument("--cache-dir", type=Path, required=True)
ap.add_argument("--sub", type=int, default=2, help="split each 104 tile into sub x sub windows")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
srcs = {k: np.load(v) for k, v in (s.split("=", 1) for s in a.npz)}
rows = []
for seg, tiles in sb.DEFAULT_TILES.items():
    pts = sb.segment_points(seg, a.cache_dir)
    for ty, tx in tiles:
        n = sb.TILE // a.sub
        for sy in range(a.sub):
            for sx in range(a.sub):
                y0, x0 = ty + sy * n, tx + sx * n
                row = {"segment": seg, "tile": [ty, tx], "window": [y0, x0, n]}
                for name, d in srcs.items():
                    y, x, b = d[f"{seg}/y"], d[f"{seg}/x"], d[f"{seg}/band"].astype(np.float32).max(0)
                    m = (y >= y0) & (y < y0 + n) & (x >= x0) & (x < x0 + n) & np.isfinite(b)
                    ink = pts.ink[y[m], x[m]]
                    row["points"], row["ink_fraction"] = int(m.sum()), float(ink.mean()) if m.any() else 0.0
                    row[name] = sb.roc_auc(b[m][ink], b[m][~ink]) if 0 < ink.sum() < m.sum() else None
                rows.append(row)
                print(json.dumps(row), flush=True)
a.out.write_text(json.dumps(rows, indent=1))
