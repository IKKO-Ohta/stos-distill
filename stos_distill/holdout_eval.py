"""Score stos checkpoints on held-out pseudo-labels (teacher-confident ink / background) of unseen segments.

Used for checkpoint and hyper-parameter selection, so that PHerc0841 is only ever used for the final report.
Points are restricted to a few canvas tiles per segment so the model's windows are shared between points.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch


def roc_auc(pos, neg):
    from vesuvius.ink_detection.stos.surface_benchmark import roc_auc as _auc

    return _auc(pos, neg)


def load_points(parquet: Path, tiles: int, tile_px: int, seed: int):
    import pyarrow.parquet as pq

    t = pq.read_table(parquet).to_pydict()
    seg = np.array([s.rsplit(":", 2)[0] for s in t["scribble_id"]])
    cy = np.array([int(s.rsplit(":", 2)[1]) for s in t["scribble_id"]])
    cx = np.array([int(s.rsplit(":", 2)[2]) for s in t["scribble_id"]])
    pts = np.array(t["points_zyx"], dtype=np.float64)  # (N, K, 3)
    ink = np.array([lab == "ink" for lab in t["label"]])
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(ink), bool)
    for s in np.unique(seg):
        m = seg == s
        ty, tx = cy[m] // tile_px, cx[m] // tile_px
        keys = ty * 100000 + tx
        uk, cnt = np.unique(keys, return_counts=True)
        good = [k for k, c in zip(uk, cnt) if 0.1 < ink[m][keys == k].mean() < 0.9 and c >= 50]
        for k in rng.permutation(good)[:tiles]:
            idx = np.flatnonzero(m)[keys == k]
            keep[idx] = True
    return seg[keep], pts[keep], ink[keep]


def predict_points(model, volume, pts_NK3, *, batch_size, step, device, use_autocast, workdir):
    """Probability at every polyline point: (N, K)."""
    from vc_reader import tifxyz
    from vesuvius.ink_detection.stos.infer import infer_surface

    N, K, _ = pts_NK3.shape
    xyz = pts_NK3.reshape(1, N * K, 3)[..., ::-1].astype(np.float32)
    d = workdir / "pts.tifxyz"
    tifxyz.write(str(d), tifxyz.Surface(np.ascontiguousarray(xyz), scale=(1.0, 1.0)), overwrite=True, mask=False)
    prob = infer_surface(model, volume, d, scale=1.0, batch_size=batch_size, step=step, device=device,
                         use_autocast=use_autocast)
    return np.asarray(prob, dtype=np.float64).reshape(N, K)


def main() -> None:
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.stos.surface_benchmark import _open

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="manifest_holdout.json from gen_pseudo")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tiles", type=int, default=3)
    ap.add_argument("--tile-px", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--volume-cache-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entries = json.loads(args.manifest.read_text())
    data = []
    for e in entries:
        seg, pts, ink = load_points(Path(e["labels"]), args.tiles, args.tile_px, args.seed)
        vol = _open(e["volume"], e.get("cache_dir") or args.volume_cache_dir, e.get("cache_max_gb"))
        data.append((e["name"], seg, pts, ink, vol))
        print(e["name"], "points", len(ink), "ink", int(ink.sum()))
    results = {}
    for ck in args.checkpoints:
        model, _ = load_checkpoint(ck, weights="teacher", device=device)
        model.eval()
        step = model.config.view_side // 2
        row = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, seg, pts, ink, vol in data:
                prob = predict_points(model, vol, pts, batch_size=args.batch_size, step=step, device=device,
                                      use_autocast=device.type == "cuda", workdir=Path(tmp))
                k0 = pts.shape[1] // 2
                for agg, p in (("point", prob[:, k0]), ("band_max", np.nanmax(prob, axis=1))):
                    ok = np.isfinite(p)
                    for s in np.unique(seg):
                        m = ok & (seg == s)
                        row[f"{s}/{agg}"] = roc_auc(p[m & ink], p[m & ~ink])
        aggs = {}
        for agg in ("point", "band_max"):
            vals = [v for k, v in row.items() if k.endswith("/" + agg) and np.isfinite(v)]
            aggs[f"mean_{agg}"] = float(np.mean(vals)) if vals else float("nan")
        results[str(ck)] = {"segments": row, **aggs}
        print(ck.name, {k: round(v, 4) for k, v in aggs.items()})
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
