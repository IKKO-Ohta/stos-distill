"""PHerc0841 surface benchmark for several ink sources side by side, and their ensembles, on the same points.

Sources (any number, each NAME=PATH):
  --ckpt  NAME=checkpoint.pt   a stos checkpoint, run on the scan as surface_benchmark does
  --zarr  NAME=pred.zarr       a 3D ink probability volume on the scan's voxel grid (zyx, same origin; uint8 0-255
                               or float 0-1), read at the nearest voxel of each shifted point
  --npz   NAME=points.npz      a band saved by an earlier run (--save-dir), so ensembles can be redone without the GPU

Every source is read at the mesh point and at the same offsets along the normal as surface_benchmark
(9.366 um: -4..4 voxels; 2.403 um: -16..16 step 4). For each source the point and the band max are scored; then, for
every subset of two or more sources, the per-point band maxima are combined by mean, max and mean rank (ranks within
the segment, so sources on different scales mix fairly), and "band max of the mean" (mean per offset, then max).
AUC per segment and the mean over the three segments, as surface_benchmark reports them.

    ens_bench.py --scan 9.366um --ckpt distilled=runs/run0/checkpoint-10000.pt --zarr incrop=pred/incrop.zarr --out x.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from vesuvius.ink_detection.stos import surface_benchmark as sb


def pairs(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path:
            raise ValueError(f"{item}: expected NAME=PATH")
        out.append((name, path))
    return out


def open_pred(path: str):
    """(volume, scale) for a prediction volume: a raw zarr through stos, else any zarr stos/vesuvius can open."""
    vol = sb._open(path, None, None)
    dtype = np.dtype(getattr(vol, "dtype", np.uint8))
    return vol, (255.0 if dtype == np.uint8 else 1.0)


def read_points(vol, zyx: np.ndarray, block: int = 64) -> np.ndarray:
    """Values at integer zyx (K, 3); points outside the volume are NaN. Reads one block-sized box per occupied block."""
    shape = np.array(vol.shape[-3:])
    out = np.full(len(zyx), np.nan, dtype=np.float32)
    inside = ((zyx >= 0) & (zyx < shape)).all(1)
    idx = np.flatnonzero(inside)
    if not len(idx):
        return out
    if hasattr(vol, "read_voxels"):
        z, y, x = zyx[idx].T
        out[idx] = vol.read_voxels(z, y, x).astype(np.float32)
        return out
    keys = zyx[idx] // block
    order = np.lexsort(keys.T[::-1])
    keys, idx = keys[order], idx[order]
    cut = np.flatnonzero((np.diff(keys, axis=0) != 0).any(1)) + 1
    for part in np.split(np.arange(len(idx)), cut):
        sub = idx[part]
        lo = zyx[sub].min(0)
        hi = zyx[sub].max(0) + 1
        box = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        loc = zyx[sub] - lo
        out[sub] = box[loc[:, 0], loc[:, 1], loc[:, 2]].astype(np.float32)
    return out


def read_zarr_band(path: str, xyz: np.ndarray, normal: np.ndarray, points: np.ndarray, offsets) -> np.ndarray:
    vol, scale = open_pred(path)
    band = np.full((len(offsets),) + points.shape, np.nan, dtype=np.float32)
    for i, o in enumerate(offsets):
        p = xyz[points] + o * normal[points]
        zyx = np.rint(p[:, ::-1]).astype(np.int64)
        band[i][points] = read_points(vol, zyx) / scale
    return band


def rank01(v: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = np.full(v.shape, np.nan, dtype=np.float64)
    vals = v[ok]
    order = np.argsort(vals, kind="mergesort")
    r = np.empty(len(vals))
    r[order] = np.arange(len(vals))
    out[ok] = r / max(len(vals) - 1, 1)
    return out


def main() -> None:
    from vesuvius.ink_detection.stos.model import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", choices=tuple(sb.SCANS), default="9.366um")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--zarr", action="append", default=[])
    ap.add_argument("--npz", action="append", default=[])
    ap.add_argument("--ct", action="store_true", help="also save the CT value band of the scan as source 'ct'")
    ap.add_argument("--offsets", type=int, nargs="+", default=None, help="normal offsets (voxels); default as surface_benchmark")
    ap.add_argument("--volume", action="append", default=[], metavar="SCAN=PATH")
    ap.add_argument("--tiles", default="default")
    ap.add_argument("--segments", nargs="+", default=list(sb.SEGMENTS))
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "stos_surface_benchmark")
    ap.add_argument("--device", default=None)
    ap.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--save-dir", type=Path, default=None, help="write <name>.npz bands for later --npz runs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    scan = args.scan
    offsets = tuple(args.offsets) if args.offsets else sb.OFFSETS[scan]
    if 0 not in offsets:
        raise ValueError("--offsets must include 0")
    centre = offsets.index(0)
    tiles = sb.DEFAULT_TILES if args.tiles == "default" else None if args.tiles == "all" else json.loads(
        Path(args.tiles).read_text())
    locs = {s: u for s, (_, u) in sb.SCANS.items()}
    for item in args.volume:
        k, _, v = item.partition("=")
        locs[k] = v
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_autocast = device.type == "cuda" and args.precision == "bfloat16"

    # bands[name][segment] = (O, H, W)
    segs = {}
    for segment in args.segments:
        pts = sb.segment_points(segment, args.cache_dir)
        points = pts.strict
        if tiles is not None:
            points = points & sb.tile_mask(points.shape, [tuple(t) for t in tiles.get(segment, [])])
        xyz = pts.xyz[scan]
        normal = sb.normals(xyz)
        points = points & np.isfinite(normal).all(-1)
        segs[segment] = (pts, points, xyz, normal)

    bands: dict[str, dict[str, np.ndarray]] = {}
    for name, path in pairs(args.npz):
        d = np.load(path)
        bands[name] = {}
        for segment, (pts, points, _, _) in segs.items():
            b = np.full((len(offsets),) + points.shape, np.nan, dtype=np.float32)
            b[:, d[f"{segment}/y"], d[f"{segment}/x"]] = d[f"{segment}/band"]
            bands[name][segment] = b
    for name, path in pairs(args.zarr):
        bands[name] = {s: read_zarr_band(path, xyz, n, p, offsets) for s, (_, p, xyz, n) in segs.items()}
        print(name, "read", flush=True)
    if args.ct:
        ctvol = sb._open(locs[scan], None, None)
        bands["ct"] = {}
        for segment, (_, p, xyz, n) in segs.items():
            b = np.full((len(offsets),) + p.shape, np.nan, dtype=np.float32)
            for i, o in enumerate(offsets):
                b[i][p] = read_points(ctvol, np.rint((xyz[p] + o * n[p])[:, ::-1]).astype(np.int64))
            bands["ct"][segment] = b
    if args.ckpt:
        volume = sb._open(locs[scan], None, None)
        with tempfile.TemporaryDirectory() as tmp:
            for name, path in pairs(args.ckpt):
                model, _ = load_checkpoint(Path(path), weights="teacher", device=device)
                model.eval()
                step = model.config.view_side // 2
                bands[name] = {}
                for segment, (pts, points, xyz, normal) in segs.items():
                    bands[name][segment] = sb.predict_band(
                        model, volume, xyz, normal, points, offsets, batch_size=args.batch_size, step=step,
                        device=device, use_autocast=use_autocast, workdir=Path(tmp)).astype(np.float32)
                print(name, "predicted", flush=True)
                del model
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        for name, per in bands.items():
            out = {}
            for segment, b in per.items():
                y, x = np.nonzero(segs[segment][1])
                out[f"{segment}/y"], out[f"{segment}/x"] = y, x
                out[f"{segment}/band"] = b[:, y, x].astype(np.float16)
            out["offsets"] = np.array(offsets)
            np.savez_compressed(args.save_dir / f"{name}.npz", **out)

    names = [n for n in bands if n != "ct"]
    rows = {}
    for segment, (pts, points, _, _) in segs.items():
        preds = {}
        for n in names:
            b = bands[n][segment]
            preds[f"{n} point"] = b[centre]
            with np.errstate(all="ignore"):
                preds[f"{n} band max"] = np.nanmax(b, axis=0) if np.isfinite(b).any() else b[centre]
        ok = points.copy()
        for v in preds.values():
            ok &= np.isfinite(v)
        for k in range(2, len(names) + 1):
            for combo in itertools.combinations(names, k):
                tag = "+".join(combo)
                bm = np.stack([preds[f"{n} band max"] for n in combo])
                preds[f"[{tag}] mean of band max"] = bm.mean(0)
                preds[f"[{tag}] max of band max"] = bm.max(0)
                preds[f"[{tag}] mean rank of band max"] = np.mean([rank01(x, ok) for x in bm], axis=0)
                preds[f"[{tag}] band max of mean"] = np.stack([bands[n][segment] for n in combo]).mean(0).max(0)
        row = {"points": int(ok.sum()), "ink_fraction": float(pts.ink[ok].mean())}
        for key, v in preds.items():
            row[key] = sb.roc_auc(v[ok & pts.ink], v[ok & ~pts.ink])
        for n in names:  # how much of the evaluated area a source actually covers (0 = not inferred)
            row[f"{n} nonzero fraction"] = float((preds[f"{n} band max"][ok] > 0).mean())
        rows[segment] = row
        print(segment, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    keys = [k for k in next(iter(rows.values())) if k not in ("points", "ink_fraction")]
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in keys}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"scan": scan, "offsets": list(offsets), "tiles": tiles, "sources": {
        "ckpt": args.ckpt, "zarr": args.zarr, "npz": args.npz}, "segments": rows, "mean_over_segments": mean},
        indent=1))
    print("mean over segments:")
    for k, v in sorted(mean.items(), key=lambda kv: -kv[1]):
        print(f"  {v:.3f}  {k}")


if __name__ == "__main__":
    main()
