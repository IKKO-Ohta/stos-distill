"""Score a stos checkpoint on a point set with human ink labels (points_s3seg.py output, or any npz in that format).
This is the script used for the PHerc0139 and PHerc1447 checks.

Scoring as PR #2877 surface_benchmark on 9.366 um: the model's probability at each point shifted by -4..4 voxels
along the normal; "at point" (offset 0) and "band max".

    python eval_points.py --checkpoint CK --points pts.npz --volume URL_OR_PATH --out result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np




def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--weights", choices=("teacher", "student"), default="teacher")
    ap.add_argument("--points", type=Path, required=True)
    ap.add_argument("--volume", required=True, help="volume (URL or local raw zarr)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offsets", type=int, nargs="+", default=list(range(-4, 5)))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--volume-cache-dir", default=None)
    ap.add_argument("--volume-cache-max-gb", type=float, default=None)
    ap.add_argument("--save-pred", type=Path, default=None, help="npz of per-point predictions")
    ap.add_argument("--box", type=int, nargs=6, default=None, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
                    help="local copy holds only this box (zeros outside): refuse unless every cube stays inside")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"--out {args.out} exists: refusing to overwrite")

    import torch
    from vc_reader import tifxyz

    from vesuvius.ink_detection.stos.infer import infer_surface
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.stos.surface_benchmark import _open, roc_auc

    P = np.load(args.points)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, weights=args.weights, device=device)
    model.eval()
    step = model.config.view_side // 2
    use_autocast = device.type == "cuda" and args.precision == "bfloat16"
    if args.box is not None:
        z0, z1, y0, y1, x0, x1 = args.box
        reach = model.config.view_side + max(abs(o) for o in args.offsets) + 2
        for w in [str(s) for s in P["segments"]]:
            q = P[f"{w}/zyx"]
            lo, hi = q.min(0) - reach, q.max(0) + reach
            if lo[0] < z0 or lo[1] < y0 or lo[2] < x0 or hi[0] > z1 or hi[1] > y1 or hi[2] > x1:
                raise SystemExit(f"{w}: cubes reach zyx {lo.round()}..{hi.round()}, outside the local box {args.box}")
    volume = _open(args.volume, args.volume_cache_dir, args.volume_cache_max_gb)
    rows, saved = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for w in [str(s) for s in P["segments"]]:
            zyx = P[f"{w}/zyx"].astype(np.float64)
            nrm = P[f"{w}/normal"].astype(np.float64)
            ink = P[f"{w}/ink"].astype(bool)
            band = []
            for off in args.offsets:
                p = zyx + off * nrm
                xyz = p[:, ::-1].astype(np.float32)[:, None, :]  # (N, 1, 3) in x, y, z
                d = Path(tmp) / f"{w}_{off:+03d}.tifxyz"
                tifxyz.write(str(d), tifxyz.Surface(xyz, scale=(1.0, 1.0)), overwrite=True, mask=False)
                pred = infer_surface(model, volume, d, scale=1.0, batch_size=args.batch_size, step=step,
                                     device=device, use_autocast=use_autocast)
                band.append(np.asarray(pred, dtype=np.float64).reshape(-1))
            band = np.stack(band)
            ok = np.isfinite(band).all(0)
            at = band[args.offsets.index(0)]
            mx = band.max(0)
            saved.update({f"{w}/at": at.astype(np.float32), f"{w}/max": mx.astype(np.float32), f"{w}/ink": ink,
                          f"{w}/ok": ok})
            rows[w] = {
                "points": int(ok.sum()), "points_total": int(len(ink)), "ink_fraction": float(ink[ok].mean()),
                "9um at point": roc_auc(at[ok & ink], at[ok & ~ink]),
                "9um band max": roc_auc(mx[ok & ink], mx[ok & ~ink]),
                "per_offset": {str(o): roc_auc(b[ok & ink], b[ok & ~ink]) for o, b in zip(args.offsets, band)},
            }
            print(w, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[w].items() if k != "per_offset"},
                  flush=True)
    names = ("9um at point", "9um band max")
    result = {
        "checkpoint": {"path": str(args.checkpoint), "sha256": sha256(args.checkpoint), "weights": args.weights},
        "points": {"path": str(args.points), "sha256": sha256(args.points)},
        "volume": args.volume, "offsets_voxels": args.offsets, "precision": args.precision, "step": step,
        "segments": rows,
        "mean_over_segments": {n: float(np.mean([r[n] for r in rows.values()])) for n in names},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False))
    if args.save_pred is not None:
        np.savez_compressed(args.save_pred, **saved)
    print("mean over segments:", {k: round(v, 4) for k, v in result["mean_over_segments"].items()})


if __name__ == "__main__":
    main()
