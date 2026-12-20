"""Figure on the PHerc0841 benchmark points: human labels, the published reader-v3 map (9.366 um render) and each stos
checkpoint (band max along the normal) on the same 2.403 um mesh grid, at both scans.

  bench_fig.py --segment 20260220213127-w00 --region 300 500 256 --checkpoints a.pt b.pt --names released distilled
               --volume 2.403um=PATH --volume 9.366um=PATH --out fig.png
"""
from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch

READER = {
    "20260220213127-w00": "PHerc0841/segments/20260220213127-w00/ink-detection/PHerc0841-20260220213127-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
    "20260220214732-auto_grown_20260220144552896": "PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-detection/PHerc0841-20260220214732-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
    "20260221022814-auto_grown_20260220174252405": "PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-detection/PHerc0841-20260221022814-9.366um-1.2m-113keV-volume-20250821151531-20261019111505-reader-v3-tile384-stride192.tif",
}


def main() -> None:
    import tifffile

    from vesuvius.ink_detection.stos import surface_benchmark as sb
    from vesuvius.ink_detection.stos.model import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", default="20260220213127-w00")
    ap.add_argument("--region", type=int, nargs=3, default=[300, 500, 256], metavar=("Y", "X", "SIZE"))
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--volume", action="append", default=[])
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "stos_surface_benchmark")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scans", nargs="+", default=["9.366um", "2.403um"], choices=tuple(sb.SCANS))
    args = ap.parse_args()
    locs = {s: u for s, (_, u) in sb.SCANS.items()}
    for item in args.volume:
        k, _, v = item.partition("=")
        locs[k] = v
    vols = {s: sb._open(locs[s], None, None) for s in args.scans}
    pts = sb.segment_points(args.segment, args.cache_dir)
    y, x, n = args.region
    region = np.zeros(pts.strict.shape, bool)
    region[y : y + n, x : x + n] = True
    defined = region & np.isfinite(pts.xyz["2.403um"]).all(-1) & np.isfinite(pts.xyz["9.366um"]).all(-1)
    panels = {}
    lab = np.where(pts.strict, pts.ink.astype(np.float32), np.nan)
    panels["human ink labels (strict)"] = lab[y : y + n, x : x + n]
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "r.tif"
        urllib.request.urlretrieve(sb.BUCKET.rsplit("/", 1)[0] + "/" + READER[args.segment], f)
        ref = tifffile.imread(f).astype(np.float32)
    ry = np.clip(np.rint(pts.render_yx[..., 0]).astype(np.int64), 0, ref.shape[0] - 1)
    rx = np.clip(np.rint(pts.render_yx[..., 1]).astype(np.int64), 0, ref.shape[1] - 1)
    panels["reader-v3, 9.4 um (published)"] = np.where(defined, ref[ry, rx], np.nan)[y : y + n, x : x + n]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ck, name in zip(args.checkpoints, args.names):
        model, _ = load_checkpoint(ck, weights="teacher", device=device)
        model.eval()
        for scan in args.scans:
            xyz = pts.xyz[scan]
            nrm = sb.normals(xyz)
            ok = defined & np.isfinite(nrm).all(-1)
            with tempfile.TemporaryDirectory() as tmp:
                band = sb.predict_band(model, vols[scan], xyz, nrm, ok, sb.OFFSETS[scan], batch_size=8,
                                       step=model.config.view_side // 2, device=device,
                                       use_autocast=device.type == "cuda", workdir=Path(tmp))
            panels[f"stos {name}, {"9.4" if scan.startswith("9") else "2.4"} um"] = np.where(ok, band.max(0), np.nan)[y : y + n, x : x + n]
    np.savez_compressed(args.out.with_suffix(".npz"), **{k: v for k, v in panels.items()})
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(panels)
    cols = min(k, 4)
    rows = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, img) in zip(axes, panels.items()):
        if "labels" in name:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = np.nanpercentile(img, [50, 99.5])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1e-3, interpolation="nearest")
        ax.set_title(name, fontsize=8)
        ax.axis("off")
    for ax in axes[k:]:
        ax.axis("off")
    fig.suptitle(f"PHerc0841 {args.segment} (held out), mesh rows {y}-{y + n}, cols {x}-{x + n} (48 um/px)", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
