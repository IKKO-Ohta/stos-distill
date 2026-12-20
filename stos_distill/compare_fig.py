"""Side-by-side figure for one canvas window of a segment: CT (centre layer of the published render), the 2D
reader's published map, optional human labels, and each stos checkpoint read on the mesh (max over a band of
offsets along the normal). Also writes the raw arrays (.npz) so the figure can be re-made without the GPU.

  compare_fig.py --mesh DIR --layers URL --volume URL --window y0 x0 size [--reader TIF_URL] [--labels ZARR_URL]
                 --checkpoints a.pt b.pt --names orig distilled --out fig.png
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gen_pseudo as g  # noqa: E402


def main() -> None:
    from vc_reader import tifxyz
    from vc_reader.reader import open_node
    from vesuvius.ink_detection.stos.infer import infer_surface
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.stos.surface_benchmark import _open

    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--layers", default=None, help="published layer render (CT panel); without it the CT is read from "
                    "--volume at the mesh points and the canvas size comes from --label-dir")
    ap.add_argument("--label-dir", default=None, help="ink-labels folder with inklabels.zarr and supervision.zarr "
                    "(labels shown where supervised, grey elsewhere)")
    ap.add_argument("--volume", required=True)
    ap.add_argument("--window", type=int, nargs=3, required=True, metavar=("Y0", "X0", "SIZE"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--offsets", type=int, nargs="+", default=[-4, -2, 0, 2, 4])
    ap.add_argument("--reader", default=None)
    ap.add_argument("--labels", default=None, help="label zarr level on the same canvas (optional)")
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--volume-cache-dir", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    y0, x0, size = args.window
    s = tifxyz.read(args.mesh, mask=False)
    xyz = np.asarray(s.xyz, float).copy()
    xyz[~np.asarray(s.valid, bool)] = np.nan
    H, W = xyz.shape[:2]
    sc = float(s.scale[0])
    if args.layers:
        lay = open_node(args.layers)
        Hc, Wc = lay.shape[1:]
        mid = lay.shape[0] // 2
        ct = np.asarray(lay[mid, y0 : y0 + size, x0 : x0 + size]).astype(np.float32)
    else:
        lab0 = open_node(args.label_dir.rstrip("/") + "/inklabels.zarr/0")
        Hc, Wc = lab0.shape[-2:]
        ct = None
    cy, cx = np.meshgrid(np.arange(y0, y0 + size, args.stride), np.arange(x0, x0 + size, args.stride), indexing="ij")
    gy = (cy + 0.5 - Hc / 2) * sc + H / 2
    gx = (cx + 0.5 - Wc / 2) * sc + W / 2
    p = g.bilinear(xyz, gy, gx)
    ng = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        ng /= np.linalg.norm(ng, axis=-1, keepdims=True)
    n = g.bilinear(ng, gy, gx)
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.isfinite(p).all(-1) & np.isfinite(n).all(-1)
    vol = _open(args.volume, args.volume_cache_dir, None)
    if ct is None:
        from ens_bench import read_points

        zyx = np.rint(np.where(ok[..., None], p, 0.0)[..., ::-1]).astype(np.int64).reshape(-1, 3)
        v = read_points(vol, zyx).reshape(ok.shape)
        v[~ok] = np.nan
        ct = np.kron(np.nan_to_num(v), np.ones((args.stride, args.stride)))[:size, :size]
    panels = {"CT (render centre layer)" if args.layers else "CT (scan at the mesh)": ct}
    if args.reader:
        import tifffile

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "r.tif"
            urllib.request.urlretrieve(args.reader, f)
            r = tifffile.imread(f)
        panels["reader-v3 (published)"] = r[y0 : y0 + size, x0 : x0 + size].astype(np.float32)
    if args.labels:
        panels["human ink labels"] = np.asarray(open_node(args.labels)[y0 : y0 + size, x0 : x0 + size]).astype(np.float32)
    if args.label_dir:
        d = args.label_dir.rstrip("/")
        ink = np.asarray(open_node(d + "/inklabels.zarr/0")[y0 : y0 + size, x0 : x0 + size]) > 0
        sup = np.asarray(open_node(d + "/supervision.zarr/0")[y0 : y0 + size, x0 : x0 + size]) > 0
        panels["human ink labels (grey: unlabelled)"] = np.where(sup, ink.astype(np.float32), 0.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = {}
    for ck, name in zip(args.checkpoints, args.names):
        model, _ = load_checkpoint(ck, weights="teacher", device=device)
        model.eval()
        band = []
        with tempfile.TemporaryDirectory() as tmp:
            for off in args.offsets:
                q = np.where(ok[..., None], p + off * n, -1.0).astype(np.float32)
                d = Path(tmp) / f"o{off}.tifxyz"
                tifxyz.write(str(d), tifxyz.Surface(q, scale=(1.0, 1.0)), overwrite=True, mask=False)
                band.append(infer_surface(model, vol, d, scale=1.0, batch_size=8, step=model.config.view_side // 2,
                                          device=device, use_autocast=device.type == "cuda"))
        m = np.nanmax(np.stack(band), axis=0)
        raw[name] = m
        panels[f"stos {name}"] = np.kron(np.nan_to_num(m), np.ones((args.stride, args.stride)))[:size, :size]
    np.savez_compressed(args.out.with_suffix(".npz"), **{k.replace(" ", "_"): v for k, v in panels.items()})
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(panels)
    fig, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.6))
    for ax, (name, img) in zip(np.atleast_1d(axes), panels.items()):
        lo, hi = np.nanpercentile(img, [1, 99.5]) if "CT" in name else (np.nanpercentile(img, 50), np.nanpercentile(img, 99.5))
        if "labels" in name:
            lo, hi = 0, max(1.0, float(np.nanmax(img)))
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(args.title, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
