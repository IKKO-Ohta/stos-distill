"""Scoring points for scrolls outside training: published segments that carry ink labels made on
a 9 um scan, read on that scan's own mesh. Points as in the PHerc0841 surface benchmark: inside supervision (and validation,
if present), ink = label > 0; restricted to up to 2 canvas tiles of 1024 px per segment (most supervised area, both classes present),
every 5 canvas px, mesh position and normal bilinear in the grid (canvas = (g - H/2)/scale + round(H/scale)/2 - 0.5). Also mirrors the CT chunks the stos windows need.
Refuses PHerc0841 (the benchmark) and the scrolls the released distilled model was trained on.
  python points_s3seg.py --scroll PHerc0139 --volume-id 20250728140407 --label-date 20260918 --out pts.npz --root ROOT
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
TRAINING = {"PHerc0009B", "PHerc0814", "PHerc0343P", "PHerc0343", "PHerc0306B"}


def s3_list(prefix, delimiter="/"):
    out, token = [], None
    while True:
        u = f"{S3}?list-type=2&prefix={prefix}&delimiter={delimiter}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        t = urllib.request.urlopen(u, timeout=60).read().decode()
        out += re.findall(r"<Prefix>([^<]*)</Prefix>", t)
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", t)
        if not m:
            return [p for p in out if p != prefix]
        token = m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scroll", required=True)
    ap.add_argument("--volume-id", required=True)
    ap.add_argument("--label-date", default=None, help="label version folder (default: newest)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="where the local CT copy goes")
    ap.add_argument("--margin", type=float, default=144.0)
    ap.add_argument("--tile-px", type=int, default=1024)
    ap.add_argument("--tiles", type=int, default=2)
    ap.add_argument("--step", type=int, default=5, help="canvas px between points (mesh interpolated)")
    a = ap.parse_args()
    assert a.scroll != "PHerc0841" and a.scroll not in TRAINING, f"{a.scroll}: benchmark or training scroll"
    from vesuvius.ink_detection.stos import surface_benchmark as sb
    from vc_reader.reader import open_node
    vols = [p for p in s3_list(f"{a.scroll}/volumes/") if a.volume_id in p and "vcd3d" not in p]
    assert len(vols) == 1, vols
    vol_url = S3 + vols[0].rstrip("/")
    scan = re.search(r"-(\d+\.\d+um)-", vols[0]).group(1)
    out = {"segments": [], "volume": vol_url}
    summary = {}
    allpts = []
    for seg_p in s3_list(f"{a.scroll}/segments/"):
        seg = seg_p.rstrip("/").split("/")[-1]
        labs = [p for p in s3_list(f"{seg_p}ink-labels/") if f"volume-{a.volume_id}" in p]
        if not labs:
            continue
        dates = sorted(s3_list(labs[0]))
        lab = [d for d in dates if a.label_date and d.rstrip("/").endswith(a.label_date)] or dates[-1:]
        lab = lab[0]
        meshes = [p for p in s3_list(f"{seg_p}mesh/") if f"on-{a.volume_id}-{scan}.tifxyz" in p]
        if not meshes:
            print(seg, "no mesh on", a.volume_id); continue
        md = a.root / "meshes" / Path(meshes[0].rstrip("/")).name
        md.mkdir(parents=True, exist_ok=True)
        for f in ("meta.json", "x.tif", "y.tif", "z.tif"):
            if not (md / f).is_file():
                urllib.request.urlretrieve(S3 + meshes[0] + f, md / f)
        xyz, scale = sb.read_mesh(md)
        L = {}
        for k in ("inklabels", "supervision", "validation"):
            try:
                L[k] = np.asarray(open_node(f"{S3}{lab}{k}.zarr/0")[:]) > 0
            except Exception:
                pass
        if "inklabels" not in L or "supervision" not in L:
            print(seg, "labels incomplete", list(L)); continue
        Hc, Wc = L["inklabels"].shape
        H, W = xyz.shape[:2]
        nrm_g = sb.normals(xyz)
        # canvas <-> grid (render rule): c = (g - H/2)/s + round(H/s)/2 - 0.5  <=>  g = (c + 0.5 - round(H/s)/2) s + H/2
        def to_grid(c, n):
            return (c + 0.5 - round(n / scale) / 2) * scale + n / 2
        sup = L["supervision"] & (L["validation"] if "validation" in L else True)
        # tiles of the canvas with both classes; points every --step canvas px inside up to --tiles of them
        T = a.tile_px
        cand = []
        print(seg, f"canvas {Hc}x{Wc}, supervised {sup.mean():.3f}, ink among supervised "
              f"{L['inklabels'][sup].mean() if sup.any() else float('nan'):.3f}", flush=True)
        for ty in range(0, max(1, Hc - T + 1), T // 2):
            for tx in range(0, max(1, Wc - T + 1), T // 2):
                m = sup[ty:ty + T:8, tx:tx + T:8]
                if m.sum() < 400:
                    continue
                f = L["inklabels"][ty:ty + T:8, tx:tx + T:8][m].mean()
                if 0.03 < f < 0.97:
                    cand.append((int(m.sum()), ty, tx))
        # the tiles with the most supervised area, not overlapping
        tiles = []
        for _, ty, tx in sorted(cand, reverse=True):
            if all(abs(ty - y) >= T or abs(tx - x) >= T for y, x in tiles):
                tiles.append((ty, tx))
            if len(tiles) == a.tiles:
                break
        if not tiles:
            print(seg, "no tile with both classes"); continue
        cy, cx = [], []
        for ty, tx in tiles:
            yy, xx = np.meshgrid(np.arange(ty, ty + T, a.step), np.arange(tx, tx + T, a.step), indexing="ij")
            cy.append(yy.ravel()); cx.append(xx.ravel())
        cy, cx = np.concatenate(cy), np.concatenate(cx)
        gy, gx = to_grid(cy.astype(np.float64), H), to_grid(cx.astype(np.float64), W)
        p = sb.bilinear(xyz, gy, gx)
        n = sb.bilinear(nrm_g, gy, gx)
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        ok = np.isfinite(p).all(1) & np.isfinite(n).all(1) & sup[cy, cx]
        ink = L["inklabels"][cy, cx][ok]
        if ok.sum() < 200 or ink.mean() in (0.0, 1.0):
            print(seg, "too few points or one class", int(ok.sum())); continue
        w = seg.split("-", 1)[1][:24]
        out["segments"].append(w)
        out[f"{w}/zyx"] = p[ok][:, ::-1]
        out[f"{w}/normal"] = n[ok][:, ::-1]
        out[f"{w}/ink"] = ink
        allpts.append(p[ok][:, ::-1])
        summary[w] = {"segment": seg, "labels": lab, "mesh": meshes[0], "points": int(ok.sum()), "ink": round(float(ink.mean()), 4),
                      "canvas": [Hc, Wc], "grid": [H, W], "scale": scale, "tiles": tiles, "has_validation": "validation" in L}
        print(w, json.dumps(summary[w]), flush=True)
    if not allpts:
        raise SystemExit("no segment gave scoring points")
    out["segments"] = np.array(out["segments"])
    np.savez_compressed(a.out, **out)
    a.out.with_suffix(".json").write_text(json.dumps({"volume": vol_url, "segments": summary}, indent=1))
    import prefetch
    local = a.root / f"{a.scroll}-{Path(vol_url).name}"
    prefetch.mirror(vol_url, local, np.concatenate(allpts), a.margin, 48)
    print("local volume:", local, flush=True)


if __name__ == "__main__":
    main()
