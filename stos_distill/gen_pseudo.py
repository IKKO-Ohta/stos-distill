"""Turn published 2D reader predictions (e.g. reader-v3) on segment renders into 3D stos labels.

For every segment that has a reader prediction on a 8-9 um scan, the prediction canvas is mapped back onto the
segment's mesh on that scan (the render canvas is centred on the mesh grid: canvas = (g - H/2)/scale + round(H/scale)/2
- 0.5, the same rule as the PR #2877 benchmark). Confident ink and confident background pixels become short 3D
polylines across the sheet along the mesh normal, written as one stos Parquet per scroll plus a training manifest.

Leakage guards: PHerc0841 (held-out benchmark) and every 2027 Grand Prize scroll (3D ink prize reserved regions) are
refused outright, whatever segments are passed in.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
TEACHERS = {"reader-v3": "20261019111505", "reader-v4": "20261128161652"}
FORBIDDEN = {
    "PHerc0841",  # held-out benchmark scroll
    # 2027 Grand Prize scrolls: their top-z thirds are the 3D Ink Detection Prize's reserved regions. Excluded whole.
    "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358", "PHerc0800", "PHerc0813",
    "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545",
}


def fetch(url: str, dest: Path) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(6):
            try:
                urllib.request.urlretrieve(url, tmp)
                break
            except OSError as exc:  # connection resets happen on long runs
                if attempt == 5:
                    raise
                print(f"  retry {attempt + 1} {url}: {exc}")
                time.sleep(5 * (attempt + 1))
        tmp.replace(dest)
    return dest


def catalog(cache: Path) -> dict:
    path = cache / "metadata.json"
    if not path.is_file():
        req = urllib.request.Request(BUCKET + "metadata.json", headers={"Accept-Encoding": "gzip"})
        data = urllib.request.urlopen(req).read()
        if data[:2] == b"\x1f\x8b":
            import gzip

            data = gzip.decompress(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return json.loads(path.read_text())


def find_segments(meta: dict, teacher: str, scrolls: list[str] | None, teacher2: str | None = None,
                  allow_forbidden: bool = False) -> list[dict]:
    """Segments with a `teacher` prediction, the mesh and the volume it was rendered from.  allow_forbidden is for
    scoring-only tools (seg_points.py), never for labels."""
    mid = TEACHERS[teacher]
    out = []
    for scroll, sd in meta["samples"].items():
        if (scroll in FORBIDDEN and not allow_forbidden) or (scrolls and scroll not in scrolls):
            continue
        for seg in (sd.get("segments") or {}).values():
            preds = [d for d in seg["data"] if d["type"] == "ink-detection" and f"-{mid}-" in d["origins"][0]["path"]]
            for pred in preds:
                vol = pred["parameters"]["target_volume"]
                meshes = [
                    d for d in seg["data"]
                    if d["type"] == "tifxyz-transformed" and (d.get("parameters") or {}).get("target_volume") == vol
                    and not (d.get("properties") or {}).get("superseded_by")
                ]
                if not meshes and seg.get("original_volume_id") == vol:
                    meshes = [d for d in seg["data"] if d["type"] == "tifxyz"]
                if not meshes:
                    continue
                vrec = sd["volumes"][vol]
                pred2 = None
                if teacher2:
                    m2 = TEACHERS[teacher2]
                    cand = [d for d in seg["data"] if d["type"] == "ink-detection" and f"-{m2}-" in d["origins"][0]["path"]
                            and (d.get("parameters") or {}).get("target_volume") == vol]
                    pred2 = cand[0]["origins"][0]["path"] if cand else None
                hires = None
                for d in seg["data"]:
                    if d["type"] != "tifxyz-transformed" or (d.get("properties") or {}).get("superseded_by"):
                        continue
                    tv = (d.get("parameters") or {}).get("target_volume")
                    res = re.search(r"-(\d+\.\d+)um", sd["volumes"].get(tv, {}).get("long_id", ""))
                    if tv and tv != vol and res and 2.0 <= float(res.group(1)) <= 3.0:
                        hires = {"volume_id": tv, "mesh": d["origins"][0]["path"]}
                out.append({
                    "scroll": scroll,
                    "segment": seg["long_id"],
                    "volume_id": vol,
                    "volume_long_id": vrec.get("long_id", vol),
                    "mesh": meshes[0]["origins"][0]["path"],
                    "pred": pred["origins"][0]["path"],
                    "hires": hires,
                    "pred2": pred2,
                })
    return out


def volume_url(meta: dict, scroll: str, volume_id: str) -> str:
    vrec = meta["samples"][scroll]["volumes"][volume_id]
    for d in vrec.get("data", []):
        o = d["origins"][0]
        p = o["path"]
        if p.endswith("-masked.zarr/") or p.endswith("-masked.zarr"):
            # older 7.91 um scans (PHercParis4, PHerc1667) live under samples/ on another public root
            roots = [r["url"] for r in o.get("access_roots") or [] if r.get("type") == "https"]
            base = roots[0].rstrip("/") + "/" if roots else BUCKET
            return base + p.rstrip("/")
    return f"{BUCKET}{scroll}/volumes/{vrec.get('long_id', volume_id)}"


def bilinear(grid: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    H, W = grid.shape[:2]
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, H - 2)
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, W - 2)
    wy = (fy - y0)[..., None]
    wx = (fx - x0)[..., None]
    return (grid[y0, x0] * (1 - wy) * (1 - wx) + grid[y0 + 1, x0] * wy * (1 - wx)
            + grid[y0, x0 + 1] * (1 - wy) * wx + grid[y0 + 1, x0 + 1] * wy * wx)


def segment_labels(rec: dict, cache: Path, args, rng: np.random.Generator) -> dict | None:
    import tifffile
    from vc_reader import tifxyz

    mdir = cache / rec["scroll"] / rec["segment"] / Path(rec["mesh"].rstrip("/")).name
    for n in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetch(BUCKET + rec["mesh"].rstrip("/") + "/" + n, mdir / n)
    surf = tifxyz.read(str(mdir), mask=False)
    xyz = np.asarray(surf.xyz, dtype=np.float64).copy()
    xyz[~np.asarray(surf.valid, dtype=bool)] = np.nan
    scale = float(surf.scale[0])
    H, W = xyz.shape[:2]
    if rec["pred"].startswith("/"):  # a map made locally (selfteach.py)
        pred_path = Path(rec["pred"])
    else:
        pred_path = fetch(BUCKET + rec["pred"], cache / rec["scroll"] / rec["segment"] / Path(rec["pred"]).name)
    t = tifffile.imread(pred_path)
    if t.ndim == 3:
        t = t[..., 0]
    if rec.get("pred2"):  # average two teachers (e.g. reader-v3 and reader-v4) on the same canvas
        p2 = Path(rec["pred2"]) if rec["pred2"].startswith("/") else fetch(
            BUCKET + rec["pred2"], cache / rec["scroll"] / rec["segment"] / Path(rec["pred2"]).name)
        t2 = tifffile.imread(p2)
        if t2.ndim == 3:
            t2 = t2[..., 0]
        if t2.shape == t.shape:
            t = ((t.astype(np.uint16) + t2.astype(np.uint16)) // 2).astype(np.uint8)
        else:
            print(f"  {rec['segment']}: second teacher canvas {t2.shape} != {t.shape}, using the first only")
    Hc, Wc = t.shape
    oy, ox = rec.get("canvas_offset") or (0, 0)  # a crop of the canvas (selfteach.py renders one crop per segment)
    if rec.get("canvas_size"):
        Hc, Wc = rec["canvas_size"]
    # published maps match round(H/scale) within 2 px; maps on published layer stacks of other scrolls (selfteach)
    # can differ by up to a grid cell when the stored scale is rounded (0500P2: 0.108, 0139: 0.0488)
    tol = max(2.0, 2.0 / scale) if rec["pred"].startswith("/") else 2
    if abs(Hc - round(H / scale)) > tol or abs(Wc - round(W / scale)) > tol:
        print(f"  skip {rec['segment']}: canvas {t.shape} vs mesh {xyz.shape[:2]} @ {scale}")
        return None
    # candidates on a regular canvas grid
    s = args.stride
    cy, cx = np.meshgrid(np.arange(s // 2, t.shape[0], s), np.arange(s // 2, t.shape[1], s), indexing="ij")
    cy, cx = cy.ravel(), cx.ravel()
    val = t[cy, cx].astype(np.float32) / (255.0 if t.dtype == np.uint8 else max(1.0, float(t.max())))
    # inverse of canvas = (g - H/2)/scale + Hc/2 - 0.5; checked against the published layers render (r=0.91 at
    # the centre layer on PHerc0814; an extra half-cell term shifts it by 0.5/scale px and drops r to ~0.15)
    gy = (cy + oy + 0.5 - Hc / 2) * scale + H / 2
    gx = (cx + ox + 0.5 - Wc / 2) * scale + W / 2
    inside = (gy >= 0) & (gx >= 0) & (gy <= H - 1) & (gx <= W - 1)
    gy, gx, val, cy, cx = gy[inside], gx[inside], val[inside], cy[inside], cx[inside]
    p = bilinear(xyz, gy, gx)
    n_grid = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        n_grid /= np.linalg.norm(n_grid, axis=-1, keepdims=True)
    n = bilinear(n_grid, gy, gx)
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.isfinite(p).all(-1) & np.isfinite(n).all(-1) & (val > 0)
    p, n, val, cy, cx = p[ok], n[ok], val[ok], cy[ok], cx[ok]
    if len(val) < 1000:
        print(f"  skip {rec['segment']}: only {len(val)} defined points")
        return None
    # per-segment stretch: median -> 0, 99.5th percentile -> 1 (as the reader-v3 README displays maps)
    med, hi = np.percentile(val, [50, 99.5])
    v = np.clip((val - med) / max(hi - med, 1e-6), -1, 1.5)
    ink = (v >= args.ink_stretch) & (val >= args.ink_raw)
    bg = (v <= args.bg_stretch) & (val < 0.5)
    if args.tiles:
        # keep only a few canvas tiles with both classes, so the CT the labels touch stays small (fast, cacheable)
        tp = args.tile_px
        keys = (cy // tp) * 1_000_000 + (cx // tp)
        good = []
        for k in np.unique(keys):
            m = keys == k
            n_ink, n_bg = int((ink & m).sum()), int((bg & m).sum())
            if n_ink >= 200 and n_bg >= 200:
                good.append((min(n_ink, n_bg), k))
        good.sort(reverse=True)
        chosen = [k for _, k in good[: args.tiles]]
        sel = np.isin(keys, chosen)
        ink, bg = ink & sel, bg & sel
    pick = {}
    for name, mask in (("ink", ink), ("no_ink", bg)):
        idx = np.flatnonzero(mask)
        if len(idx) > args.per_segment:
            idx = rng.choice(idx, args.per_segment, replace=False)
        pick[name] = idx
    offs = np.asarray(args.offsets, dtype=np.float64)
    rows = {"scroll": [], "scribble_id": [], "label": [], "points_zyx": [], "teacher": []}
    for name, idx in pick.items():
        for i in idx:
            pts = p[i][None, :] + offs[:, None] * n[i][None, :]  # xyz
            rows["points_zyx"].append(pts[:, ::-1].astype(np.float32).tolist())
            rows["label"].append(name)
            rows["scroll"].append(rec["scroll"])
            rows["scribble_id"].append(f"{rec['segment']}:{cy[i]}:{cx[i]}")
            rows["teacher"].append(float(val[i]))
    hires_rows = None
    if args.hires_window and rec.get("hires"):
        hdir = cache / rec["scroll"] / rec["segment"] / Path(rec["hires"]["mesh"].rstrip("/")).name
        for nm in ("meta.json", "x.tif", "y.tif", "z.tif"):
            fetch(BUCKET + rec["hires"]["mesh"].rstrip("/") + "/" + nm, hdir / nm)
        hs = tifxyz.read(str(hdir), mask=False)
        hxyz = np.asarray(hs.xyz, dtype=np.float64).copy()
        hxyz[~np.asarray(hs.valid, dtype=bool)] = np.nan
        if hxyz.shape[:2] == xyz.shape[:2]:  # same grid, re-registered to the high-res scan
            ratio = scale / float(hs.scale[0])
            hn_grid = np.cross(np.gradient(hxyz, axis=1), np.gradient(hxyz, axis=0))
            with np.errstate(invalid="ignore", divide="ignore"):
                hn_grid /= np.linalg.norm(hn_grid, axis=-1, keepdims=True)
            hw = args.hires_window
            hires_rows = {k: [] for k in ("scroll", "scribble_id", "label", "points_zyx", "teacher")}
            for name, mask in (("ink", ink), ("no_ink", bg)):
                idx = np.flatnonzero(mask)
                if args.tiles:  # the central hw x hw canvas px of each chosen tile, all confident points there
                    tile_y, tile_x = cy[idx] % tp, cx[idx] % tp
                    centre = (np.abs(tile_y - tp / 2) < hw / 2) & (np.abs(tile_x - tp / 2) < hw / 2)
                    idx = idx[centre]
                if len(idx) > args.per_segment // 2:
                    idx = rng.choice(idx, args.per_segment // 2, replace=False)
                if len(idx) == 0:
                    continue
                hp = bilinear(hxyz, gy[idx], gx[idx])
                hn = bilinear(hn_grid, gy[idx], gx[idx])
                with np.errstate(invalid="ignore", divide="ignore"):
                    hn /= np.linalg.norm(hn, axis=-1, keepdims=True)
                for j, i in enumerate(idx):
                    if not (np.isfinite(hp[j]).all() and np.isfinite(hn[j]).all()):
                        continue
                    pts = hp[j][None, :] + (offs * ratio)[:, None] * hn[j][None, :]
                    hires_rows["points_zyx"].append(pts[:, ::-1].astype(np.float32).tolist())
                    hires_rows["label"].append(name)
                    hires_rows["scroll"].append(rec["scroll"])
                    hires_rows["scribble_id"].append(f"{rec['segment']}:{cy[i]}:{cx[i]}:hires")
                    hires_rows["teacher"].append(float(val[i]))
            print(f"    hires {rec['hires']['volume_id']}: {len(hires_rows['label'])} scribbles (x{ratio:.2f} voxels)")
        else:
            print(f"    hires mesh grid {hxyz.shape[:2]} != {xyz.shape[:2]}, skipped")
    zyx = p[:, ::-1]
    print(f"  {rec['scroll']} {rec['segment']}: canvas {Hc}x{Wc}, defined {len(val)}, ink {ink.sum()} -> {len(pick['ink'])}, "
          f"bg {bg.sum()} -> {len(pick['no_ink'])}, median {med:.3f} p99.5 {hi:.3f}")
    return {"rows": rows, "hires_rows": hires_rows, "hires_volume": (rec.get("hires") or {}).get("volume_id"), "bbox_zyx": [zyx.min(0).tolist(), zyx.max(0).tolist()],
            "counts": {k: int(len(v)) for k, v in pick.items()}, "median": float(med), "p995": float(hi)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "stos_pseudo")
    ap.add_argument("--teacher", choices=tuple(TEACHERS), default="reader-v3")
    ap.add_argument("--teacher2", choices=tuple(TEACHERS), default=None, help="average with a second teacher")
    ap.add_argument("--pred2-dir", type=Path, default=None,
                    help="second teacher from local maps DIR/<scroll>/<segment>.tif; replaces --teacher2 "
                         "where a map exists, segments without one keep only the first teacher")
    ap.add_argument("--scrolls", nargs="*", default=None)
    ap.add_argument("--holdout", nargs="*", default=[], help="segment long ids kept out of training (validation)")
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument("--segment-list", type=Path, default=None,
                    help="csv with scroll,segment,volume_id columns: use exactly these segments (data/training_segments.csv)")
    ap.add_argument("--stride", type=int, default=6, help="canvas pixels between candidates")
    ap.add_argument("--per-segment", type=int, default=6000, help="max scribbles per class per segment")
    ap.add_argument("--ink-stretch", type=float, default=0.55)
    ap.add_argument("--ink-raw", type=float, default=0.55)
    ap.add_argument("--bg-stretch", type=float, default=0.0)
    ap.add_argument("--tiles", type=int, default=0, help="keep only the N best canvas tiles per segment (0 = all)")
    ap.add_argument("--tile-px", type=int, default=640)
    ap.add_argument("--hires-window", type=int, default=0,
                    help="also write labels on the segment's ~2.4 um scan, for the central N canvas px of each tile")
    ap.add_argument("--offsets", type=float, nargs="+", default=[-2.0, 0.0, 2.0], help="voxels along the normal")
    ap.add_argument("--cache-root", default="cache/vc", help="volume chunk cache used in the manifest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-catalog", type=Path, default=None,
                    help="more segment records with local teacher maps (selfteach.py infer writes catalog.json)")
    args = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(args.seed)
    meta = catalog(args.cache)
    recs = find_segments(meta, args.teacher, args.scrolls, args.teacher2)
    if args.extra_catalog:
        extra = json.loads(args.extra_catalog.read_text())
        print(f"extra segments from {args.extra_catalog}: {len(extra)}")
        recs += extra
    if args.pred2_dir:
        n = 0
        for r in recs:
            p = args.pred2_dir / r["scroll"] / f"{r['segment']}.tif"
            r["pred2"] = str(p.resolve()) if p.is_file() else None
            n += p.is_file()
        print(f"second teacher from {args.pred2_dir}: {n} / {len(recs)} segments")
    for r in recs:
        assert r["scroll"] not in FORBIDDEN
    if args.segment_list:
        import csv

        want = {(r["scroll"], r["segment"], r["volume_id"]) for r in csv.DictReader(open(args.segment_list))}
        recs = [r for r in recs if (r["scroll"], r["segment"], r["volume_id"]) in want]
        missing = want - {(r["scroll"], r["segment"], r["volume_id"]) for r in recs}
        print(f"segment list {args.segment_list}: {len(recs)} found, {len(missing)} missing {sorted(missing)[:5]}")
    if args.max_segments:
        recs = recs[: args.max_segments]
    args.out.mkdir(parents=True, exist_ok=True)
    per_volume: dict[tuple[str, str], dict] = {}
    report = {"teacher": args.teacher, "args": {k: str(v) for k, v in vars(args).items()}, "segments": [], "holdout": []}
    for rec in recs:
        res = segment_labels(rec, args.cache, args, rng)
        if res is None:
            continue
        if not res["rows"]["label"]:  # e.g. no tile with both classes: nothing to train on
            print(f"  skip {rec['scroll']} {rec['segment']}: 0 labels {res['counts']}", flush=True)
            report.setdefault("empty", []).append({"scroll": rec["scroll"], "segment": rec["segment"],
                                                   "counts": res["counts"]})
            continue
        entry = {**{k: rec[k] for k in ("scroll", "segment", "volume_id", "mesh", "pred")}, "bbox_zyx": res["bbox_zyx"],
                 "counts": res["counts"], "median": res["median"], "p995": res["p995"]}
        split = "holdout" if rec["segment"] in args.holdout else "train"
        report["holdout" if split == "holdout" else "segments"].append(entry)
        key = (split, rec["scroll"], rec["volume_id"])
        acc = per_volume.setdefault(key, {k: [] for k in res["rows"]})
        for k, v in res["rows"].items():
            acc[k].extend(v)
        if res.get("hires_rows") and res["hires_rows"]["label"]:
            hkey = (split, rec["scroll"], res["hires_volume"])
            hacc = per_volume.setdefault(hkey, {k: [] for k in res["hires_rows"]})
            for k, v in res["hires_rows"].items():
                hacc[k].extend(v)
    manifest = {"train": [], "holdout": []}
    for (split, scroll, vol), rows in per_volume.items():
        if not rows["label"]:
            continue
        name = f"{split}-{scroll}-{vol}"
        path = args.out / f"{name}.parquet"
        table = pa.table({
            "scroll": pa.array(rows["scroll"], pa.string()),
            "scribble_id": pa.array(rows["scribble_id"], pa.string()),
            "label": pa.array(rows["label"], pa.string()),
            "points_zyx": pa.array(rows["points_zyx"], pa.list_(pa.list_(pa.float32(), 3))),
            "teacher": pa.array(rows["teacher"], pa.float32()),
        })
        pq.write_table(table, path)
        manifest[split].append({
            "name": name, "scroll": scroll, "volume": volume_url(meta, scroll, vol), "labels": str(path),
            "resolution": 0, "weight": 1.0, "cache_dir": f"{args.cache_root}/{scroll}-{vol}", "cache_max_gb": 80,
        })
    (args.out / "manifest_train.json").write_text(json.dumps(manifest["train"], indent=1))
    (args.out / "manifest_holdout.json").write_text(json.dumps(manifest["holdout"], indent=1))
    (args.out / "pseudo_report.json").write_text(json.dumps(report, indent=1))
    tot = {s: sum(sum(e["counts"].values()) for e in report[s]) for s in ("segments", "holdout")}
    print("segments:", len(report["segments"]), "holdout:", len(report["holdout"]), "scribbles:", tot)


if __name__ == "__main__":
    main()
