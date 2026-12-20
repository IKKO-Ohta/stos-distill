"""Mirror only the CT chunks a job needs from the public S3 volumes into local raw Zarr copies, with many parallel
connections (a single far-away stream can be as slow as a few MB/s).

The local copy keeps the bucket's layout (<out>/0/.zarray, <out>/0/z/y/x, uncompressed 128^3 uint8), which stos opens
directly as a RawZarrVolume; chunks that were not fetched read as zeros (= outside the scan mask).

  prefetch.py manifest IN.json OUT.json --root DIR [--margin 160]    # stos training / holdout manifests
  prefetch.py bench --root DIR [--tiles default|all]                 # PHerc0841 surface benchmark
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_local = threading.local()


def _session():
    import requests

    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1, max_retries=3)
        _local.s.mount("https://", adapter)
    return _local.s


def _codec(meta: dict):
    """Decoder for a compressed source (e.g. blosc); the local copy is always stored raw."""
    comp = meta.get("compressor")
    if comp is None:
        return None
    try:
        import numcodecs

        c = numcodecs.get_codec(comp)
        return c.decode
    except ImportError:
        if comp.get("id") != "blosc":
            raise
        import blosc

        return blosc.decompress


def _get(url: str, dest: Path, decode=None, nbytes: int = 0) -> int:
    if dest.exists():
        return 0
    for attempt in range(6):
        try:
            r = _session().get(url, timeout=60)
            if r.status_code in (403, 404):
                return 0  # absent chunk = fill value
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            data = r.content
            if decode is not None:
                data = bytes(decode(data))
                if nbytes and len(data) != nbytes:
                    raise ValueError(f"decoded {len(data)} bytes, expected {nbytes}")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return len(r.content)
        except Exception as exc:  # noqa: BLE001
            if attempt == 5:
                print("giving up", url, exc, flush=True)
                return 0
            time.sleep(2 * (attempt + 1))
    return 0


def chunk_coords(points_N3: np.ndarray, shape_3, chunk_3, margin: float) -> np.ndarray:
    ch = np.asarray(chunk_3)
    gmax = (np.asarray(shape_3) - 1) // ch
    lo = np.clip(np.floor((points_N3 - margin) / ch).astype(np.int64), 0, gmax)
    hi = np.clip(np.floor((points_N3 + margin) / ch).astype(np.int64), 0, gmax)
    boxes = np.unique(np.hstack([lo, hi]), axis=0)
    out = set()
    for b in boxes:
        for z in range(b[0], b[3] + 1):
            for y in range(b[1], b[4] + 1):
                for x in range(b[2], b[5] + 1):
                    out.add((z, y, x))
    return np.array(sorted(out), dtype=np.int64).reshape(-1, 3)


def mirror(url: str, out: Path, points_N3: np.ndarray, margin: float, threads: int) -> dict:
    import requests

    url = url.rstrip("/")
    lvl = out / "0"
    lvl.mkdir(parents=True, exist_ok=True)
    meta = requests.get(f"{url}/0/.zarray", timeout=60).json()
    decode = _codec(meta)
    sep = meta.get("dimension_separator") or "."
    nbytes = int(np.prod(meta["chunks"])) * np.dtype(meta["dtype"]).itemsize
    local = dict(meta, compressor=None, dimension_separator="/")  # raw local copy, "/" keys
    (lvl / ".zarray").write_text(json.dumps(local))
    coords = chunk_coords(points_N3, meta["shape"][:3], meta["chunks"][:3], margin)
    t0 = time.time()
    done = [0, 0]
    lock = threading.Lock()

    def job(c):
        n = _get(f"{url}/0/{c[0]}{sep}{c[1]}{sep}{c[2]}", lvl / str(c[0]) / str(c[1]) / str(c[2]), decode, nbytes)
        with lock:
            done[0] += 1
            done[1] += n
            if done[0] % 500 == 0:
                dt = time.time() - t0
                print(f"  {out.name}: {done[0]}/{len(coords)} chunks, {done[1] / 1e9:.2f} GB new, {done[1] / 1e6 / dt:.1f} MB/s",
                      flush=True)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(job, coords))
    dt = time.time() - t0
    print(f"{out.name}: {len(coords)} chunks ({len(coords) * 2.1e-3:.1f} GB at most), {done[1] / 1e9:.2f} GB new in {dt:.0f}s",
          flush=True)
    return {"chunks": int(len(coords)), "new_gb": done[1] / 1e9, "seconds": dt}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("inp", type=Path)
    m.add_argument("out", type=Path)
    m.add_argument("--root", type=Path, required=True)
    m.add_argument("--margin", type=float, default=160.0)
    m.add_argument("--threads", type=int, default=48)
    b = sub.add_parser("bench")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--tiles", default="default")
    b.add_argument("--margin", type=float, default=144.0)
    b.add_argument("--threads", type=int, default=48)
    b.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "stos_surface_benchmark")
    args = ap.parse_args()

    if args.mode == "manifest":
        import pyarrow.parquet as pq

        entries = json.loads(args.inp.read_text())
        for e in entries:
            pts = pq.read_table(e["labels"], columns=["points_zyx"]).column("points_zyx").combine_chunks()
            P = pts.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float64)
            local = args.root / f"{e['scroll']}-{Path(e['volume']).name}"
            e["source_volume"] = e["volume"]
            e["stats"] = mirror(e["volume"], local, P, args.margin, args.threads)
            e["volume"] = str(local)
            e.pop("cache_dir", None)
            e.pop("cache_max_gb", None)
        args.out.write_text(json.dumps(entries, indent=1))
        return

    from vesuvius.ink_detection.stos import surface_benchmark as sb

    tiles = sb.DEFAULT_TILES if args.tiles == "default" else None
    pts = {scan: [] for scan in sb.SCANS}
    for seg in sb.SEGMENTS:
        sp = sb.segment_points(seg, args.cache_dir)
        mask = sp.strict
        if tiles is not None:
            mask = mask & sb.tile_mask(mask.shape, [tuple(t) for t in tiles.get(seg, [])])
        for scan in sb.SCANS:
            xyz = sp.xyz[scan]
            n = sb.normals(xyz)
            ok = mask & np.isfinite(n).all(-1) & np.isfinite(xyz).all(-1)
            reach = max(abs(o) for o in sb.OFFSETS[scan])
            for o in (-reach, 0, reach):
                pts[scan].append((xyz[ok] + o * n[ok])[:, ::-1])
    paths = {}
    for scan, (_, url) in sb.SCANS.items():
        P = np.concatenate(pts[scan])
        local = args.root / f"PHerc0841-{Path(url).name}"
        mirror(url, local, P, args.margin, args.threads)
        paths[scan] = str(local)
    (args.root / "bench_volumes.json").write_text(json.dumps(paths, indent=1))
    print(json.dumps(paths))


if __name__ == "__main__":
    sys.exit(main())
