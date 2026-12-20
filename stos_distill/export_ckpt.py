"""Write a release checkpoint: only what stos' load_checkpoint needs ('settings' + the EMA 'teacher' weights), with
local paths removed from the settings. Checks that the slim file loads and gives the same weights.
  python export_ckpt.py --src runs/run0/checkpoint-10000.pt --sha SHA256 --out stos-distill-9um.pt
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scrub(v):
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(scrub(x) for x in v)
    if isinstance(v, str) and ("/" in v and (v.startswith("/") or v.startswith("~"))):
        return Path(v).name
    return v


def main():
    from vesuvius.ink_detection.stos.model import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    got = sha256(a.src)
    assert got == a.sha, f"source sha256 {got} != {a.sha}"
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    print("source keys:", sorted(ck.keys()))
    settings = scrub(ck["settings"])
    print("settings:", json.dumps(settings, default=str)[:3000])
    slim = {"settings": settings, "teacher": {k.removeprefix("_orig_mod."): v.contiguous() for k, v in ck["teacher"].items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, a.out)
    m1, _ = load_checkpoint(a.src, weights="teacher")
    m2, _ = load_checkpoint(a.out, weights="teacher")
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1), "weights differ"
    info = {"file": a.out.name, "bytes": a.out.stat().st_size, "sha256": sha256(a.out), "source_sha256": got,
            "params": sum(v.numel() for v in s2.values())}
    print(json.dumps(info, indent=1))
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
