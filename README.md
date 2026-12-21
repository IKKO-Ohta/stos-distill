# stos-distill: stos fine-tuned for native 9 µm scans

**Weights:** [releases/v1.0.0](https://github.com/IKKO-Ohta/stos-distill/releases/tag/v1.0.0) (`stos-distill-9um.pt`, 102 MB,
CC BY-NC 4.0). sha256 in `weights.sha256`.

stos, the team's 3D ink model, was trained on 2.4 µm scans and is close to chance on native 8–9 µm scans. I fine-tuned it on
pseudo-labels taken from the published reader-v3 and reader-v4 ink maps of 9 µm scans. No human ink labels were used
for training. The checkpoint has the same format as the released `stos-25.57m-linear-fs4.pt`, so it runs with stos'
own commands and anything else that loads stos.

AUC on human ink labels, scored as in stos' surface benchmark (native 9 µm scans, band max over −4..4 voxels along the
mesh normal):

| scroll | how it was used | released stos | this model |
|---|---|---|---|
| PHerc0841 | development: used to compare candidates | 0.546 | **0.658 ± 0.015** (4 runs) |
| PHerc0139 | not in the frozen model's training, scored once | 0.518 | **0.583** (better on 4 of 5 segments) |
| PHerc1447 | not used for training or selection, scored once after freezing | 0.517 | **0.551** (better on both windings) |

PHerc0139: a rejected candidate was trained on PHerc0139 pseudo-labels, and the teacher reader-v3 was trained on
PHerc0139. PHerc0841 is optimistic because I chose on it.

![PHerc0841 w00: human labels, reader-v3, released stos, this model](figs/fig_0841_w00_better.png)

*PHerc0841 w00: human ink labels, reader-v3, released stos and this model on the same window.*

## Use

```bash
curl -L -o stos-distill-9um.pt https://github.com/IKKO-Ohta/stos-distill/releases/download/v1.0.0/stos-distill-9um.pt
sha256sum -c --ignore-missing weights.sha256

# one segment (canvas-sized TIFF)
python -m vesuvius.ink_detection.stos.infer --checkpoint stos-distill-9um.pt \
  --volume <9 um volume .zarr, URL or local> --tifxyz <segment mesh on that volume> --out ink.tif

# a 3D box, z0 y0 x0 z1 y1 x1
python -m vesuvius.ink_detection.stos.infer --checkpoint stos-distill-9um.pt \
  --volume <9 um volume .zarr> --bbox Z0 Y0 X0 Z1 Y1 X1 --out ink.zarr
```

These are the commands of stos in villa (`vesuvius.ink_detection.stos`, tested at commit `eab5a553`, torch 2.12.1).
The scoring and figure scripts in `stos_distill/` also need `surface_benchmark.py` from villa PR #2877.
`scripts/infer_demo.sh` downloads the weights, checks them and runs a 256³ box of PHerc0139 from the public bucket (expected output: `ink probability (256, 256, 256) mean 0.360, 99th percentile 0.917, max 0.993`).

## Results

### PHerc0841 (3 segments, 60,213 points)

| model | 9.366 µm band max | 9.366 µm point | 2.403 µm band max |
|---|---|---|---|
| released stos | 0.546 | 0.551 | 0.610 |
| this model (released weights, seed 0) | 0.672 | 0.669 | 0.662 |
| seed 1 | 0.655 | 0.652 | 0.667 |
| seed 0, fast setting | 0.668 | 0.665 | 0.672 |
| seed 2, fast setting | 0.638 | 0.638 | 0.664 |
| mean ± sd of the 4 runs | 0.658 ± 0.015 | 0.656 ± 0.014 | 0.666 ± 0.004 |

| segment (points) | released stos | this model, 4 runs |
|---|---|---|
| 20260220213127-w00 (30,905) | 0.495 | 0.578–0.614 |
| 20260220214732 (18,750) | 0.550 | 0.709–0.756 |
| 20260221022814 (10,558) | 0.592 | 0.627–0.682 |

The 2.403 µm band is −16..16 in steps of 4, about the same thickness as −4..4 at 9.366 µm. For scale, reader-v3 read on
the published mesh scores 0.867 on the same points (mean of the three segments).

### PHerc0139 (9.362 µm, 113 keV; 5 segments with human labels on that scan)

| segment (points) | released stos | this model | difference (95% CI) |
|---|---|---|---|
| w035 (24,070) | 0.426 | 0.526 | +0.099 (+0.090, +0.108) |
| w039 (17,753) | 0.536 | 0.544 | +0.008 (−0.004, +0.019) |
| w040 (22,479) | 0.593 | 0.555 | −0.038 (−0.049, −0.027) |
| w041 (19,092) | 0.552 | 0.695 | +0.143 (+0.132, +0.154) |
| w044 (32,912) | 0.483 | 0.597 | +0.114 (+0.107, +0.122) |

Points every 5 canvas px inside the labelled area of up to two 1024 px tiles per segment. Paired bootstrap intervals.

### PHerc1447 (8.64 µm, 116 keV; windings w058 / w060, z 11000–14500; not used for training or selection)

| winding (points, ink) | released stos | this model | difference (95% CI) |
|---|---|---|---|
| w058 (14,940, 24%) | 0.504 | 0.545 | +0.041 (+0.029, +0.055) |
| w060 (12,517, 26%) | 0.530 | 0.556 | +0.026 (+0.012, +0.041) |

Labels: `YoussefMoNader/ink-8um-pherc1447-surfaces`. The settings were written down before the run and both models were
scored in the same run. A first attempt stopped while fetching a script, before any model ran, and was rerun unchanged.

## Figures

Windows were picked from per-window AUCs before looking at the images. Two of them are places where this model is worse.

![PHerc0841 segment 214732](figs/fig_0841_214732.png)

*PHerc0841 segment 214732, window AUC 0.867 for this model against 0.501 for released stos.*

![PHerc0841 segment w00, a window where this model is worse](figs/fig_0841_w00_worse.png)

*PHerc0841 segment w00, a window where this model is worse: 0.419 against 0.759.*

![PHerc0139 w041](figs/fig_0139_w041.png)

*PHerc0139 w041, not in training. Human ink labels in the second panel, grey where unlabelled.*

![PHerc0139 w040, a window where this model is worse](figs/fig_0139_w040.png)

*PHerc0139 w040, not in training, where this model is worse than released stos.*

![PHerc0211 segment 20261028201525](figs/fig_0211_20261028201525.png)

*PHerc0211 segment 20261028201525, z 7538–9311 of 19416 (volume 20250821151803): outside the reserved region (the highest-z third), not in
training. No human labels here; reader-v3 is shown for reference.*

![PHerc0800 segment 20251028222030](figs/fig_0800_20251028222030.png)

*PHerc0800 segment 20251028222030, z 10860–13189 of 24298 (volume 20250521135224): outside the reserved region (the highest-z third), not
in training. No human labels; reader-v3 for reference. The maps are blobby and follow reader-v3's larger strokes; here
the model marks much more area than reader-v3.*

## How it was made

- Teachers: the published reader-v3 (20261019111505) and reader-v4 (20261128161652) maps on 8–9 µm scans, averaged.
- Pseudo-labels (`stos_distill/gen_pseudo.py`): each map pixel is mapped back to its 3D mesh point (checked by
  cross-correlation with the published surface volumes: within 0.02 px on all 40 segments). Per segment the map
  is stretched (median → 0, 99.5th percentile → 1). Ink: stretched ≥ 0.55 and raw ≥ 0.55. Background: stretched ≤ 0 and
  raw < 0.5. Up to 8 tiles of 640 px per segment, at most 6000 points per class, written as stos scribbles at −2, 0, +2
  voxels along the mesh normal.
- Data: 37 segments, 380,841 points, from PHerc0009B, PHerc0814, PHerc0343P, PHerc0343 and PHerc0306B. Three more
  segments are held out to pick the checkpoint. List: `data/training_segments.csv`; bounding boxes:
  `data/stos_training_regions.csv`. PHerc0841 and the 13 scrolls listed under the 2027 Grand Prize (whose highest-z
  thirds are the reserved regions of the 3D Ink Detection Prize) are not used at all.
- Fine-tuning from the released stos: 10,000 updates, batch 16 (8 × 2 parts), learning rate 1e-4 → 1e-5, warm-up 200,
  cool-down from 8,000. About 1 h on an RTX 3090 Ti. With batch 16 × 1 part and `--compile` it is 2.7× faster per update
  and lands in the same range.
- Longer training, other thresholds, weight averaging, more scrolls and a third teacher did not change the result.

## Reproduce

```bash
export ROOT=/data/stos-distill                       # up to ~190 GB
bash scripts/prep.sh                                 # pseudo-labels and local CT copies, ~2 h at 25 MB/s
bash scripts/train.sh run0                           # add --seed N for other runs
bash scripts/bench.sh $ROOT/runs/run0/checkpoint-10000.pt      # PHerc0841, expect 0.64–0.67
bash scripts/score_0139.sh $ROOT/runs/run0/checkpoint-10000.pt
```

Everything is read from the public bucket. The segment list is fixed, so maps published later do not change the data.
The pseudo-labels of the released weights are attached to the release (`pseudo_labels_v34w.tar`, points and labels
only, 21 MB, 410,074 scribbles).

## Where it is weaker

- Far below a 2D reader on the published mesh: 0.67 vs 0.867 for reader-v3 on the same PHerc0841 points; 0.55 vs 0.811 for reader-v3 on the
  same PHerc1447 windings (inkbench's published value, a 2D AUC on the flattened segments, not my point set).
- Near chance on PHerc1447, although most training segments are 8.64 µm / 116 keV scans like PHerc1447.
  I do not know why.
- Agreement with the teacher on the held-out segments (0.84–0.87) is not accuracy.
- Before freezing, I had measured published 2D models on the same PHerc1447 windings, but not this model.

## Credits

- stos, the base model and its code: the Vesuvius Challenge team ([scrollprize/stos](https://huggingface.co/scrollprize/stos));
  the code was added to [villa](https://github.com/ScrollPrize/villa) in PR #2872 by erdpx.
- Reader V3 and Reader V4, the teachers: Domenico Russo ([reader-v3](https://github.com/DomRusso2/reader-v3),
  [reader-v4](https://github.com/DomRusso2/reader-v4)). Their published prediction maps are the training signal.
- PHerc1447 labels: YoussefMoNader
  ([ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), CC BY-NC 4.0),
  used only for evaluation.
- surface_benchmark, the scoring code: villa PR #2877.
- Scans, meshes and human ink labels: Vesuvius Challenge open data.

Related work: [stos-9um-3d-ink](https://github.com/andreBurnt/stos-9um-3d-ink) (Lift9) came out before this repo and
has the same goal, a drop-in stos checkpoint for 9 µm scans. It learns from the 2.4 µm stos model on registered scans,
lifted reader-v2 labels and human scribbles; this repo uses the reader-v3 and reader-v4 maps only. On the same 60,213
PHerc0841 points its release model reports band max 0.582 (0.658 ± 0.015 here); on PHerc1447 the two are close and the
point sets differ. I found it after releasing this repo.
[incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink) and
[vesuvius-3d-recto-stos](https://github.com/ericnyt/vesuvius-3d-recto-stos) (surface + 2D reader), RectoDINO-v2 (a 3D
model on DINOVOL features).

Most of the code and experiments were run with an AI coding assistant; I reviewed the setup and the results.

## License

Code: MIT. Weights and pseudo-labels: CC BY-NC 4.0, as derived from Vesuvius Challenge data. stos, reader-v3 and
reader-v4 are MIT. CT is not redistributed.
