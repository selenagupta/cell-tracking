# cell-tracking

Collective cell migration tracking: follows every cell of a dense tissue through a 3D time-lapse in Python. It removes the drift of the whole sample, links each cell to itself at the next time point by overlap with the Hungarian algorithm, and reports splits, merges, entries and exits. An optional mode carries each cell forward as the seed for the next time point's segmentation, which keeps the segmentation consistent over time.

The cells are segmented by [3d-cell-segmentation](https://github.com/selenagupta/3d-cell-segmentation) (intensity thresholds, morphology and a seeded 3D watershed on two-color Zeiss `.czi` z-stacks), which also makes the meshes and Blender renders.

## Pipeline

```
time-lapse .czi ──► segment_3d.py --time all ──► one 3D label volume per time point   (3d-cell-segmentation)
                ──► track_3d.py ─────────────► drift, tracks, speed and volume change per cell, events
                ──► mesh_3d.py, render_cells.py --color-by-id ──► 3D renders, one color per track   (3d-cell-segmentation)
```

## Example: a dense tissue imaged three times, 3.5 minutes apart

`timelapse_1-2-3.czi`: processed Airyscan, 16-bit, 3 time points × 157 × 488 × 488 voxels of 0.29 × 0.21 × 0.21 µm. Magenta marks the membranes of every cell, green a subset of cells. The image file is not in the repository (449 MB).

The tissue drifted 0.56 µm and then 0.38 µm between time points; that drift is measured from the membrane images and removed. Cells followed through all three time points keep one color; the rest are gray.

![Tracked cells at three time points, and each cell's path](docs/track_slices.png)

![The 52 cells followed through all three time points, rendered in Blender at each time point](docs/track_render.png)

| | Time points segmented separately, then linked | Each cell carried forward as the seed for the next time point (`--propagate`) |
|---|---|---|
| Cells per time point | 85, 78, 80 | 85, 102, 93 |
| Followed through all three time points | 33 | 52 |
| Median overlap (IoU) of linked cells, per step | 0.49, 0.48 | 0.55, 0.52 |
| Direct link from the first to the last time point vs the chain through the middle one | 24 agree, 2 differ, 7 not linked directly | 46 agree, 0 differ, 6 not linked directly |
| Median speed of followed cells | 0.63 µm/min | 0.43 µm/min |
| Run time | 23 s | 95 s |

The image barely changes between time points (correlation about 0.96 after removing the drift), but where the faces between cells are faint, a watershed run on each time point alone places them differently each time, so the same tissue is cut into different cells. Carrying each cell forward as a seed keeps the cut consistent, and its boundaries are still found in the new image. The two methods measure different speeds on the same images, so part of each speed is segmentation noise rather than cell movement. Cells with faint faces are followed least often: of the quarter of cells with the faintest faces, 7 of 22 last all three time points; of the quarter with the brightest, 16 of 21. Three time points are enough to show the method, not to measure how fast cells move.

```bash
# in 3d-cell-segmentation: segment every time point (this file needs more seeds than the defaults)
python segment_3d.py timelapse_1-2-3.czi --time all --seed-h 0.03 --seed-smooth 0.7 --tissue-factor 0.5 -o results
# here: track
python track_3d.py results/timelapse_1-2-3 --propagate
# in 3d-cell-segmentation: mesh and render the tracked cells of one time point
python mesh_3d.py results/timelapse_1-2-3_t00_tracks.tif -o results/meshes_t00
python blender/render_cells.py results/meshes_t00/cells.obj --color-by-id -o results/tracks_t00.png
```

Segmentation took 272 s for the three time points (3.6 GB peak memory), tracking 95 s with `--propagate` (3.2 GB), on a 4-core cloud VM.

## How it works (`track_3d.py`)

1. **Drift.** The shift of the whole sample between consecutive time points, by cross-correlation of the membrane images (taken from `<name>_tNN_overview.tif`; the cell masks are used if those are missing). Positions are reported as measured and with the drift removed, in the first time point's frame.
2. **Carry forward** (`--propagate`). From the second time point on, the cells of the time point before, moved by the drift and shrunk to their cores (`--core`, 1.5 µm inside their boundary), seed a watershed on the new membrane image, inside the new cell mask. A cell of the new time point's own segmentation with less than 10 % of its volume under those cores is new (it moved into view) and gets its own seed.
3. **Link.** Every cell is compared with every cell of the next time point by their overlap (intersection over union, IoU) after the drift is removed. One-to-one links maximize the total IoU (Hungarian algorithm); links below `--min-iou` (0.3) are dropped.
4. **Events.** An unlinked cell lying mostly (`--min-inside`, 50 %) inside a linked cell of the time point before is a *split* of that cell: a division, or the segmentation cutting a cell in two. The reverse is a *merge*. Other unlinked cells start or end a track (entering or leaving the imaged volume, or lost by the segmentation).
5. **Check.** With no hand-made tracks to compare with, the first and last time points are also linked directly, and those links are compared with the chain through the time points between.

```bash
python track_3d.py results/<name>               # link the separate segmentations
python track_3d.py results/<name> --propagate   # carry cells forward
python track_3d.py -h                           # every parameter
```

`results/<name>` is the prefix of `segment_3d.py --time` output: `<name>_tNN_cell_labels.tif` per time point, `<name>_tNN_overview.tif` (membrane images), `<name>_tNN_cells.csv` (cell classes) and `<name>_times.csv` (acquisition times). Use `--membrane <color>` if the segmentation used only one channel as the membrane.

| File | Contents |
|---|---|
| `<name>_tracks.csv` | One row per cell per time point: track, cell id, volume, position as measured and drift-corrected, IoU with the time point before, edge contact, class, parent track |
| `<name>_track_summary.csv` | One row per track: first and last time point, parent, net displacement, path length, mean speed (µm/min), volume change |
| `<name>_events.csv` | Splits, merges, starts and ends |
| `<name>_drift.csv` | Drift per step and in total (µm) |
| `<name>_tracks.tif`, `<name>_tNN_tracks.tif` | Cells painted with their track id: one T Z Y X stack for Fiji or napari, and one 3D file per time point for `mesh_3d.py` |
| `<name>_tracks.png` | One z plane per time point colored by track, and each followed cell's path |

`render_cells.py --color-by-id` gives every id a fixed color, the same as in `_tracks.png`, so a tracked cell has the same color in the render of every time point.

**Limits.** Carrying cells forward assumes cells move less than their core depth (1.5 µm) between time points, and it does not find divisions; for faster movement or divisions, link the separate segmentations instead. Speeds from a few time points include segmentation noise, as the two methods' different speeds on the same images show.

## Setup

```bash
poetry install            # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
poetry run pytest         # 4 tests on synthetic time-lapses with known motion
```

Python 3.12 or newer. Segmentation, meshes and renders need [3d-cell-segmentation](https://github.com/selenagupta/3d-cell-segmentation).

## Tests

The tests build tissues as Voronoi cells inside an ellipsoid, move them by a known drift plus a small random movement per cell, and shuffle the cell ids at every time point. They cover drift recovery, links through drift and movement, split and end events, and carrying cells forward to undo a merge in the next time point's segmentation.
