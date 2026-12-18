# cell-tracking

Collective cell migration tracking: follows every cell of a dense tissue through a 3D time-lapse in Python. It removes the drift of the whole sample (and, optionally, its turning, by rigid alignment on reference cells), links each cell to itself at the next time point by overlap with the Hungarian algorithm, and reports splits, merges, entries and exits. An optional mode carries each cell forward as the seed for the next time point's segmentation, which keeps the segmentation consistent over time.

The cells are segmented by [3d-cell-segmentation](https://github.com/selenagupta/3d-cell-segmentation) (intensity thresholds, morphology and a seeded 3D watershed on two-color Zeiss `.czi` z-stacks), which also makes the meshes and Blender renders.

## Pipeline

```
time-lapse .czi ──► segment_3d.py --time all ──► one 3D label volume per time point   (3d-cell-segmentation)
                ──► track_3d.py ─────────────► drift, tracks, speed and volume change per cell, events
                ──► mesh_3d.py, render_cells.py --color-by-id ──► 3D renders, one color per track   (3d-cell-segmentation)
                ──► blender/render_tracks.py ──► the tracked cells and their paths in one 3D render
time-lapse .czi ──► segment_3d.py --time all --spots green ──► spot positions per time point   (3d-cell-segmentation)
                ──► spots_3d.py ─────────────► spot tracks with gap closing, speed, diffusion coefficient
time-lapse .czi ──► zarr_io.py ──────────────► OME-Zarr store for long time-lapses (Dask, napari)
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

### Rigid alignment on reference cells (`--align`)

The sample also turns between time points. With `--align`, a rotation and translation fitted to the cells that hold still (picked automatically here, as the half of the linked cells that fit one rigid motion best) shows a turn of 2.4° per step, mostly about the z axis. That is stable: keeping 30 %, 50 % or 70 % of the cells gives 2.3° to 2.7°. At 20 µm from the center of the turn, 2.4° moves a cell 0.8 µm, more than the drift itself. Aligning every time point onto the first before linking:

| | Separate, linked | + `--align` | `--propagate` | + `--align` |
|---|---|---|---|---|
| Followed through all three time points | 33 | 36 | 52 | 54 |
| Direct link vs the chain (agree, differ, not linked) | 24, 2, 7 | 31, 0, 5 | 46, 0, 6 | 50, 0, 4 |
| Median speed of followed cells | 0.63 µm/min | 0.58 µm/min | 0.43 µm/min | 0.40 µm/min |
| Run time | 23 s | 92 s | 95 s | 173 s |

The fitted cells' centroids lie 1.2 to 1.3 µm (RMS) from the fitted motion, which includes their own movement and segmentation noise. Picked automatically, the reference cells are the half that move most like one rigid body. In collective migration that half may be moving together, and its motion would then be removed as if it were the sample's. Naming cells known not to migrate (`--reference`) avoids that.

```bash
python track_3d.py results/timelapse_1-2-3 --propagate --align                 # reference cells picked automatically
python track_3d.py results/timelapse_1-2-3 --propagate --reference 12 40 77    # ids in the first time point's labels
```

### Paths in Blender (`blender/render_tracks.py`)

![The 54 cells followed through all three time points (--propagate --align), see-through in their track colors, with each path drawn 5 times longer than it is](docs/tracks_render.png)

The cells of the first time point are drawn see-through in their track colors (the same colors as `_tracks.png` and `render_cells.py --color-by-id`; gray for cells not followed throughout), and each followed cell's path is a tube through its centroids, with a sphere at each time point and the biggest at the last. The followed cells move a median 1.4 µm per step, so the paths are drawn 5 times longer than they are (`--scale`). The paths use positions in the first time point's frame, so they match the first time point's cells, or any time point's after `--align`. Headless Cycles, 80 s on 4 cores.

```bash
python mesh_3d.py results/timelapse_1-2-3_t00_tracks.tif -o results/meshes_t00     # in 3d-cell-segmentation
python blender/render_tracks.py results/timelapse_1-2-3_tracks.csv results/meshes_t00/cells.obj -o results/tracks_render.png
```

### Photobleaching check

Every run that has the overview files also checks each channel for fading (`bleaching.py`). It measures the signal inside the segmented tissue, minus the background outside it, at each time point and fits an exponential decay. It also compares the share of tissue above a threshold fixed at the first time point with the share above each time point's own (Otsu) threshold.

![Brightness per time point with the fitted decay, and the share of tissue kept by a fixed and an adaptive threshold](docs/bleaching.png)

| Channel | Signal over the time-lapse | Fitted fading | Tissue above the first time point's threshold, at the last | Above its own threshold |
|---|---|---|---|---|
| magenta (membranes) | −7.1 % | 3.6 % per step (τ = 96 min) | 30.6 % | 33.1 % |
| green | +5.0 % | none | 7.8 % | 7.7 % |

The membranes fade slowly: over these three time points, a fixed threshold loses 8 % of the tissue it should keep. At 3.6 % per step the signal halves in about 19 steps, which a longer time-lapse would reach. `segment_3d.py` thresholds every time point on its own, which follows the fading. Each cell's mean intensity per channel goes into `_tracks.csv`, as measured and as a signal corrected for fading. The correction subtracts that time point's background and multiplies by exp(t / τ). The camera offset does not fade, so it is not scaled.

Segmentation took 272 s for the three time points (3.6 GB peak memory), tracking 95 s with `--propagate` (3.2 GB), on a 4-core cloud VM.

## How it works (`track_3d.py`)

1. **Drift.** The shift of the whole sample between consecutive time points, by cross-correlation of the membrane images (taken from `<name>_tNN_overview.tif`; the cell masks are used if those are missing). Positions are reported as measured and with the drift removed, in the first time point's frame.
2. **Rigid alignment** (`--align`, `--reference`; `registration.py`). Cells are linked once with the drift alone, and the linked cells' centroids give a rotation and translation from each time point onto the one before (Kabsch: least squares, from the SVD of the centroids' cross-covariance). The fit uses the reference cells given by `--reference` (followed through the links), or else trimmed least squares: refit on the `--keep` share (50 %) of cells that fit best until that set stops changing, so migrating cells and wrong links drop out. Like ICP, the time point is then moved by the fit, linked again and the fit refined until it stops changing. Every time point is resampled into the first one's frame (labels by nearest voxel, membrane images linearly) and the steps below run on the aligned time-lapse. Distances are in µm, so the anisotropic voxels do not bias the fit. On a synthetic sheet of 37 cells turning 10° per step, it finds the turn within 0.1° and follows every cell, where the drift alone loses 5 of them. It fails once most of the first, drift-only links are wrong (at 15° per step on that sheet).
3. **Carry forward** (`--propagate`). From the second time point on, the cells of the time point before, moved by the drift and shrunk to their cores (`--core`, 1.5 µm inside their boundary), seed a watershed on the new membrane image, inside the new cell mask. A cell of the new time point's own segmentation with less than 10 % of its volume under those cores is new (it moved into view) and gets its own seed.
4. **Link.** Every cell is compared with every cell of the next time point by their overlap (intersection over union, IoU) after the drift is removed. One-to-one links maximize the total IoU (Hungarian algorithm); links below `--min-iou` (0.3) are dropped.
5. **Events.** An unlinked cell lying mostly (`--min-inside`, 50 %) inside a linked cell of the time point before is a *split* of that cell: a division, or the segmentation cutting a cell in two. The reverse is a *merge*. Other unlinked cells start or end a track (entering or leaving the imaged volume, or lost by the segmentation).
6. **Check.** With no hand-made tracks to compare with, the first and last time points are also linked directly, and those links are compared with the chain through the time points between.

```bash
python track_3d.py results/<name>               # link the separate segmentations
python track_3d.py results/<name> --propagate   # carry cells forward
python track_3d.py -h                           # every parameter
```

`results/<name>` is the prefix of `segment_3d.py --time` output: `<name>_tNN_cell_labels.tif` per time point, `<name>_tNN_overview.tif` (membrane images), `<name>_tNN_cells.csv` (cell classes) and `<name>_times.csv` (acquisition times). Use `--membrane <color>` if the segmentation used only one channel as the membrane.

| File | Contents |
|---|---|
| `<name>_tracks.csv` | One row per cell per time point: track, cell id, volume, position as measured and in the first time point's frame (drift removed, or aligned with `--align`), IoU with the time point before, edge contact, class, parent track, and per channel the cell's mean intensity and its bleach-corrected signal |
| `<name>_track_summary.csv` | One row per track: first and last time point, parent, net displacement, path length, mean speed (µm/min), volume change |
| `<name>_events.csv` | Splits, merges, starts and ends |
| `<name>_drift.csv` | Drift per step and in total (µm) |
| `<name>_bleaching.csv`, `<name>_bleaching.png` | Per channel and time point: mean inside and outside the tissue, signal, Otsu threshold, share of tissue above the first and the own threshold, and the fitted decay |
| `<name>_alignment.csv` | With `--align`, instead of `_drift.csv`: per step, the fitted turn, the turn from the first time point, how many cells the fit used and which (ids at the time point before), and their RMS distance from the fitted motion |
| `<name>_tracks.tif`, `<name>_tNN_tracks.tif` | Cells painted with their track id: one T Z Y X stack for Fiji or napari (with `--chunked`: `<name>_tracks.ome.zarr` instead), and one 3D file per time point for `mesh_3d.py`; with `--align`, resampled into the first time point's frame |
| `<name>_tracks.png` | One z plane per time point colored by track, and each followed cell's path |

`render_cells.py --color-by-id` gives every id a fixed color, the same as in `_tracks.png`, so a tracked cell has the same color in the render of every time point.

**Limits.** Carrying cells forward assumes cells move less than their core depth (1.5 µm) between time points, and it does not find divisions; for faster movement or divisions, link the separate segmentations instead. Speeds from a few time points include segmentation noise, as the two methods' different speeds on the same images show.

## Tracking small spots (`spots_3d.py`)

For small bright spots, such as small proteins imaged in a second channel, `spots_3d.py` links the spot positions that `segment_3d.py --time all --spots <color>` writes for each time point (`<name>_tNN_<color>_spots.csv`). It follows the linear assignment (LAP) framework of Jaqaman et al. (2008), which TrackMate also uses:

1. **Frame to frame.** One assignment (Hungarian algorithm) on squared distance matches the spots of consecutive time points. Each spot may also end its track and each new spot start one, at the cost of a link of `--max-step` µm; longer links are not allowed. The sample's motion is removed first: from `track_3d.py`'s `_drift.csv` or `_alignment.csv` (`--frame`), or else from the spots themselves (link, remove the median displacement, link again).
2. **Gap closing.** A spot that vanishes for up to `--max-gap` time points (it blinked, or left the focal plane) is rejoined by a second assignment over all track ends and starts. Random motion spreads with the square root of time, so the allowed distance grows as max_step × sqrt(gap + 1).
3. **Motion.** Per track: path length, mean speed and, from the mean squared displacement (MSD = 6 D τ in 3D), a diffusion coefficient D.

```bash
python segment_3d.py movie.czi --time all --membrane magenta --spots green -o results   # in 3d-cell-segmentation
python track_3d.py results/movie --align                                                # optional: the sample's motion
python spots_3d.py results/movie --color green --frame results/movie_alignment.csv --max-step 1.5
```

There is no time-lapse of moving spots here yet, so it is checked on simulated ones (`benchmarks/spot_tracking.py`, raw numbers in `benchmarks/results/spot_tracking.csv`). The spots move at random on top of a drift of 0.5 µm per step, imaged every 30 s for 20 time points. Each spot is missed at 10 % of the time points. `--max-step` is 3 RMS steps, and the drift is estimated from the spots. Mean of 5 runs each:

| RMS step | Spot spacing | Gap closing | True links found | Wrong links | Tracks per spot | D error |
|---|---|---|---|---|---|---|
| 0.95 µm | 5.4 µm | off | 89 % | 2.2 % | 2.6 | −11 % |
| 0.95 µm | 5.4 µm | up to 2 missed | 97 % | 2.7 % | 1.04 | −6 % |
| 0.95 µm | 3.7 µm | up to 2 missed | 92 % | 7.8 % | 1.09 | −2 % |
| 1.34 µm | 5.4 µm | up to 2 missed | 95 % | 5.1 % | 1.07 | −6 % |
| 1.90 µm | 5.4 µm | up to 2 missed | 88 % | 11.7 % | 1.12 | 0 % |
| 1.90 µm | 3.7 µm | up to 2 missed | 72 % | 27.7 % | 1.09 | −2 % |

Gap closing keeps each spot in about one track instead of two or three, for a small rise in wrong links. Linking gets hard once spots move by half their spacing between time points: image faster, or lower `--max-step`. Detection (`detect()`, a difference of Gaussians above median + 6 × MAD with sub-voxel centers) found all 40 rendered spots with no false ones, within 0.034 µm RMS, at 0.29 × 0.21 × 0.21 µm voxels.

## Long time-lapses: OME-Zarr and chunked processing

A long time-lapse does not fit in memory. 70 time points of 2 × 157 × 488 × 488 voxels are 10.5 GB as 16-bit and 21 GB as the 32-bit floats the processing works in. `zarr_io.py` keeps the images on disk as OME-Zarr and hands out one time point at a time:

- **Conversion.** `python zarr_io.py movie.czi movie.ome.zarr [--labels results/movie]` writes the `.czi` one time point at a time as OME-Zarr (NGFF 0.4: axes t, c, z, y, x with the voxel size, time step and channel names) in chunks of 1 × 1 × 32 × 256 × 256 voxels, compressed with Blosc (zstd, lossless). `--labels` adds the cell labels from 3d-cell-segmentation as an NGFF label image. The store reads correctly with ome-zarr-py, the reader napari's OME-Zarr plugin uses. The example time-lapse converts in 9 s to 169 MB with its labels (the `.czi` is 449 MB), and reads back identical to the original voxels.
- **Dask.** `open_ome_zarr` opens a store as a lazy Dask array, and `per_frame` / `per_step` run a function on every time point (or pair of consecutive time points) two at a time, so memory stays at a few time points whatever the length.
- **`track_3d.py --chunked`.** Reads each time point's labels and images when it is needed and keeps only the last three of each in memory, writes the volumes it computes (aligned, carried forward) to zarr scratch files that it deletes at the end, and writes the track ids as `<name>_tracks.ome.zarr` instead of one TIFF stack. The results are the same as without it.

**Memory benchmark** (`benchmarks/memory.py`, raw numbers in `benchmarks/results/memory.csv`). There is no 70-time-point time-lapse here, so the benchmark makes one from the example's three time points, each shifted by one voxel more than the last, like a drifting sample. It runs the steps that need every voxel of every time point: the threshold and foreground level of each channel and time point (as in the photobleaching check) and the drift between consecutive time points (cross-correlation of the membrane channel). Each run is its own process; peak memory is its peak resident set size, on a machine with 15 GB of memory and 4 cores.

| Time points | Data (16-bit) | Everything in memory: peak, time | Chunked from OME-Zarr with Dask: peak, time |
|---|---|---|---|
| 4 | 0.60 GB | 2.60 GB, 9 s | |
| 8 | 1.20 GB | 4.92 GB, 22 s | |
| 12 | 1.79 GB | 7.27 GB, 30 s | 2.09 GB, 21 s |
| 70 | 10.5 GB | about 41 GB (0.58 GB per time point; does not fit) | 2.42 GB, 119 s |

Both modes give identical numbers. Held in memory, each time point costs about four times its 16-bit size (the 32-bit copy plus the cross-correlation's working arrays); chunked, the peak stays near 2.4 GB from 12 to 70 time points.

**The tracker itself** (`benchmarks/memory_tracking.py`, raw numbers in `benchmarks/results/memory_tracking.csv`). The same kind of long series, made from the example's segmentations (labels and overviews), linked by `track_3d.py` with and without `--chunked`:

| Time points | In memory: peak, time | `--chunked`: peak, time |
|---|---|---|
| 4 | 2.36 GB, 45 s | 2.32 GB, 52 s |
| 12 | 6.73 GB, 124 s | 2.32 GB, 140 s |

The tracks are the same both ways. In memory, the peak grows by 0.55 GB per time point (about 38 GB for 70); with `--chunked` it stays at 2.3 GB, for about 12 % more time spent reading from disk. On the example's own three time points with `--align --propagate`, the two modes write identical tables and track ids.


## Setup

```bash
poetry install            # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
poetry run pytest         # 22 tests on synthetic time-lapses with known motion and fading
```

`pip install bpy` (or Blender itself) for `blender/render_tracks.py`. Python 3.12 or newer. Segmentation, meshes and renders need [3d-cell-segmentation](https://github.com/selenagupta/3d-cell-segmentation).

With Docker (the image installs the locked dependencies; the 22 tests pass inside it):

```bash
docker build -t cell-tracking .
docker run --rm -v "$PWD/results:/data" cell-tracking track_3d.py /data/timelapse --align --chunked
docker build --build-arg WITH_BLENDER=1 -t cell-tracking:blender .   # adds bpy for blender/render_tracks.py
```

## Tests

The tests build tissues as Voronoi cells inside an ellipsoid, move them by a known drift plus a small random movement per cell, and shuffle the cell ids at every time point. They cover drift recovery, links through drift and movement, split and end events, and carrying cells forward to undo a merge in the next time point's segmentation. The alignment tests turn a sheet of cells by a known angle per step: the rigid fit (exact on points, and ignoring a migrating third), resampling a label volume, fixing the links the turn breaks, and leaving a migrating group of cells out of the fit, picked automatically or from given reference cells. The bleaching tests fade one channel of a synthetic tissue at a known rate: the fitted rate, corrected per-cell signals, a fixed threshold losing tissue where an adaptive one does not, and no correction for a channel that brightens. The spot tests cover leaving far spots unlinked, gap closing on blinking spots, recovering the drift and the diffusion coefficient, detecting rendered spots, and reading the alignment that `track_3d.py --align` writes. The storage tests cover the lazy lists, an OME-Zarr round trip with labels, per-time-point runs with Dask, and `--chunked` giving the same tracks and track ids as a run in memory.
