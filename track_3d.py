"""Track segmented cells through a 3D time-lapse.

Each time point is segmented on its own, by `segment_3d.py --time all` from
https://github.com/selenagupta/3d-cell-segmentation, then cells are linked
from one time point to the next:

1. **Drift.** The whole sample can shift between time points. The shift is
   found by phase correlation of the cell masks of consecutive time points
   (sub-voxel), and positions are reported both as measured and with the
   drift removed (in the first time point's frame).
   With `--align`, every time point is also turned onto the first by a
   rigid fit to cells that hold still (see registration.py).
2. **Overlap.** After undoing the drift, every cell at time t is compared
   with every cell at t + 1 by their overlap (intersection over union, IoU).
3. **Assignment.** One-to-one links are chosen to maximize the total IoU
   (Hungarian algorithm); links below `--min-iou` are dropped.
4. **Events.** A cell at t + 1 left without a link that lies mostly (over
   `--min-inside`) inside a linked cell of time t is a *split* of that cell
   (a division, or the segmentation cutting one cell in two). The reverse is
   a *merge*. Any other unlinked cell starts or ends a track (it entered or
   left the imaged volume, or was not segmented there).

Without hand-made tracks to compare with, the links are checked against
themselves: time points t and t + 2 are also linked directly, and the
direct links are compared with the two-step chain through t + 1.

    python segment_3d.py timelapse.czi --time all -o results   # in 3d-cell-segmentation
    python track_3d.py results/timelapse --propagate

Writes `<name>_tracks.csv` (one row per cell per time point: track, cell id,
volume, position as measured and drift-corrected), `<name>_track_summary.csv`
(one row per track: span, parent, net displacement, path length, speed,
volume change), `<name>_events.csv` (splits, merges, starts, ends),
`<name>_drift.csv` (or `<name>_alignment.csv` with --align),
`<name>_bleaching.csv` and `.png` (photobleaching check, see bleaching.py),
`<name>_tracks.tif` (cells painted with their track id,
T Z Y X for Fiji or napari; also one `<name>_tNN_tracks.tif` per time point
for 3d-cell-segmentation's mesh_3d.py) and `<name>_tracks.png`.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from volumes import foreground_level, membrane_contrast, read_labels


def id_color(i):
    """Fixed RGB color per track id: hues spaced by the golden ratio (as render_cells.py --color-by-id)."""
    import colorsys

    return colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.6, 0.95)


def estimate_drift(prev, curr, spacing, b=2):
    """Shift (z, y, x voxels) that moves `curr` onto `prev`, by cross-correlation.

    Takes membrane images, or label volumes (then the cell masks are used).
    Both are binned `b` × in XY and smoothed by 1 µm first. The membrane
    images are the better choice: a mask's outline also moves wherever the
    segmentation changed.
    """
    from skimage.registration import phase_cross_correlation

    sp = np.array([spacing[0], spacing[1] * b, spacing[2] * b])

    def prep(vol):
        v = (vol > 0).astype(np.float32) if np.issubdtype(vol.dtype, np.integer) else vol.astype(np.float32)
        z, y, x = v.shape
        v = v[:, : y // b * b, : x // b * b].reshape(z, y // b, b, x // b, b).mean((2, 4))
        v = ndi.gaussian_filter(v, 1.0 / sp)
        return v - v.mean()

    shift, _, _ = phase_cross_correlation(prep(prev), prep(curr), upsample_factor=10, normalization=None)
    return shift * [1, b, b]


def membrane_image(overview, membrane=None):
    """Membrane image from segment_3d.py's <name>_overview.tif, built the way segment_3d.py builds it.

    Both raw channels merged after matching their brightness, or only the
    `membrane` channel.
    """
    import tifffile

    with tifffile.TiffFile(overview) as tif:
        stack = tif.asarray()  # Z, C, Y, X: two raw channels, labels, classes
        names = list((tif.imagej_metadata or {}).get("Labels", []))[:2]
    a, b = stack[:, 0].astype(np.float32), stack[:, 1].astype(np.float32)
    if membrane:
        if membrane not in names:
            raise SystemExit(f"{overview.name} has channels {names}, not '{membrane}'")
        return (a, b)[names.index(membrane)]
    scale = foreground_level(a) / foreground_level(b)
    return np.maximum(a, b * scale)


def cores(labels, spacing, depth_um):
    """Each cell's voxels at least `depth_um` from its boundary (its deepest voxel if thinner)."""
    from skimage.segmentation import find_boundaries

    inside = (labels > 0) & ~find_boundaries(labels, mode="inner")
    depth = ndi.distance_transform_edt(inside, sampling=spacing)
    out = np.where(depth >= depth_um, labels, 0)
    ids = np.flatnonzero(np.bincount(labels.ravel())[1:]) + 1
    missing = np.setdiff1d(ids, np.unique(out))
    if len(missing):
        for k, pos in zip(missing, ndi.maximum_position(depth, labels, missing)):
            out[pos] = k
    return out


def propagate(frames, images, spacing, shifts, core_um=1.5, min_new=0.1, min_volume=30.0, new_list=None):
    """Segment every time point after the first from the one before.

    The cells of time t - 1, moved by the drift and shrunk to their cores
    (`core_um` inside their boundary), seed a watershed on the membrane
    image of time t, inside time t's own cell mask. A cell of time t's own
    segmentation that has less than `min_new` of its volume under those cores
    is new (it moved into view) and gets its own seed. Returns the new
    label volumes; ids carry over, so a cell keeps its id while it is seen.
    `new_list(example, name)` makes the list they go in (default: in memory;
    zarr_io.frames_like for one on disk).
    """
    from skimage import morphology, segmentation

    out = [] if new_list is None else new_list(frames[0].astype(np.uint32), "propagated")
    out.append(frames[0] if new_list is None else frames[0].astype(np.uint32))
    next_id = int(frames[0].max()) + 1
    min_vox = int(min_volume / np.prod(spacing))
    for t in range(1, len(frames)):
        mask = frames[t] > 0
        markers = cores(shift_labels(out[t - 1], shifts[t]), spacing, core_um) * mask
        inter, va, _ = overlaps(frames[t], markers)
        own = cores(frames[t], spacing, core_um)
        for i in np.flatnonzero(va[1:]) + 1:
            if inter[i, 1:].sum() < min_new * va[i]:
                markers[(own == i) & (markers == 0)] = next_id
                next_id += 1
        lab = segmentation.watershed(membrane_contrast(images[t], spacing), markers, mask=mask)
        out.append(morphology.remove_small_objects(lab, max_size=min_vox - 1).astype(np.uint32))
    return out


def shift_labels(labels, shift):
    """Labels moved by a whole number of voxels (z, y, x), zero where nothing moved in."""
    s = np.round(shift).astype(int)
    out = np.zeros_like(labels)
    src, dst = [], []
    for k, n in zip(s, labels.shape):
        src.append(slice(max(-k, 0), n - max(k, 0)))
        dst.append(slice(max(k, 0), n - max(-k, 0)))
    out[tuple(dst)] = labels[tuple(src)]
    return out


def overlaps(la, lb):
    """Voxel counts: inter[i, j] shared by cell i of `la` and j of `lb`; sizes va, vb."""
    na, nb = int(la.max()), int(lb.max())
    both = (la > 0) & (lb > 0)
    pair = la[both].astype(np.int64) * (nb + 1) + lb[both]
    inter = np.bincount(pair, minlength=(na + 1) * (nb + 1)).reshape(na + 1, nb + 1)
    va = np.bincount(la.ravel(), minlength=na + 1)
    vb = np.bincount(lb.ravel(), minlength=nb + 1)
    return inter, va, vb


def link(la, lb, shift=(0, 0, 0), min_iou=0.3, min_inside=0.5):
    """Link the cells of two label volumes; `lb` is moved by `shift` first.

    Returns a dict: `links` [(i, j, iou)], `splits` [(i, j)] (j is a new cell
    split off cell i), `merges` [(i, j)] (cell i merged into cell j), `ends`
    [i] and `starts` [j].
    """
    inter, va, vb = overlaps(la, shift_labels(lb, shift))
    # Sizes after the shift lose cells moved partly out of view; use the full sizes.
    vb = np.bincount(lb.ravel(), minlength=len(vb))
    ia = np.flatnonzero(va[1:]) + 1
    ib = np.flatnonzero(vb[1:]) + 1
    sub = inter[np.ix_(ia, ib)].astype(float)
    iou = sub / (va[ia, None] + vb[None, ib] - sub)
    rows, cols = linear_sum_assignment(-iou)
    keep = iou[rows, cols] >= min_iou
    links = [(int(ia[r]), int(ib[c]), float(iou[r, c])) for r, c in zip(rows[keep], cols[keep])]
    linked_a = {i for i, _, _ in links}
    linked_b = {j for _, j, _ in links}
    a_to_b = {i: j for i, j, _ in links}
    b_to_a = {j: i for i, j, _ in links}

    splits, starts = [], []
    for c, j in enumerate(ib):
        if j in linked_b:
            continue
        r = int(np.argmax(sub[:, c]))
        if sub[r, c] / vb[j] >= min_inside and ia[r] in linked_a:
            splits.append((int(ia[r]), int(j)))
        else:
            starts.append(int(j))
    merges, ends = [], []
    for r, i in enumerate(ia):
        if i in linked_a:
            continue
        c = int(np.argmax(sub[r]))
        if sub[r, c] / va[i] >= min_inside and ib[c] in linked_b:
            merges.append((int(i), int(ib[c])))
        else:
            ends.append(int(i))
    return dict(links=links, splits=splits, merges=merges, ends=ends, starts=starts,
                a_to_b=a_to_b, b_to_a=b_to_a)


def cell_table(labels, spacing):
    """Volume (µm³), centroid (µm) and whether each cell touches the edge of the volume."""
    ids = np.flatnonzero(np.bincount(labels.ravel())[1:]) + 1
    com = np.array(ndi.center_of_mass(np.ones_like(labels, dtype=np.uint8), labels, ids)) * spacing
    vol = ndi.sum_labels(np.ones_like(labels, dtype=np.uint8), labels, ids) * np.prod(spacing)
    faces = [labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[:, :, 0], labels[:, :, -1]]
    edge = np.isin(ids, np.unique(np.concatenate([f.ravel() for f in faces])))
    return pd.DataFrame(dict(cell_id=ids, volume_um3=vol, z_um=com[:, 0], y_um=com[:, 1],
                             x_um=com[:, 2], at_edge=edge))


def drifts(volumes, spacing):
    """Shift of every time point onto the one before (the first is zero)."""
    return [np.zeros(3)] + [estimate_drift(volumes[t - 1], volumes[t], spacing) for t in range(1, len(volumes))]


def align(frames, spacing, shifts, images=None, reference=None, keep=0.5, min_iou=0.3, min_inside=0.5,
          passes=10, new_list=None):
    """Rigid alignment of every time point onto the first, on reference cells (see registration.py).

    `shifts` are the drifts used for the first, shift-only linking.
    `reference`: cell ids in the first time point to fit on (followed through
    the links); None picks them by trimmed least squares, keeping the `keep`
    share of linked cells that fit best. Returns (aligned frames, aligned
    images or None, transforms to the first time point's frame, table of the
    fitted steps).
    """
    from registration import compose, fit_rigid, matched_centroids, resample, rotation_deg

    def fit(la, lb, shift, ref):
        s = link(la, lb, shift, min_iou, min_inside)
        links = [x for x in s["links"] if ref is None or x[0] in ref]
        p, q, ids = matched_centroids(la, lb, links, spacing)
        r, t, used, res = fit_rigid(p, q, keep=keep if ref is None else 1.0)
        return r, t, ids[used], res[used], s

    make = new_list or (lambda example, name: [])
    total = [(np.eye(3), np.zeros(3))]
    out_frames = make(frames[0], "aligned_labels")
    out_frames.append(frames[0])
    out_images = None
    if images is not None:
        out_images = make(images[0], "aligned_images")
        out_images.append(images[0])
    ref = None if reference is None else set(int(x) for x in reference)
    rows = []
    for k in range(1, len(frames)):
        # First pass on the drift alone. Then, like ICP: move time k by the fit so
        # far, link again (recovering links the turn broke) and refine, until the
        # update is negligible.
        r, t, used, res, s = fit(frames[k - 1], frames[k], shifts[k], ref)
        step = (r, t)
        for _ in range(passes):
            moved = resample(frames[k], spacing, *step)
            r, t, used, res, s = fit(frames[k - 1], moved, np.zeros(3), ref)
            step = compose((r, t), step)
            if rotation_deg(r) < 0.01 and np.linalg.norm(t) < 0.01:
                break
        if ref is not None:
            ref = {j for i, j, _ in s["links"] if i in ref}
            if len(ref) < 3:
                raise SystemExit(f"fewer than 3 reference cells are still linked at time point {k}")
        # Previous time point's cells were already moved into the first frame's coordinates.
        total.append(compose(total[k - 1], step))
        out_frames.append(resample(frames[k], spacing, *total[k]))
        if images is not None:
            out_images.append(resample(images[k], spacing, *total[k], order=1))
        r_k, t_k = total[k]
        rows.append(dict(t=k, cells_fitted=len(used), rotation_deg=rotation_deg(step[0]),
                         rotation_from_first_deg=rotation_deg(r_k),
                         rms_residual_um=float(np.sqrt(np.mean(res ** 2))),
                         cells_used=" ".join(map(str, sorted(int(x) for x in used))),
                         # x_first = r x + t (µm, z y x): this time point into the first one's frame
                         **{f"r_{a}{b}": r_k[i, j] for i, a in enumerate("zyx") for j, b in enumerate("zyx")},
                         **{f"t_{a}_um": t_k[i] for i, a in enumerate("zyx")}))
    return out_frames, out_images, total, pd.DataFrame(rows)


def track(frames, spacing, times, min_iou=0.3, min_inside=0.5, shifts=None):
    """Link a list of label volumes. `shifts`: from drifts() (default: from the cell masks).

    Returns (tracks, events, drift, (steps, shifts)).
    """
    n = len(frames)
    shifts = drifts(frames, spacing) if shifts is None else [np.asarray(s, float) for s in shifts]
    total = np.cumsum(shifts, axis=0)  # voxels that move time t into time 0's frame

    steps = [link(frames[t], frames[t + 1], shifts[t + 1], min_iou, min_inside) for t in range(n - 1)]

    cells = [cell_table(f, spacing) for f in frames]
    owner = [{} for _ in range(n)]  # cell id -> track id at each time point
    events, parent, next_id = [], {}, 1
    for j in cells[0].cell_id:
        owner[0][j] = next_id
        next_id += 1
    for t, s in enumerate(steps):
        for i, j, _ in s["links"]:
            owner[t + 1][j] = owner[t][i]
        for i, j in s["splits"]:
            owner[t + 1][j] = next_id
            parent[next_id] = owner[t][i]
            events.append(dict(t=t + 1, event="split", track=next_id, other_track=owner[t][i], cell_id=j))
            next_id += 1
        for j in s["starts"]:
            owner[t + 1][j] = next_id
            events.append(dict(t=t + 1, event="start", track=next_id, other_track=np.nan, cell_id=j))
            next_id += 1
        for i, j in s["merges"]:
            events.append(dict(t=t, event="merge", track=owner[t][i], other_track=owner[t + 1][j], cell_id=i))
        for i in s["ends"]:
            events.append(dict(t=t, event="end", track=owner[t][i], other_track=np.nan, cell_id=i))

    rows = []
    for t in range(n):
        df = cells[t].copy()
        df.insert(0, "t", t)
        df.insert(1, "time_s", times[t])
        df.insert(2, "track", df.cell_id.map(owner[t]))
        corr = total[t] * spacing
        for k, c in enumerate("zyx"):
            df[f"{c}_drift_corrected_um"] = df[f"{c}_um"] + corr[k]
        iou = {j: v for _, j, v in steps[t - 1]["links"]} if t else {}
        df["iou_with_previous"] = df.cell_id.map(iou)
        rows.append(df)
    tracks = pd.concat(rows, ignore_index=True)
    tracks["parent_track"] = tracks.track.map(parent)
    drift_df = pd.DataFrame(dict(t=range(n), time_s=times,
                                 **{f"step_{c}_um": np.array(shifts)[:, k] * spacing[k] for k, c in enumerate("zyx")},
                                 **{f"total_{c}_um": total[:, k] * spacing[k] for k, c in enumerate("zyx")}))
    events = pd.DataFrame(events, columns=["t", "event", "track", "other_track", "cell_id"])
    return tracks, events, drift_df, (steps, shifts)


def summarize(tracks):
    """One row per track: span, parent, displacement, speed and volume change."""
    rows = []
    for tid, g in tracks.sort_values("t").groupby("track"):
        p = g[["z_drift_corrected_um", "y_drift_corrected_um", "x_drift_corrected_um"]].to_numpy()
        steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
        minutes = (g.time_s.iloc[-1] - g.time_s.iloc[0]) / 60
        rows.append(dict(
            track=tid, first_t=g.t.iloc[0], last_t=g.t.iloc[-1], time_points=len(g),
            parent_track=g.parent_track.iloc[0], at_edge=bool(g.at_edge.any()),
            net_displacement_um=round(float(np.linalg.norm(p[-1] - p[0])), 3),
            path_length_um=round(float(steps.sum()), 3),
            mean_speed_um_per_min=round(float(steps.sum() / minutes), 3) if minutes > 0 else np.nan,
            volume_first_um3=round(float(g.volume_um3.iloc[0]), 1),
            volume_change_pct=round(float(100 * (g.volume_um3.iloc[-1] / g.volume_um3.iloc[0] - 1)), 1),
            min_iou=round(float(g.iou_with_previous.min()), 3) if len(g) > 1 else np.nan))
    return pd.DataFrame(rows)


def skip_check(frames, steps, shifts, min_iou=0.3, min_inside=0.5):
    """Link t and t + 2 directly and compare with the chain through t + 1.

    Counts, over cells of time t with a two-step chain: `agree` (the direct
    link ends on the same cell), `differ` (it ends on another cell) and
    `unlinked` (no direct link, e.g. the overlap after two steps is below
    `min_iou`).
    """
    n = dict(agree=0, differ=0, unlinked=0)
    for t in range(len(frames) - 2):
        direct = link(frames[t], frames[t + 2], shifts[t + 1] + shifts[t + 2], min_iou, min_inside)["a_to_b"]
        for i, j in steps[t]["a_to_b"].items():
            k = steps[t + 1]["a_to_b"].get(j)
            if k is None:
                continue
            n["agree" if direct.get(i) == k else "unlinked" if i not in direct else "differ"] += 1
    return n


def find_frames(prefix):
    """<prefix>_t00_cell_labels.tif, ... sorted by time point, and the time points' numbers."""
    pat = re.compile(re.escape(prefix.name) + r"_t(\d+)_cell_labels\.tif$")
    found = sorted((int(m.group(1)), f) for f in prefix.parent.iterdir() if (m := pat.match(f.name)))
    if len(found) < 2:
        raise SystemExit(f"need at least two {prefix.name}_tNN_cell_labels.tif files in {prefix.parent}")
    return found


def plot(frames, tracks, spacing, path, z=None, images=None, arrow_scale=5.0):
    """One z plane of every time point, plus how far each cell moved.

    Cells followed through every time point keep one color per track; the
    others are gray. With `images`, the membrane image is drawn underneath.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    n = len(frames)
    shown = list(range(n)) if n <= 4 else sorted(set(np.linspace(0, n - 1, 4).round().astype(int)))
    z = frames[0].shape[0] // 2 if z is None else z
    span = tracks.groupby("track").t.nunique()
    full = set(span.index[span == n])
    colors = np.array([(0, 0, 0)] + [id_color(i) if i in full else (0.45, 0.45, 0.45)
                                     for i in range(1, int(tracks.track.max()) + 1)])
    ext = (0, frames[0].shape[2] * spacing[2], frames[0].shape[1] * spacing[1], 0)
    fig, axes = plt.subplots(1, len(shown) + 1, figsize=(4.2 * (len(shown) + 1), 4.8), facecolor="black")
    for t, ax in zip(shown, axes[:-1]):
        lab = frames[t][z]
        g = tracks[tracks.t == t]
        lut = np.zeros(int(frames[t].max()) + 1, int)
        lut[g.cell_id.to_numpy()] = g.track.to_numpy()
        fill = colors[lut[lab]]
        if images is not None:
            im = ndi.gaussian_filter(images[t][z].astype(np.float32), 1.0)
            lo, hi = np.percentile(im, [50, 99.8])
            gray = np.clip((im - lo) / (hi - lo), 0, 1)[..., None] * np.ones(3)
            img = np.where((lab > 0)[..., None], 0.55 * gray + 0.45 * fill, gray)
        else:
            img = fill
        img[find_boundaries(lab, mode="inner")] = 0
        ax.imshow(img, extent=ext)
        ax.set_title(f"{g.time_s.iloc[0] / 60:.1f} min, z = {z * spacing[0]:.1f} µm", color="white")
    ax = axes[-1]
    ax.set_facecolor("black")
    for tid, g in tracks[tracks.track.isin(full)].sort_values("t").groupby("track"):
        x, y = g.x_drift_corrected_um.to_numpy(), g.y_drift_corrected_um.to_numpy()
        ax.plot(x[0] + (x - x[0]) * arrow_scale, y[0] + (y - y[0]) * arrow_scale, "-", color=colors[tid], lw=1.5)
        ax.plot(x[0], y[0], "o", color=colors[tid], ms=3)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_title(f"path of each followed cell (× {arrow_scale:g})", color="white")
    for ax in axes:
        ax.tick_params(colors="gray")
        ax.set_xlabel("x (µm)", color="gray")
    axes[0].set_ylabel("y (µm)", color="gray")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="black")
    plt.close(fig)


def raw_channels(overview):
    """The two raw channels of segment_3d.py's <name>_overview.tif, and their names."""
    import tifffile

    with tifffile.TiffFile(overview) as tif:
        stack = tif.asarray()
        names = list((tif.imagej_metadata or {}).get("Labels", []))[:2] or ["channel_0", "channel_1"]
    return names, [stack[:, 0].copy(), stack[:, 1].copy()]  # copies, so the 4-channel stack is freed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", type=Path,
                    help="results/<name>: reads <name>_tNN_cell_labels.tif and <name>_times.csv")
    ap.add_argument("--min-iou", type=float, default=0.3, help="weakest overlap kept as a link")
    ap.add_argument("--min-inside", type=float, default=0.5,
                    help="share of an unlinked cell that must lie in one cell to call a split or merge")
    ap.add_argument("--propagate", action="store_true",
                    help="segment each time point after the first from the one before (cells carried "
                         "forward as seeds), instead of linking the separate segmentations; needs "
                         "<name>_tNN_overview.tif")
    ap.add_argument("--core", type=float, default=1.5,
                    help="with --propagate: seeds are the cells shrunk by this much, µm")
    ap.add_argument("--membrane", default=None, metavar="COLOR",
                    help="the membrane channel, if segment_3d.py was run with --membrane")
    ap.add_argument("--no-drift", action="store_true", help="assume the sample did not move")
    ap.add_argument("--align", action="store_true",
                    help="before linking, align every time point onto the first with a rotation and "
                         "translation fitted to the cells that hold still (see registration.py)")
    ap.add_argument("--reference", nargs="+", type=int, metavar="ID",
                    help="with --align: fit on these cells (ids in the first time point's labels), e.g. "
                         "cells known not to migrate; default: picked automatically")
    ap.add_argument("--keep", type=float, default=0.5,
                    help="with automatic --align: share of the linked cells the fit keeps")
    ap.add_argument("--plot-z", type=int, default=None, help="z plane shown in the figure (default: middle)")
    ap.add_argument("--chunked", action="store_true",
                    help="keep only a few time points in memory: read each when it is needed and write "
                         "computed ones to zarr scratch files (for long time-lapses; same results)")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: next to the labels)")
    p = ap.parse_args()

    out, name = p.out or p.prefix.parent, p.prefix.name
    out.mkdir(parents=True, exist_ok=True)
    found = find_frames(p.prefix)
    spacing = read_labels(found[0][1])[1]
    new_list, scratch = None, None
    if p.chunked:
        import tempfile

        from zarr_io import LazyFrames, frames_like

        scratch = Path(tempfile.mkdtemp(prefix=f"{name}_scratch_", dir=out))

        def new_list(example, what):
            return frames_like(example, scratch / f"{what}.zarr")

        frames = LazyFrames(len(found), lambda k: read_labels(found[k][1])[0])
    else:
        frames = [read_labels(f)[0] for _, f in found]
    numbers = [t for t, _ in found]
    times_csv = p.prefix.with_name(p.prefix.name + "_times.csv")
    if times_csv.exists():
        tt = pd.read_csv(times_csv).set_index("t").time_s
        times = np.array([tt[t] for t in numbers], float)
    else:
        times = np.array(numbers, float)
        print(f"no {times_csv.name}: times are the time-point numbers")
    spacing = np.asarray(spacing, float)

    overviews = [Path(str(f).replace("_cell_labels.tif", "_overview.tif")) for _, f in found]
    images = None
    if all(o.exists() for o in overviews):
        if p.chunked:
            images = LazyFrames(len(overviews), lambda k: membrane_image(overviews[k], p.membrane))
        else:
            images = [membrane_image(o, p.membrane) for o in overviews]
    elif p.propagate:
        raise SystemExit("--propagate needs the <name>_tNN_overview.tif files from segment_3d.py")
    bleach = fits = factors = None
    if images is not None:
        # Photobleaching check on the raw channels, inside the segmented tissue.
        import bleaching

        names = raw_channels(overviews[0])[0]
        if p.chunked:
            channels = LazyFrames(len(overviews), lambda k: raw_channels(overviews[k])[1])
            masks = LazyFrames(len(frames), lambda k: frames[k] > 0)
        else:
            channels = [raw_channels(o)[1] for o in overviews]
            masks = [f > 0 for f in frames]
        bleach = bleaching.measure(channels, masks, times, names)
        fits, factors = bleaching.corrections(bleach)
    if p.no_drift:
        shifts = [np.zeros(3)] * len(frames)
    else:
        shifts = drifts(images if images is not None else frames, spacing)
        print(f"drift from the {'membrane images' if images is not None else 'cell masks'}")
    transforms, alignment = None, None
    if p.align or p.reference:
        frames, images, transforms, alignment = align(frames, spacing, shifts, images, p.reference, p.keep,
                                                      p.min_iou, p.min_inside, new_list=new_list)
        shifts = [np.zeros(3)] * len(frames)
        how = f"on {len(p.reference)} reference cells" if p.reference else \
            f"on the {p.keep:.0%} of cells that fit best"
        print(f"aligned every time point onto the first {how}")
    separate = frames
    if p.propagate:
        print(f"carrying cells forward (cores {p.core} µm inside)")
        frames = propagate(frames, images, spacing, shifts, core_um=p.core, new_list=new_list)

    tracks, events, drift, (steps, shifts) = track(frames, spacing, times, p.min_iou, p.min_inside, shifts)
    tracks["t"] = tracks.t.map(dict(enumerate(numbers)))
    events["t"] = events.t.map(dict(enumerate(numbers)))
    drift["t"] = numbers
    for k, (t, f) in enumerate(found):
        cells_csv = Path(str(f).replace("_cell_labels.tif", "_cells.csv"))
        if cells_csv.exists():
            # Class of the cell in that time point's own segmentation that overlaps most.
            cls = pd.read_csv(cells_csv).set_index("cell_id")["class"]
            inter, _, _ = overlaps(frames[k], separate[k])
            best = pd.Series(inter[:, 1:].argmax(axis=1) + 1).map(cls)
            m = tracks.t == t
            tracks.loc[m, "class"] = tracks.loc[m, "cell_id"].map(best).to_numpy()
    if bleach is not None:
        # Each cell's mean intensity per channel, as measured and corrected for bleaching.
        from registration import resample

        parts = []
        for k, t in enumerate(numbers):
            chans = channels[k]
            if transforms is not None:
                chans = [resample(c, spacing, *transforms[k], order=1) for c in chans]
            parts.append(bleaching.cell_means(frames[k], chans, names, bleach, factors, k).assign(t=t))
        tracks = tracks.merge(pd.concat(parts), on=["t", "cell_id"], how="left")
    if transforms is not None:
        # Positions above are in the first time point's frame; report the measured ones too.
        for k, t in enumerate(numbers):
            m = tracks.t == t
            aligned = tracks.loc[m, ["z_um", "y_um", "x_um"]].to_numpy()
            r, tt = transforms[k]
            tracks.loc[m, ["z_um", "y_um", "x_um"]] = (aligned - tt) @ r  # r^T (x - t), row-wise
    summary = summarize(tracks)

    tracks.round(3).to_csv(out / f"{name}_tracks.csv", index=False)
    summary.to_csv(out / f"{name}_track_summary.csv", index=False)
    events.to_csv(out / f"{name}_events.csv", index=False)
    if bleach is not None:
        bleach["t"] = bleach.t.map(dict(enumerate(numbers)))
        bleach.merge(fits, on="channel").round(5).to_csv(out / f"{name}_bleaching.csv", index=False)
        bleaching.plot(bleach, fits, out / f"{name}_bleaching.png")
    if alignment is not None:
        alignment["t"] = alignment.t.map(dict(enumerate(numbers)))
        alignment.round(4).to_csv(out / f"{name}_alignment.csv", index=False)
    else:
        drift.round(4).to_csv(out / f"{name}_drift.csv", index=False)

    import tifffile

    def painted(k):
        g = tracks[tracks.t == numbers[k]]
        lab = frames[k]
        lut = np.zeros(int(lab.max()) + 1, np.uint16)
        lut[g.cell_id.to_numpy()] = g.track.to_numpy()
        return lut[lab]

    res = (1 / spacing[2], 1 / spacing[1])
    for k, t in enumerate(numbers):
        # One 3D file per time point, for 3d-cell-segmentation's mesh_3d.py and Blender renders.
        tifffile.imwrite(out / f"{name}_t{t:02d}_tracks.tif", painted(k), imagej=True, compression="zlib",
                         resolution=res, metadata=dict(spacing=spacing[0], unit="um", axes="ZYX"))
    if p.chunked:
        # The whole time-lapse of track ids as OME-Zarr, written one time point at a time.
        import shutil

        from zarr_io import write_ome_zarr

        write_ome_zarr(out / f"{name}_tracks.ome.zarr", len(frames), lambda k: painted(k)[None], spacing,
                       times, ["tracks"])
        stack_name = "_tracks.ome.zarr"
    else:
        tifffile.imwrite(out / f"{name}_tracks.tif", np.stack([painted(k) for k in range(len(frames))]),
                         imagej=True, compression="zlib", resolution=res,
                         metadata=dict(spacing=spacing[0], unit="um", axes="TZYX"))
        stack_name = "_tracks.tif"
    plot(frames, tracks.assign(t=tracks.t.map({t: k for k, t in enumerate(numbers)})), spacing,
         out / f"{name}_tracks.png", z=p.plot_z, images=images)

    full = summary[summary.time_points == len(frames)]
    print(f"{len(frames)} time points, {tracks.groupby('t').size().tolist()} cells")
    for k in range(1, len(frames)):
        s = steps[k - 1]
        if alignment is not None:
            a = alignment.iloc[k - 1]
            moved = f"turned {a.rotation_deg:.2f}° (fit on {a.cells_fitted} cells, RMS {a.rms_residual_um:.2f} µm)"
        else:
            moved = f"drift {np.round(drift.iloc[k, 2:5].to_numpy(float), 2)} µm"
        print(f"  t{numbers[k - 1]} -> t{numbers[k]}: {moved}, "
              f"{len(s['links'])} links (median IoU {np.median([v for *_, v in s['links']]):.2f}), "
              f"{len(s['splits'])} splits, {len(s['merges'])} merges, {len(s['starts'])} starts, "
              f"{len(s['ends'])} ends")
    print(f"  {len(full)} tracks span all time points; median speed "
          f"{full.mean_speed_um_per_min.median():.2f} µm/min, median volume change "
          f"{full.volume_change_pct.median():+.1f} %")
    if bleach is not None:
        last = bleach[bleach.t == numbers[-1]].set_index("channel")
        for _, f in fits.iterrows():
            fade = f"{100 * f.loss_per_step:.1f} % per step" if np.isfinite(f.tau_s) else "no fading"
            print(f"  bleaching, {f.channel}: signal {100 * f.total_change:+.1f} % over the time-lapse ({fade}); "
                  f"a threshold fixed at the first time point keeps "
                  f"{100 * last.loc[f.channel, 'tissue_above_fixed_threshold']:.1f} % of the tissue at the last, "
                  f"its own threshold {100 * last.loc[f.channel, 'tissue_above_own_threshold']:.1f} %")
    if len(frames) > 2:
        n = skip_check(frames, steps, shifts, p.min_iou, p.min_inside)
        print(f"  skip check, direct t -> t+2 links vs the two-step chain: {n['agree']} agree, "
              f"{n['differ']} differ, {n['unlinked']} without a direct link")
    if scratch is not None:
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"-> {out / name}_tracks.csv, _track_summary.csv, _events.csv, "
          f"{'_alignment.csv' if alignment is not None else '_drift.csv'}, {stack_name}, "
          f"_tNN_tracks.tif, _tracks.png")


if __name__ == "__main__":
    main()
