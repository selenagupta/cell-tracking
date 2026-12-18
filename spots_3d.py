"""Track small bright spots (e.g. small proteins) through a 3D time-lapse, with gap closing.

The spots of each time point come from `segment_3d.py --time all --spots <color>`
in https://github.com/selenagupta/3d-cell-segmentation
(`<name>_tNN_<color>_spots.csv`), or from `detect()` here. They are linked as in
the LAP framework of Jaqaman et al. (2008), the one TrackMate uses:

1. **Frame to frame.** Spots of time t and t + 1 are matched by one linear
   assignment (Hungarian algorithm) on squared distance, after removing the
   sample's motion. Every spot can also end its track, and every new spot start
   one, at the cost of a link of `--max-step` µm; links longer than that are not
   allowed. The motion of the sample is taken from track_3d.py
   (`_drift.csv` or `_alignment.csv`, via `--frame`), or else estimated from the
   spots: link once, take the median displacement of the links, remove it and
   link again.
2. **Gap closing.** A spot can vanish for a time point or two (it blinks, or
   leaves the focal plane). A track that ends at t is joined to one that starts
   at t + 1 + g (g = 1 … `--max-gap` missed time points) by a second
   assignment over all track ends and starts. A spot moving at random spreads
   with the square root of time, so the allowed distance grows as
   max_step × sqrt(g + 1), and the cost is the squared distance per step.

Writes `<name>_spot_tracks.csv` (one row per spot per time point: track,
position as measured and with the sample's motion removed, and whether the
link to it closed a gap) and `<name>_spot_track_summary.csv` (one row per
track: span, gaps, path length, mean speed, and for tracks with at least
`--msd-points` positions the diffusion coefficient from the mean squared
displacement, MSD(τ) = 6 D τ in 3D).

    python spots_3d.py results/timelapse --color green
    python spots_3d.py results/timelapse --color green --frame results/timelapse_alignment.csv --max-step 1.5
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

AXES = ["z_um", "y_um", "x_um"]


def detect(img, spacing, sigma_um=0.15, k=6.0, min_separation_um=0.5):
    """Spot centers (z, y, x µm) by difference of Gaussians, above median + k × MAD.

    Each spot is a local maximum of the band-passed image, refined to sub-voxel
    by the intensity-weighted center of its 3 × 3 × 3 neighbourhood.
    """
    s = np.asarray(spacing, float)
    img = img.astype(np.float32)
    dog = ndi.gaussian_filter(img, sigma_um / s) - ndi.gaussian_filter(img, 1.6 * sigma_um / s)
    med = np.median(dog)
    mad = np.median(np.abs(dog - med)) * 1.4826
    size = np.maximum(3, 2 * np.round(min_separation_um / s).astype(int) + 1)
    peaks = (dog == ndi.maximum_filter(dog, size=tuple(size))) & (dog > med + k * mad)
    idx = np.argwhere(peaks)
    out = []
    for z, y, x in idx:
        sl = tuple(slice(max(c - 1, 0), c + 2) for c in (z, y, x))
        w = np.clip(dog[sl], 0, None)
        grid = np.indices(w.shape).reshape(3, -1).T + [max(c - 1, 0) for c in (z, y, x)]
        out.append((w.ravel() @ grid) / w.sum() * s)
    return np.array(out).reshape(-1, 3)


def lap(cost, max_cost):
    """Linear assignment with the option to leave rows and columns unmatched.

    `cost` (n × m) holds the cost of each match, inf where not allowed; leaving
    a row or a column unmatched costs `max_cost` each (Jaqaman et al. 2008:
    the cost matrix is padded with "end" and "start" blocks). Returns the
    matched (row, column) pairs.
    """
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    big = np.full((n + m, m + n), np.inf)
    big[:n, :m] = cost
    big[:n, m:][np.diag_indices(n)] = max_cost  # row i ends
    big[n:, :m][np.diag_indices(m)] = max_cost  # column j starts
    big[n:, m:] = cost.T  # completes the blocks when i and j are matched
    big[n:, m:][~np.isfinite(cost.T)] = np.inf
    rows, cols = linear_sum_assignment(np.where(np.isfinite(big), big, 1e18))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if r < n and c < m and np.isfinite(cost[r, c])]


def link_frames(a, b, max_step):
    """Frame-to-frame links between positions a (n × 3) and b (m × 3), µm."""
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    cost = np.where(d2 <= max_step ** 2, d2, np.inf)
    return lap(cost, max_step ** 2)


def segments(points, max_step):
    """Tracks from frame-to-frame links alone: lists of (t, spot index)."""
    tracks, owner = [], {}
    for k in range(len(points[0])):
        owner[(0, k)] = len(tracks)
        tracks.append([(0, k)])
    for t in range(len(points) - 1):
        linked = set()
        for i, j in link_frames(points[t], points[t + 1], max_step):
            tid = owner[(t, i)]
            tracks[tid].append((t + 1, j))
            owner[(t + 1, j)] = tid
            linked.add(j)
        for j in range(len(points[t + 1])):
            if j not in linked:
                owner[(t + 1, j)] = len(tracks)
                tracks.append([(t + 1, j)])
    return tracks


def close_gaps(tracks, points, max_step, max_gap):
    """Join track ends to later track starts across up to `max_gap` missed time points."""
    if max_gap < 1:
        return tracks, set()
    ends = [k for k, tr in enumerate(tracks) if tr[-1][0] < len(points) - 1]
    starts = [k for k, tr in enumerate(tracks) if tr[0][0] > 0]
    cost = np.full((len(ends), len(starts)), np.inf)
    for r, e in enumerate(ends):
        te, ie = tracks[e][-1]
        for c, s in enumerate(starts):
            ts, i_s = tracks[s][0]
            dt = ts - te
            if not 2 <= dt <= max_gap + 1:
                continue
            d2 = float(((points[te][ie] - points[ts][i_s]) ** 2).sum())
            if d2 <= max_step ** 2 * dt:
                cost[r, c] = d2 / dt
    joins = {ends[r]: starts[c] for r, c in lap(cost, max_step ** 2)}
    joined = set(joins.values())
    merged, bridged = [], set()
    for k, tr in enumerate(tracks):
        if k in joined:  # appended to the track it continues
            continue
        out = list(tr)
        while k in joins:
            k = joins[k]
            bridged.add(tracks[k][0])
            out.extend(tracks[k])
        merged.append(out)
    return merged, bridged


def track_spots(points, max_step=1.0, max_gap=2):
    """Tracks (lists of (t, spot index)) and the set of (t, index) reached by closing a gap."""
    tracks = segments(points, max_step)
    return close_gaps(tracks, points, max_step, max_gap)


def as_transforms(motion):
    """Per time point (r, t) that moves positions into the first time point's frame: x -> r x + t."""
    return [(np.eye(3), -np.asarray(m, float)) for m in motion]


def drift_from_spots(points, max_step, iters=4):
    """The sample's motion at each time point (µm, the first is zero), from the spots themselves.

    Links are made, their median displacement per step is removed, and the
    spots are linked again: the first links favour short displacements, so
    one pass underestimates the drift.
    """
    motion = np.zeros((len(points), 3))
    for _ in range(iters):
        steps = [np.zeros(3)]
        for t in range(len(points) - 1):
            a, b = points[t] - motion[t], points[t + 1] - motion[t + 1]
            links = link_frames(a, b, max_step)
            d = np.array([b[j] - a[i] for i, j in links]).reshape(-1, 3)
            steps.append(np.median(d, axis=0) if len(d) >= 3 else np.zeros(3))
        motion = motion + np.cumsum(steps, axis=0)
    return motion


def msd_diffusion(pos, times, min_points):
    """Diffusion coefficient (µm²/s) from the slope of MSD over the first lags: MSD = 6 D τ."""
    if len(pos) < min_points:
        return np.nan
    lags, msd = [], []
    for lag in range(1, min(4, len(pos) - 1) + 1):
        d = pos[lag:] - pos[:-lag]
        dt = times[lag:] - times[:-lag]
        lags.append(dt.mean())
        msd.append((d ** 2).sum(1).mean())
    slope = np.polyfit(lags, msd, 1)[0] if len(lags) > 1 else msd[0] / lags[0]
    return float(slope / 6)


def tables(tracks, bridged, spots, times, frames, min_points=5):
    """Per-spot and per-track tables. `frames`: per time point (r, t) into the first one's frame."""
    rows = []
    for tid, tr in enumerate(tracks, start=1):
        for t, k in tr:
            r = spots[t].iloc[k]
            row = dict(t=t, time_s=times[t], track=tid, spot=k, gap_closed=(t, k) in bridged)
            x = r[AXES].to_numpy(float)
            corrected = frames[t][0] @ x + frames[t][1]
            for c, ax in enumerate(AXES):
                row[ax] = r[ax]
                row[ax.replace("_um", "_corrected_um")] = corrected[c]
            if "cell_id" in spots[t]:
                row["cell_id"] = r["cell_id"]
            rows.append(row)
    df = pd.DataFrame(rows)
    cols = [a.replace("_um", "_corrected_um") for a in AXES]
    summary = []
    for tid, g in df.sort_values("t").groupby("track"):
        p = g[cols].to_numpy()
        tt = g.time_s.to_numpy()
        path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        span = tt[-1] - tt[0]
        summary.append(dict(track=tid, first_t=int(g.t.iloc[0]), last_t=int(g.t.iloc[-1]), points=len(g),
                            gaps_closed=int(g.gap_closed.sum()), path_length_um=round(path, 3),
                            mean_speed_um_per_min=round(60 * path / span, 3) if span > 0 else np.nan,
                            diffusion_um2_per_s=msd_diffusion(p, tt, min_points)))
    return df, pd.DataFrame(summary)


def read_frames(path, n):
    """Per time point (r, t) into the first time point's frame, from track_3d.py.

    `_drift.csv` gives the shift that moves each time point into the first
    one's frame (r is the identity); `_alignment.csv` (--align) the rotation
    and translation, x -> r x + t, for every time point after the first.
    """
    df = pd.read_csv(path)
    if "total_z_um" in df:
        return [(np.eye(3), v) for v in df[["total_z_um", "total_y_um", "total_x_um"]].to_numpy()[:n]]
    if "r_zz" in df:
        out = [(np.eye(3), np.zeros(3))]
        for _, row in df.iterrows():
            r = np.array([[row[f"r_{a}{b}"] for b in "zyx"] for a in "zyx"])
            out.append((r, np.array([row[f"t_{a}_um"] for a in "zyx"])))
        return out[:n]
    raise SystemExit(f"{path.name} is neither a _drift.csv nor an _alignment.csv from track_3d.py")


def find_spot_files(prefix, color):
    pat = re.compile(re.escape(prefix.name) + rf"_t(\d+)_{re.escape(color)}_spots\.csv$")
    found = sorted((int(m.group(1)), f) for f in prefix.parent.iterdir() if (m := pat.match(f.name)))
    if len(found) < 2:
        raise SystemExit(f"need at least two {prefix.name}_tNN_{color}_spots.csv files in {prefix.parent}")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", type=Path, help="results/<name>: reads <name>_tNN_<color>_spots.csv")
    ap.add_argument("--color", default="green", help="spot channel name used by segment_3d.py --spots")
    ap.add_argument("--max-step", type=float, default=1.0, help="longest link between time points, µm")
    ap.add_argument("--max-gap", type=int, default=2, help="most time points a spot may be missing")
    ap.add_argument("--frame", type=Path,
                    help="_drift.csv or _alignment.csv from track_3d.py (default: drift from the spots)")
    ap.add_argument("--msd-points", type=int, default=5, help="fewest positions for a diffusion coefficient")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: next to the spots)")
    p = ap.parse_args()

    found = find_spot_files(p.prefix, p.color)
    spots = [pd.read_csv(f) for _, f in found]
    numbers = [t for t, _ in found]
    times_csv = p.prefix.with_name(p.prefix.name + "_times.csv")
    if times_csv.exists():
        tt = pd.read_csv(times_csv).set_index("t").time_s
        times = np.array([tt[t] for t in numbers], float)
    else:
        times = np.array(numbers, float)
    raw = [s[AXES].to_numpy(float) for s in spots]
    frames = read_frames(p.frame, len(raw)) if p.frame else as_transforms(drift_from_spots(raw, p.max_step))
    points = [x @ r.T + t for x, (r, t) in zip(raw, frames)]
    tracks, bridged = track_spots(points, p.max_step, p.max_gap)
    df, summary = tables(tracks, bridged, spots, times, frames, p.msd_points)
    df["t"] = df.t.map(dict(enumerate(numbers)))

    out, name = p.out or p.prefix.parent, p.prefix.name
    out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / f"{name}_spot_tracks.csv", index=False)
    summary.to_csv(out / f"{name}_spot_track_summary.csv", index=False)
    long = summary[summary.points >= p.msd_points]
    print(f"{len(found)} time points, {[len(s) for s in spots]} spots; {len(summary)} tracks, "
          f"{int(summary.gaps_closed.sum())} gaps closed, {len(long)} tracks with ≥ {p.msd_points} positions "
          f"(median D {long.diffusion_um2_per_s.median():.4f} µm²/s)")
    print(f"-> {out / name}_spot_tracks.csv, _spot_track_summary.csv")


if __name__ == "__main__":
    main()
