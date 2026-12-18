"""Peak memory of a long time-lapse held in memory vs read in chunks from OME-Zarr.

Builds a long time-lapse from a short one (time points repeated in turn, each
shifted by a few voxels more than the last, like a drifting sample) and runs
the image-wide steps of the tracking on it, the ones that need every voxel of
every time point: per channel and time point the Otsu threshold and the
foreground level (as in the photobleaching check), and the drift between
consecutive time points (cross-correlation of the membrane channel).

- in memory: every time point read into one float32 array first, then
  processed (run for a few lengths and extrapolated: the full length does not
  fit in this machine's memory).
- chunked: the OME-Zarr store opened lazily with Dask, two time points (or
  pairs) processed at a time.

Each run is its own process, and its peak memory is the process's peak
resident set size.

    python zarr_io.py timelapse.czi timelapse.ome.zarr
    python benchmarks/memory.py timelapse.ome.zarr --times 70   # writes benchmarks/results/memory.csv
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build(source, out, n):
    """`n` time points made from the source's, each shifted (y, x) by one more voxel than the last."""
    import zarr_io as Z

    arr, spacing, times, names = Z.open_ome_zarr(source)
    src = [arr[t].compute() for t in range(arr.shape[0])]
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0

    def frame(t):
        return np.roll(src[t % len(src)], (t, t), axis=(2, 3))

    Z.write_ome_zarr(out, n, frame, spacing, np.arange(n) * dt, names)


def stats(vol):
    """Otsu threshold and foreground level of each channel of one time point (c, z, y, x)."""
    from skimage.filters import threshold_otsu

    out = []
    for c in vol.astype(np.float32):
        thr = float(threshold_otsu(c[::2, ::4, ::4]))
        out.append((thr, float(c[c > thr].mean())))
    return out


def drift(a, b, spacing):
    import track_3d as T

    return T.estimate_drift(a[0].astype(np.float32), b[0].astype(np.float32), spacing).tolist()


def run(mode, store, n):
    """One measurement, in this process: returns a dict of results, time and peak memory."""
    import zarr_io as Z

    arr, spacing, _, _ = Z.open_ome_zarr(store)
    arr = arr[:n]
    t0 = time.time()
    if mode == "memory":
        full = np.stack([arr[t].compute().astype(np.float32) for t in range(n)])  # t, c, z, y, x
        s = [stats(full[t]) for t in range(n)]
        d = [drift(full[t - 1], full[t], spacing) for t in range(1, n)]
    else:
        s = Z.per_frame(stats, arr, workers=2)
        d = Z.per_step(lambda a, b: drift(a, b, spacing), arr, workers=2)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # kB -> GB
    return dict(mode=mode, time_points=n, seconds=round(time.time() - t0, 1), peak_gb=round(peak, 2),
                data_gb=round(arr.nbytes / 1e9, 2), stats=s, drift=d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="a short time-lapse as OME-Zarr (from zarr_io.py)")
    ap.add_argument("--times", type=int, default=70, help="length of the long time-lapse")
    ap.add_argument("--memory-times", type=int, nargs="+", default=[4, 8, 12],
                    help="lengths run fully in memory")
    ap.add_argument("--work", type=Path, default=Path("bench_long.ome.zarr"), help="where to write the long one")
    ap.add_argument("--child", nargs=3, metavar=("MODE", "STORE", "N"), help=argparse.SUPPRESS)
    p = ap.parse_args()
    if p.child:
        mode, store, n = p.child
        print(json.dumps(run(mode, store, int(n))))
        return

    import pandas as pd

    if not p.work.exists():
        t0 = time.time()
        build(p.source, p.work, p.times)
        print(f"wrote {p.times} time points to {p.work} in {time.time() - t0:.0f} s")
    runs = [("memory", n) for n in p.memory_times] + [("chunked", p.memory_times[-1]), ("chunked", p.times)]
    results = []
    for mode, n in runs:
        out = subprocess.run([sys.executable, __file__, str(p.source), "--child", mode, str(p.work), str(n)],
                             check=True, capture_output=True, text=True).stdout
        r = json.loads(out.strip().splitlines()[-1])
        results.append(r)
        print(f"{mode:8s} {n:3d} time points: {r['seconds']:6.1f} s, peak {r['peak_gb']:5.2f} GB "
              f"(data {r['data_gb']:.2f} GB as uint16)")
    # Same numbers both ways, on the length run both ways.
    a = next(r for r in results if r["mode"] == "memory" and r["time_points"] == p.memory_times[-1])
    b = next(r for r in results if r["mode"] == "chunked" and r["time_points"] == p.memory_times[-1])
    same = np.allclose(np.array(a["stats"]), np.array(b["stats"])) and np.allclose(a["drift"], b["drift"])
    mem = [r for r in results if r["mode"] == "memory"]
    slope, icpt = np.polyfit([r["time_points"] for r in mem], [r["peak_gb"] for r in mem], 1)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("stats", "drift")} for r in results])
    df.loc[len(df)] = dict(mode="memory (extrapolated)", time_points=p.times, seconds=np.nan,
                           peak_gb=round(icpt + slope * p.times, 1), data_gb=np.nan)
    out = ROOT / "benchmarks" / "results" / "memory.csv"
    df.to_csv(out, index=False)
    print(f"in memory: {slope:.2f} GB per time point -> about {icpt + slope * p.times:.0f} GB for {p.times}; "
          f"chunked and in-memory results identical: {same}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
