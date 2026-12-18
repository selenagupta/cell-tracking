"""Peak memory of track_3d.py on a long time-lapse, with and without --chunked.

Builds a long series from segment_3d.py's outputs for a short time-lapse (its
time points repeated in turn, each shifted by one voxel more than the last in
y and x, like a drifting sample): <name>_tNN_cell_labels.tif,
<name>_tNN_overview.tif and <name>_times.csv. Then runs track_3d.py on the
first N time points, each run in its own process, and records the process's
peak resident set size. Linking only (no --align or --propagate), to keep the
runs short; those add more volumes per time point, which --chunked keeps on disk.

    python benchmarks/memory_tracking.py results/timelapse --work /tmp/long --times 4 12
"""

import argparse
import json
import resource
import runpy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build(prefix, work, n):
    """`n` time points from the ones at `prefix`, written to work/long_tNN_*.tif."""
    import pandas as pd
    import tifffile

    sys.path.insert(0, str(ROOT))
    import track_3d as T

    found = T.find_frames(prefix)
    work.mkdir(parents=True, exist_ok=True)
    times_csv = prefix.with_name(prefix.name + "_times.csv")
    dt = float(np.median(np.diff(pd.read_csv(times_csv).time_s))) if times_csv.exists() else 1.0
    for t in range(n):
        src = found[t % len(found)][1]
        for kind, axes in (("cell_labels", (1, 2)), ("overview", (2, 3))):
            path = Path(str(src).replace("_cell_labels.tif", f"_{kind}.tif"))
            with tifffile.TiffFile(path) as tif:
                vol, meta = tif.asarray(), dict(tif.imagej_metadata or {})
                res = tif.pages[0].tags["XResolution"].value
            meta = {k: v for k, v in meta.items() if k in ("spacing", "unit", "Labels")}
            tifffile.imwrite(work / f"long_t{t:02d}_{kind}.tif", np.roll(vol, (t, t), axis=axes), imagej=True,
                             resolution=(res[0] / res[1],) * 2, metadata=dict(meta, axes="ZCYX" if vol.ndim == 4 else "ZYX"))
    pd.DataFrame(dict(t=range(n), time_s=np.arange(n) * dt)).to_csv(work / "long_times.csv", index=False)


def child(args):
    """Run track_3d.py in this process and print its peak memory as JSON."""
    t0 = time.time()
    sys.argv = [str(ROOT / "track_3d.py"), *args]
    sys.path.insert(0, str(ROOT))
    runpy.run_path(sys.argv[0], run_name="__main__")
    print(json.dumps(dict(seconds=round(time.time() - t0, 1),
                          peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))))


def main():
    if sys.argv[1:2] == ["--child"]:
        return child(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", type=Path, help="results/<name> of a short time-lapse from segment_3d.py --time all")
    ap.add_argument("--work", type=Path, required=True, help="folder for the long series and the runs")
    ap.add_argument("--times", type=int, nargs="+", default=[4, 12], help="lengths to run")
    p = ap.parse_args()

    import pandas as pd

    n_max = max(p.times)
    if not (p.work / f"long_t{n_max - 1:02d}_overview.tif").exists():
        t0 = time.time()
        build(p.prefix, p.work, n_max)
        print(f"wrote {n_max} time points to {p.work} in {time.time() - t0:.0f} s")
    rows = []
    for n in p.times:
        sub = p.work / f"first_{n}"
        sub.mkdir(exist_ok=True)
        for t in range(n):  # the first n time points, by link
            for kind in ("cell_labels", "overview"):
                link = sub / f"long_t{t:02d}_{kind}.tif"
                if not link.exists():
                    link.symlink_to(p.work / f"long_t{t:02d}_{kind}.tif")
        times = pd.read_csv(p.work / "long_times.csv")
        times[times.t < n].to_csv(sub / "long_times.csv", index=False)
        for mode, extra in (("in memory", []), ("chunked", ["--chunked"])):
            out = sub / ("chunked" if extra else "memory")
            res = subprocess.run([sys.executable, __file__, "--child", str(sub / "long"), "-o", str(out), *extra],
                                 check=True, capture_output=True, text=True).stdout
            r = json.loads(res.strip().splitlines()[-1])
            rows.append(dict(mode=mode, time_points=n, **r))
            print(f"{mode:9s} {n:3d} time points: {r['seconds']:6.1f} s, peak {r['peak_gb']:5.2f} GB")
        a = pd.read_csv(sub / "memory" / "long_tracks.csv")
        b = pd.read_csv(sub / "chunked" / "long_tracks.csv")
        same = a.equals(b)
        rows[-1]["same_tracks"] = rows[-2]["same_tracks"] = same
        print(f"  same tracks both ways: {same}")
    out = ROOT / "benchmarks" / "results" / "memory_tracking.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
