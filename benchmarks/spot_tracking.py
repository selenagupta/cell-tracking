"""Accuracy of spots_3d.py on synthetic spots that diffuse, drift and blink.

Spots move at random (diffusion coefficient D) on top of a drift of 0.5 µm
per step, in a 8.7 × 26.9 × 26.9 µm box, imaged every 30 s for 20 time
points; each spot is missed at a time point with probability 0.1. The spots'
positions go straight to the linker (detection is tested separately), the
drift is estimated from the spots, and the links are scored against the truth.

    python benchmarks/spot_tracking.py   # writes benchmarks/results/spot_tracking.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import spots_3d as S  # noqa: E402
from synthetic import diffusing_spots, link_scores, observed  # noqa: E402

DT, FRAMES = 30.0, 20


def main():
    rows = []
    for d in (0.005, 0.01, 0.02):
        step = np.sqrt(6 * d * DT)  # RMS 3D step, µm
        for n in (40, 120):
            for seed in range(5):
                traj, seen = diffusing_spots(n=n, frames=FRAMES, d=d, dt=DT, seed=seed)
                points, ids = observed(traj, seen)
                motion = S.drift_from_spots(points, 3 * step)
                pts = [p - m for p, m in zip(points, motion)]
                spots = [pd.DataFrame(p, columns=S.AXES) for p in points]
                for gap in (0, 2):
                    tracks, bridged = S.track_spots(pts, max_step=3 * step, max_gap=gap)
                    found, wrong = link_scores(tracks, ids, seen, max_gap=2)
                    links = sum(len(t) - 1 for t in tracks)
                    _, summary = S.tables(tracks, bridged, spots, np.arange(FRAMES) * DT, S.as_transforms(motion))
                    long = summary[summary.points >= 10]
                    rows.append(dict(d_um2_per_s=d, rms_step_um=round(step, 2), spots=n,
                                     spacing_um=round((8.7 * 26.9 * 26.9 / n) ** (1 / 3), 1), seed=seed,
                                     max_gap=gap, true_links_found=found, wrong_link_share=wrong / max(links, 1),
                                     tracks_per_spot=len(tracks) / n,
                                     d_estimate_error=long.diffusion_um2_per_s.median() / d - 1))
    df = pd.DataFrame(rows)
    out = ROOT / "benchmarks" / "results" / "spot_tracking.csv"
    df.round(4).to_csv(out, index=False)
    table = df.groupby(["rms_step_um", "spacing_um", "max_gap"])[
        ["true_links_found", "wrong_link_share", "tracks_per_spot", "d_estimate_error"]].mean()
    print(table.round(3).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
