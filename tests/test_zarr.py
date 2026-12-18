"""Chunked storage: lazy lists, OME-Zarr round trip, per-frame Dask runs, and track_3d.py --chunked."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import zarr_io as Z
from test_track import SPACING, seeds_grid, tissue

ROOT = Path(__file__).resolve().parents[1]


def test_lazy_frames_keep_only_the_last_few():
    loads = []
    frames = Z.LazyFrames(10, lambda t: loads.append(t) or np.full(3, t), cache=2)
    assert len(frames) == 10 and frames[3][0] == 3 and frames[-1][0] == 9
    frames[3], frames[9], frames[4], frames[3]
    assert loads == [3, 9, 4, 3]  # 3 was dropped when 4 came in
    assert [f[0] for f in frames] == list(range(10))


def test_zarr_frames_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    vols = [rng.integers(0, 50, (5, 40, 300), dtype=np.uint16) for _ in range(4)]
    store = Z.ZarrFrames(tmp_path / "x.zarr", vols[0].shape, vols[0].dtype, cache=1)
    for v in vols:
        store.append(v)
    assert len(store) == 4 and store.arr.chunks == (1, 5, 40, 256)
    assert all(np.array_equal(store[t], vols[t]) for t in range(4))


def test_ome_zarr_round_trip_with_labels(tmp_path):
    rng = np.random.default_rng(1)
    movie = rng.integers(0, 1000, (3, 2, 6, 50, 60), dtype=np.uint16)
    labels = rng.integers(0, 5, (3, 6, 50, 60), dtype=np.uint32)
    times = np.array([0.0, 210.7, 421.5])
    Z.write_ome_zarr(tmp_path / "m.ome.zarr", 3, lambda t: movie[t], (0.29, 0.21, 0.21), times,
                     ["magenta", "green"], ["FF00FF", "00FF00"], labels=lambda t: labels[t])
    arr, spacing, t_s, names = Z.open_ome_zarr(tmp_path / "m.ome.zarr")
    assert np.array_equal(arr.compute(), movie)
    assert spacing == (0.29, 0.21, 0.21) and np.allclose(t_s, times) and names == ["magenta", "green"]
    lab, *_ = Z.open_ome_zarr(tmp_path / "m.ome.zarr", labels=True)
    assert np.array_equal(lab.compute(), labels)
    # Per-frame and per-step runs with Dask give what a plain loop gives.
    assert np.allclose(Z.per_frame(lambda v: float(v.mean()), arr), [movie[t].mean() for t in range(3)])
    assert np.allclose(Z.per_step(lambda a, b: float((b - a.astype(float)).mean()), arr),
                       [(movie[t] - movie[t - 1].astype(float)).mean() for t in (1, 2)])


def test_color_names():
    assert Z.color_name("#FFFF00FF") == "magenta" and Z.color_name("#00FF00") == "green"


def test_chunked_tracking_gives_the_same_tracks(tmp_path):
    rng = np.random.default_rng(3)
    s0 = seeds_grid()
    moves = rng.normal(0, 0.4, s0.shape)
    for t, shift in enumerate([(0, 0, 0), (1, 2, -3), (2, 4, -5)]):
        lab, _ = tissue(s0 + t * moves, shift, rng)
        tifffile.imwrite(tmp_path / f"x_t{t:02d}_cell_labels.tif", lab, imagej=True,
                         resolution=(1 / SPACING[2], 1 / SPACING[1]),
                         metadata=dict(spacing=float(SPACING[0]), unit="um", axes="ZYX"))
    for mode, extra in (("plain", []), ("chunked", ["--chunked"])):
        subprocess.run([sys.executable, str(ROOT / "track_3d.py"), str(tmp_path / "x"), "--align",
                        "--keep", "0.7", "-o", str(tmp_path / mode), *extra], check=True, capture_output=True)
    a = pd.read_csv(tmp_path / "plain" / "x_tracks.csv")
    b = pd.read_csv(tmp_path / "chunked" / "x_tracks.csv")
    pd.testing.assert_frame_equal(a, b)
    painted, *_ = Z.open_ome_zarr(tmp_path / "chunked" / "x_tracks.ome.zarr")
    assert np.array_equal(painted[:, 0].compute(), tifffile.imread(tmp_path / "plain" / "x_tracks.tif"))
    assert not list((tmp_path / "chunked").glob("x_scratch_*"))  # scratch files removed
