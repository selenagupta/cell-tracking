"""Spot detection and tracking with gap closing, on synthetic spots with known motion."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import spots_3d as S
from synthetic import diffusing_spots, link_scores, observed, render_spots

SPACING = np.array([0.29, 0.21, 0.21])


def test_lap_leaves_far_spots_unlinked():
    a = np.array([[0, 0, 0], [0, 5, 0], [0, 0, 20.0]])
    b = np.array([[0, 0.3, 0], [0, 5.2, 0.1]])
    links = S.link_frames(a, b, max_step=1.0)
    assert sorted(links) == [(0, 0), (1, 1)]


def test_gap_closing_joins_spots_that_blink():
    traj, seen = diffusing_spots(n=40, frames=20, d=0.005, miss=0.1)
    points, ids = observed(traj, seen)
    motion = S.drift_from_spots(points, 3.0)
    pts = [p - m for p, m in zip(points, motion)]
    step = np.sqrt(6 * 0.005 * 30)
    without, _ = S.track_spots(pts, max_step=3 * step, max_gap=0)
    with_gaps, bridged = S.track_spots(pts, max_step=3 * step, max_gap=2)
    assert len(without) > 2 * len(with_gaps)
    assert len(with_gaps) <= 42 and len(bridged) > 20
    found, wrong = link_scores(with_gaps, ids, seen, max_gap=2)
    total = sum(len(t) - 1 for t in with_gaps)
    assert found > 0.95 and wrong / total < 0.03


def test_drift_and_diffusion_are_recovered():
    d, drift = 0.005, np.array([0.0, 0.1, 0.5])
    traj, seen = diffusing_spots(n=60, frames=30, d=d, drift=drift, miss=0.0, seed=2)
    points, ids = observed(traj, seen)
    motion = S.drift_from_spots(points, 3.0)
    true_drift = np.diff(traj, axis=0).mean((0, 1))  # this realization's mean step
    assert np.allclose(np.diff(motion, axis=0).mean(0), true_drift, atol=0.03)
    pts = [p - m for p, m in zip(points, motion)]
    tracks, _ = S.track_spots(pts, max_step=3 * np.sqrt(6 * d * 30), max_gap=0)
    import pandas as pd
    spots = [pd.DataFrame(p, columns=S.AXES) for p in points]
    _, summary = S.tables(tracks, set(), spots, np.arange(30) * 30.0, S.as_transforms(motion))
    long = summary[summary.points >= 20]
    assert long.diffusion_um2_per_s.median() == pytest.approx(d, rel=0.25)


def test_detect_finds_rendered_spots():
    shape = (30, 128, 128)
    rng = np.random.default_rng(0)
    pos = rng.uniform([1, 2, 2], np.array(shape) * SPACING - [1, 2, 2], (40, 3))
    found = S.detect(render_spots(pos, shape, SPACING), SPACING)
    dist, idx = cKDTree(found).query(pos)
    assert (dist < 0.3).all()
    assert len(found) == len(pos)
    assert np.sqrt((dist ** 2).mean()) < 0.06


def test_reads_the_alignment_written_by_track_3d(tmp_path):
    import pandas as pd

    a = np.radians(5)
    r = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    row = {f"r_{p}{q}": r[i, j] for i, p in enumerate("zyx") for j, q in enumerate("zyx")}
    row.update(t=1, t_z_um=0.1, t_y_um=-0.2, t_x_um=0.3)
    path = tmp_path / "x_alignment.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    frames = S.read_frames(path, 2)
    assert np.allclose(frames[0][0], np.eye(3)) and np.allclose(frames[1][0], r)
    assert np.allclose(frames[1][1], [0.1, -0.2, 0.3])
