"""Rigid alignment on reference cells, on synthetic tissues that turn between time points."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import track_3d as T
from registration import fit_rigid, kabsch, resample, rotation_deg

SPACING = np.array([0.29, 0.21, 0.21])  # µm (z, y, x)
SHAPE = (36, 170, 170)
CENTER = np.array(SHAPE) * SPACING / 2
TIMES = np.array([0.0, 60, 120])


def rot(deg, axis=0):
    """Rotation by `deg` about the z (0), y (1) or x (2) axis, in (z, y, x) coordinates."""
    a = np.radians(deg)
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    return r


def sheet_seeds(seed=0):
    """One layer of cells on a jittered hexagonal grid, 4.5 µm apart, in a disc of radius 15.5 µm."""
    pts = [(0.0, 4.5 * (i + 0.5 * (j % 2)), 4.5 * 0.866 * j) for i in range(-5, 6) for j in range(-5, 6)]
    pts = np.array([p for p in pts if p[1] ** 2 + p[2] ** 2 < 15.5 ** 2])
    return CENTER + pts + np.random.default_rng(seed).normal(0, 0.4, pts.shape) * [0, 1, 1]


def sheet(seeds, shift_vox, rng):
    """Voronoi cells of `seeds` inside a flat ellipsoid, moved by whole voxels; ids shuffled."""
    zyx = np.indices(SHAPE).reshape(3, -1).T * SPACING
    inside = np.linalg.norm((zyx - CENTER) / [4.5, 16.5, 16.5], axis=1) < 1
    _, near = cKDTree(seeds).query(zyx[inside])
    order = rng.permutation(len(seeds)) + 1
    labels = np.zeros(len(zyx), np.uint16)
    labels[inside] = order[near]
    return T.shift_labels(labels.reshape(SHAPE), shift_vox), order


def turning_time_lapse(deg_per_step, moving=None, move_um=(0, 0, 0)):
    """Three time points of a sheet turning about z (and shifting); `moving` seeds also migrate."""
    s0 = sheet_seeds()
    rng = np.random.default_rng(1)
    frames, orders = [], []
    for t in range(3):
        s = (s0 - CENTER) @ rot(deg_per_step * t).T + CENTER
        if moving is not None:
            s[moving] += t * np.asarray(move_um, float)
        lab, order = sheet(s, (0, 2 * t, -2 * t), rng)
        frames.append(lab)
        orders.append(order)
    return s0, frames, orders


def followed(tracks, orders, n):
    """How many seeds keep one track through all time points."""
    ok = 0
    for k in range(n):
        ids = [tracks[(tracks.t == t) & (tracks.cell_id == orders[t][k])].track for t in range(len(orders))]
        ok += all(len(i) == 1 for i in ids) and len({i.item() for i in ids}) == 1
    return ok


def test_kabsch_recovers_a_known_transform():
    rng = np.random.default_rng(0)
    p = rng.normal(0, 10, (20, 3))
    r_true = rot(17, 0) @ rot(-8, 1) @ rot(5, 2)
    q = p @ r_true.T + [1.0, -2.0, 3.0]
    r, t = kabsch(p, q)
    assert np.allclose(r, r_true) and np.allclose(t, [1, -2, 3])
    assert rotation_deg(rot(17)) == pytest.approx(17)


def test_trimmed_fit_ignores_cells_that_move_on_their_own():
    rng = np.random.default_rng(1)
    p = rng.normal(0, 10, (30, 3))
    q = p @ rot(6).T + [0.5, 1.0, -1.0]
    q[:10] += rng.normal(0, 3, (10, 3))  # a third of the cells migrate
    r, t, used, res = fit_rigid(p, q)
    assert rotation_deg(r.T @ rot(6)) < 0.01
    assert not set(used) & set(range(10))


def test_resample_turns_a_volume():
    s0 = sheet_seeds()
    rng = np.random.default_rng(2)
    a, _ = sheet(s0, (0, 0, 0), rng)
    turned, _ = sheet((s0 - CENTER) @ rot(10).T + CENTER, (0, 0, 0), np.random.default_rng(2))
    # Turning `a` by 10° about the center gives the sheet built from the turned seeds.
    r = rot(10)
    b = resample(a, SPACING, r, CENTER - r @ CENTER)
    both = (b > 0) & (turned > 0)
    assert (b[both] == turned[both]).mean() > 0.97
    assert b.dtype == a.dtype


def test_alignment_fixes_links_broken_by_a_turn():
    s0, frames, orders = turning_time_lapse(10)
    shifts = T.drifts(frames, SPACING)
    tracks, events, *_ = T.track(frames, SPACING, TIMES, shifts=shifts)
    # With the shift alone, cells far from the center are lost or swapped.
    assert followed(tracks, orders, len(s0)) < len(s0) or len(events) > 0
    aligned, _, transforms, table = T.align(frames, SPACING, shifts)
    tracks, events, *_ = T.track(aligned, SPACING, TIMES, shifts=[np.zeros(3)] * 3)
    assert followed(tracks, orders, len(s0)) == len(s0)
    assert len(events) == 0
    assert np.allclose(table.rotation_deg, 10, atol=0.3)
    assert rotation_deg(transforms[2][0]) == pytest.approx(20, abs=0.5)
    # The table holds each time point's full transform into the first one's frame.
    last = table.iloc[-1]
    r = np.array([[last[f"r_{a}{b}"] for b in "zyx"] for a in "zyx"])
    assert np.allclose(r, transforms[2][0]) and np.allclose([last.t_z_um, last.t_y_um, last.t_x_um], transforms[2][1])


def test_reference_cells_and_a_migrating_group():
    s0 = sheet_seeds()
    group = np.flatnonzero(s0[:, 2] - CENTER[2] > 9)  # cells on one side migrate 1.5 µm per step
    _, frames, orders = turning_time_lapse(8, moving=group, move_um=(0, 0, 1.5))
    shifts = T.drifts(frames, SPACING)
    # Picked automatically, the fit leaves the migrating cells out.
    _, _, _, table = T.align(frames, SPACING, shifts)
    assert np.allclose(table.rotation_deg, 8, atol=0.5)
    used = {int(x) for x in table.cells_used.iloc[0].split()}
    assert not used & set(orders[0][group])
    # Given reference cells: any non-migrating ones in the first time point.
    still = [int(orders[0][k]) for k in range(len(s0)) if k not in set(group)][:8]
    _, _, _, table = T.align(frames, SPACING, shifts, reference=still)
    assert np.allclose(table.rotation_deg, 8, atol=0.5)
    assert (table.cells_fitted == len(still)).all()
