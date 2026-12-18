"""Synthetic spots with known motion, for tests and benchmarks."""

import numpy as np


def diffusing_spots(n=40, frames=20, d=0.005, dt=30.0, drift=(0.0, 0.1, 0.5), miss=0.1,
                    box=(8.7, 26.9, 26.9), seed=0):
    """Spots moving at random (diffusion coefficient d, µm²/s) on top of a steady drift (µm per step).

    Each spot is missed at a time point with probability `miss` (it blinked or
    left the focal plane). Returns (trajectories, frames × n × 3 µm, z y x;
    seen, frames × n booleans).
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform([1, 2, 2], np.array(box) - [1, 2, 2], (n, 3))
    traj = [pos.copy()]
    for _ in range(1, frames):
        pos = pos + rng.normal(0, np.sqrt(2 * d * dt), pos.shape) + drift
        traj.append(pos.copy())
    return np.array(traj), rng.random((frames, n)) > miss


def observed(traj, seen):
    """Per time point: the seen spots' positions and which true spot each one is."""
    ids = [np.flatnonzero(s) for s in seen]
    return [traj[t, i] for t, i in enumerate(ids)], ids


def link_scores(tracks, ids, seen, max_gap):
    """(share of true links found, number of wrong links) for tracks of (t, index) lists.

    A true link joins two successive sightings of one spot that are at most
    max_gap + 1 time points apart.
    """
    true = set()
    for p in range(seen.shape[1]):
        ts = np.flatnonzero(seen[:, p])
        true |= {(p, a, b) for a, b in zip(ts[:-1], ts[1:]) if b - a <= max_gap + 1}
    found, wrong = set(), 0
    for tr in tracks:
        for (ta, ka), (tb, kb) in zip(tr[:-1], tr[1:]):
            pa, pb = ids[ta][ka], ids[tb][kb]
            if pa == pb:
                found.add((pa, ta, tb))
            else:
                wrong += 1
    return len(found & true) / max(len(true), 1), wrong


def render_spots(pos, shape, spacing, sigma=(0.3, 0.12, 0.12), amp=400.0, background=100.0, seed=0):
    """Image (z, y, x) of Gaussian spots at `pos` (µm) on a background, with Poisson noise."""
    rng = np.random.default_rng(seed)
    zyx = np.indices(shape).reshape(3, -1).T * np.asarray(spacing)
    img = np.full(len(zyx), background, np.float64)
    sigma = np.asarray(sigma)
    for p in pos:
        near = np.flatnonzero(np.all(np.abs(zyx - p) < 4 * sigma, axis=1))
        img[near] += amp * np.exp(-0.5 * (((zyx[near] - p) / sigma) ** 2).sum(1))
    return rng.poisson(img.reshape(shape)).astype(np.float32)
