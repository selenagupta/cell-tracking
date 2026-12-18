"""Tracking on synthetic time-lapses with known motion."""

import numpy as np
from scipy.spatial import cKDTree

import track_3d as T

SPACING = np.array([0.29, 0.21, 0.21])  # µm (z, y, x)
SHAPE = (40, 90, 90)


def tissue(seeds, shift_vox=(0, 0, 0), rng=None):
    """Cells as the Voronoi regions of `seeds` (µm) inside a ball, the whole moved by `shift_vox`.

    Cell ids are shuffled, so links cannot come from matching ids.
    """
    zyx = np.indices(SHAPE).reshape(3, -1).T * SPACING
    center = np.array(SHAPE) * SPACING / 2
    inside = np.linalg.norm((zyx - center) / [5.0, 8.5, 8.5], axis=1) < 1
    _, near = cKDTree(seeds).query(zyx[inside])
    order = rng.permutation(len(seeds)) + 1 if rng is not None else np.arange(1, len(seeds) + 1)
    labels = np.zeros(len(zyx), np.uint16)
    labels[inside] = order[near]
    labels = labels.reshape(SHAPE)
    return T.shift_labels(labels, shift_vox), order


def seeds_grid():
    center = np.array(SHAPE) * SPACING / 2
    offs = [(dz, dy, dx) for dz in (-2.5, 2.5) for dy in (-5, 0, 5) for dx in (-5, 0, 5)]
    return center + np.array(offs, float)


def test_drift_is_recovered():
    a, _ = tissue(seeds_grid())
    b, _ = tissue(seeds_grid(), shift_vox=(2, -3, 4))
    assert np.allclose(T.estimate_drift(a, b, SPACING), (-2, 3, -4), atol=0.5)


def test_links_follow_cells_through_drift_and_motion():
    rng = np.random.default_rng(3)
    s0 = seeds_grid()
    moves = rng.normal(0, 0.4, s0.shape)  # each cell moves a little (µm)
    frames, orders = [], []
    for t, shift in enumerate([(0, 0, 0), (1, 2, -3), (2, 4, -5)]):
        lab, order = tissue(s0 + t * moves, shift, rng)
        frames.append(lab)
        orders.append(order)
    tracks, events, drift, (steps, shifts) = T.track(frames, SPACING, np.array([0.0, 60, 120]))
    # Every seed k keeps one track through all three time points.
    for k in range(len(s0)):
        ids = [tracks[(tracks.t == t) & (tracks.cell_id == orders[t][k])].track.item() for t in range(3)]
        assert len(set(ids)) == 1
    assert len(events) == 0
    assert np.allclose(drift[["total_z_um", "total_y_um", "total_x_um"]].iloc[2],
                       -np.array([2, 4, -5]) * SPACING, atol=0.15)
    n = T.skip_check(frames, steps, shifts)
    assert n["differ"] == 0 and n["agree"] >= len(s0) - 2


def test_split_and_end_are_reported():
    s0 = seeds_grid()
    a, _ = tissue(s0)
    # One cell divides (a second seed next to it), and one cell's region is lost.
    s1 = np.vstack([s0, s0[4] + [0, 0, 1.5]])
    s1[4] -= [0, 0, 1.5]
    b, _ = tissue(s1)
    b[b == 1] = 0
    r = T.link(a, b)
    assert len(r["links"]) == len(s0) - 1
    assert len(r["splits"]) == 1 and r["splits"][0][0] == 5
    assert r["ends"] == [1]


def test_propagation_undoes_a_merge_in_the_next_time_point():
    from scipy import ndimage as ndi
    from skimage.segmentation import find_boundaries

    rng = np.random.default_rng(5)
    s0 = seeds_grid()
    t0, _ = tissue(s0)
    t1_true, _ = tissue(s0 + rng.normal(0, 0.3, s0.shape))
    # Membrane image of time 1: bright faces between cells and around the ball, plus noise.
    image = ndi.gaussian_filter(find_boundaries(t1_true).astype(np.float32), 0.15 / SPACING)
    image += 0.05 + 0.01 * rng.random(SHAPE)
    # Time 1's own segmentation merged two neighbors.
    t1_bad = t1_true.copy()
    t1_bad[t1_bad == 6] = 5
    out = T.propagate([t0, t1_bad], [None, image], SPACING, [np.zeros(3)] * 2, core_um=0.6, min_volume=5)
    inter, va, vb = T.overlaps(out[1], t1_true)
    ids = np.arange(1, len(s0) + 1)
    iou = inter[ids, ids] / (va[ids] + vb[ids] - inter[ids, ids])
    assert len(np.unique(out[1])) - 1 == len(s0)
    assert iou.min() > 0.8
