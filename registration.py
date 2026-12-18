"""Rigid alignment of a time-lapse on reference cells, before tracking.

A sample can turn as well as shift between time points. Phase correlation
(track_3d.estimate_drift) only finds the shift, so cells far from the center
of a turn still move between time points and can be linked to a neighbor (an
ID swap). Here the turn is found from cells that hold still relative to the
sample, the way landmarks are used to register images:

1. Cells are linked once with the shift alone, and each linked cell gives a
   pair of centroids (time t + 1, time t).
2. A rotation and translation that maps the centroids of t + 1 onto those of t
   is fitted by least squares (Kabsch: SVD of the centroids' cross-covariance).
   The reference cells are the ones given (`--reference`), or else picked
   automatically by trimmed least squares: refit on the half of the cells that
   fit best, until that half stops changing. Migrating cells, and links made
   wrongly by the turn, fall out of that half.
3. Every time point is resampled into the first one's frame (labels by
   nearest voxel, images linearly), linked again and refitted once, which
   recovers links the first pass lost to the turn.

Distances are in µm throughout, so the anisotropic voxels do not bias the fit.
"""

import numpy as np
from scipy import ndimage as ndi


def kabsch(p, q, w=None):
    """Rotation r and translation t minimizing sum w |r p + t - q|² (points as rows)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    pc, qc = w @ p, w @ q
    h = (p - pc).T @ ((q - qc) * w[:, None])
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, qc - r @ pc


def fit_rigid(p, q, keep=0.5, iters=50):
    """Rigid fit of p onto q on the `keep` share of points that fit best (trimmed least squares).

    Returns (r, t, used, residuals): `used` indexes the points of the final
    fit, `residuals` are every point's distance after the fit.
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = len(p)
    if n < 3:
        raise ValueError("a rigid fit needs at least 3 cells")
    m = max(3, int(np.ceil(keep * n)))
    used = np.arange(n)
    r, t = kabsch(p, q)
    for _ in range(iters):
        res = np.linalg.norm(p @ r.T + t - q, axis=1)
        new = np.sort(np.argsort(res)[:m])
        if len(new) == len(used) and (new == used).all():
            break
        used = new
        r, t = kabsch(p[used], q[used])
    return r, t, used, np.linalg.norm(p @ r.T + t - q, axis=1)


def rotation_deg(r):
    """Angle of a rotation matrix, degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def compose(a, b):
    """The transform `a` after `b`, each (r, t): x -> r_a (r_b x + t_b) + t_a."""
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def resample(vol, spacing, r, t, order=0):
    """`vol` moved by x -> r x + t (µm, z y x) and sampled on its own grid."""
    s = np.asarray(spacing, float)
    # Output voxel o is at x0 = s o; it comes from x = r^T (x0 - t), i.e. voxel x / s.
    matrix = (r.T * s[None, :]) / s[:, None]
    offset = -(r.T @ t) / s
    return ndi.affine_transform(vol, matrix, offset=offset, order=order, mode="constant", cval=0,
                                output=vol.dtype if order == 0 else np.float32)


def matched_centroids(la, lb, links, spacing):
    """Centroids (µm) of linked cells: (cells of lb, matching cells of la), plus the la ids."""
    ia = np.array([i for i, _, _ in links])
    ib = np.array([j for _, j, _ in links])
    ones_a, ones_b = np.ones(la.shape, np.uint8), np.ones(lb.shape, np.uint8)
    ca = np.array(ndi.center_of_mass(ones_a, la, ia)) * spacing
    cb = np.array(ndi.center_of_mass(ones_b, lb, ib)) * spacing
    return cb, ca, ia
