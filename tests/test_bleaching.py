"""Photobleaching check on a synthetic time-lapse with a known fading rate."""

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

import bleaching as B
from test_track import SHAPE, SPACING, seeds_grid, tissue

TIMES = np.array([0.0, 210.0, 420.0])
TAU = 600.0  # s: the fading channel loses 30 % per step


def time_lapse(seed=0):
    rng = np.random.default_rng(seed)
    labels, _ = tissue(seeds_grid())
    faces = ndi.gaussian_filter(find_boundaries(labels).astype(np.float32), 0.15 / SPACING)
    fluor = 1000 * faces / faces.max() + 100 * (labels > 0)  # bright faces, dimmer insides
    channels = []
    for t in TIMES:
        fading = 20 + fluor * np.exp(-t / TAU) + rng.normal(0, 5, SHAPE)  # 20: camera offset
        steady = 20 + fluor + rng.normal(0, 5, SHAPE)
        channels.append([fading.astype(np.float32), steady.astype(np.float32)])
    return labels, channels


def test_fading_rate_and_correction_are_recovered():
    labels, channels = time_lapse()
    table = B.measure(channels, [labels > 0] * 3, TIMES, ["fading", "steady"])
    fits, factors = B.corrections(table)
    f = fits.set_index("channel")
    assert f.loc["fading", "tau_s"] == pytest.approx(TAU, rel=0.05)
    assert f.loc["fading", "loss_per_step"] == pytest.approx(1 - np.exp(-210 / TAU), abs=0.01)
    assert f.loc["steady", "loss_per_step"] < 0.005
    # Corrected per-cell means of the fading channel match the first time point's.
    means = [B.cell_means(labels, channels[t], ["fading", "steady"], table, factors, t) for t in range(3)]
    ratio = means[2].fading_signal_corrected / means[0].fading_signal_corrected
    assert np.abs(ratio - 1).max() < 0.03
    # As measured, the cells lose the fluorescence but not the camera offset.
    assert (means[2].fading_mean < 0.6 * means[0].fading_mean).all()


def test_fixed_threshold_loses_tissue_where_adaptive_does_not():
    labels, channels = time_lapse(1)
    table = B.measure(channels, [labels > 0] * 3, TIMES, ["fading", "steady"])
    g = table[table.channel == "fading"].set_index("t")
    # With a fixed threshold, the share of tissue kept falls as the channel fades.
    assert g.tissue_above_fixed_threshold[2] < 0.5 * g.tissue_above_fixed_threshold[0]
    assert abs(g.tissue_above_own_threshold[2] - g.tissue_above_own_threshold[0]) < 0.05
    s = table[table.channel == "steady"].set_index("t")
    assert abs(s.tissue_above_fixed_threshold[2] - s.tissue_above_fixed_threshold[0]) < 0.02


def test_brightening_is_not_corrected():
    i0, tau, loss, _ = B.fit_decay(TIMES, [100.0, 104.0, 107.0])
    assert np.isinf(tau) and loss == 0
