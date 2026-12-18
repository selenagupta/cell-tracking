"""Photobleaching check: does a channel fade over the time-lapse, and would a fixed threshold lose cells?

Repeated imaging fades the fluorescent signal. Two things are measured for
every channel and time point, from the raw channels in `<name>_tNN_overview.tif`
and the segmented tissue (all cells):

- **Brightness.** The signal is the mean intensity inside the tissue minus the
  background (the mean outside it). An exponential decay
  I(t) = I0 exp(-t / tau) is fitted to it by least squares on log I, giving the
  loss per step and a correction factor exp(t / tau) per time point that puts
  every time point on the first one's brightness. A channel that does not
  fade gets factor 1.
- **Thresholds.** The share of the tissue above an intensity threshold, for a
  threshold fixed at the first time point (its Otsu threshold) and for each
  time point's own Otsu threshold (adaptive). Where a channel fades, the fixed
  threshold keeps less and less of the tissue, which is how bleaching makes a
  segmentation lose cells; an adaptive threshold follows the fading.

Per-cell mean intensities are reported as measured, and as signal: minus
that time point's background and times its correction factor, so a cell's
signal can be compared across time points.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters


def otsu(vol):
    """Otsu threshold on every 2nd z plane and every 4th row and column (the full stack gives the same)."""
    return float(filters.threshold_otsu(vol[::2, ::4, ::4]))


def measure(channels, masks, times, names):
    """Brightness and threshold check for every channel and time point.

    `channels[t][c]` is the raw image of channel c at time point t (z, y, x)
    and `masks[t]` the tissue mask. Returns one row per (time point, channel).
    """
    rows = []
    first = {}
    for t, (chans, mask) in enumerate(zip(channels, masks)):
        for c, (img, name) in enumerate(zip(chans, names)):
            inside = float(img[mask].mean())
            background = float(img[~mask].mean())
            thr = otsu(img)
            first.setdefault(c, thr)
            tissue = img[mask]
            rows.append(dict(t=t, time_s=float(times[t]), channel=name, tissue_mean=inside,
                             background_mean=background, signal=inside - background,
                             foreground_level=float(img[img > thr].mean()),
                             otsu_threshold=thr,
                             tissue_above_fixed_threshold=float((tissue > first[c]).mean()),
                             tissue_above_own_threshold=float((tissue > thr).mean())))
    return pd.DataFrame(rows)


def fit_decay(times, signal):
    """Exponential decay fitted to the signal: (I0, tau in s, loss per step, RMS log residual).

    tau is inf, and the loss 0, if the signal does not fall.
    """
    times, signal = np.asarray(times, float), np.asarray(signal, float)
    if len(times) < 2 or (signal <= 0).any():
        return float(signal[0]), np.inf, 0.0, np.nan
    slope, intercept = np.polyfit(times, np.log(signal), 1)
    resid = np.log(signal) - (intercept + slope * times)
    rms = float(np.sqrt(np.mean(resid ** 2)))
    if slope >= 0:
        return float(np.exp(intercept)), np.inf, 0.0, rms
    step = float(np.median(np.diff(times)))
    return float(np.exp(intercept)), float(-1 / slope), float(1 - np.exp(slope * step)), rms


def corrections(table):
    """Fitted decay per channel and the correction factor per (channel, time point)."""
    fits, factors = [], {}
    for name, g in table.groupby("channel", sort=False):
        g = g.sort_values("t")
        i0, tau, loss, rms = fit_decay(g.time_s, g.signal)
        fits.append(dict(channel=name, i0=i0, tau_s=tau, loss_per_step=loss, rms_log_residual=rms,
                         total_change=float(g.signal.iloc[-1] / g.signal.iloc[0] - 1)))
        factors[name] = dict(zip(g.t, np.exp(g.time_s.to_numpy() / tau)))
    return pd.DataFrame(fits), factors


def cell_means(labels, chans, names, table, factors, t):
    """Mean intensity of every cell in each channel, and its bleach-corrected signal.

    The signal is the mean minus time point t's background (`table`, from
    measure()), times the correction factor: the camera offset does not fade,
    so it must not be scaled with the fluorescence.
    """
    ids = np.flatnonzero(np.bincount(labels.ravel())[1:]) + 1
    out = pd.DataFrame(dict(cell_id=ids))
    bg = table[table.t == t].set_index("channel").background_mean
    for img, name in zip(chans, names):
        m = np.asarray(ndi.mean(img, labels, ids))
        out[f"{name}_mean"] = m
        out[f"{name}_signal_corrected"] = (m - bg[name]) * factors[name][t]
    return out


def plot(table, fits, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    colors = {"magenta": "#c2187a", "green": "#2e8b57"}
    for name, g in table.groupby("channel", sort=False):
        col = colors.get(name)
        minutes = g.time_s / 60
        rel = g.signal / g.signal.iloc[0]
        a1.plot(minutes, rel, "o", color=col, label=name)
        f = fits.set_index("channel").loc[name]
        tt = np.linspace(g.time_s.min(), g.time_s.max(), 50)
        if np.isfinite(f.tau_s):
            a1.plot(tt / 60, f.i0 * np.exp(-tt / f.tau_s) / g.signal.iloc[0], "-", color=col, lw=1,
                    label=f"{name} fit: {100 * f.loss_per_step:.1f} % per step")
        a2.plot(minutes, g.tissue_above_fixed_threshold, "o--", color=col, label=f"{name}, first time point's threshold")
        a2.plot(minutes, g.tissue_above_own_threshold, "o-", color=col, label=f"{name}, each time point's own")
    a1.set(xlabel="time (min)", ylabel="signal / first time point", title="Brightness inside the tissue")
    a2.set(xlabel="time (min)", ylabel="share of tissue above threshold", title="Fixed vs adaptive threshold")
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)
