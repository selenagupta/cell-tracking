"""Reading label volumes and building the membrane image, as in 3d-cell-segmentation.

The functions match `segment_3d.py` and `mesh_3d.py` of
https://github.com/selenagupta/3d-cell-segmentation, which writes the label
volumes this repository tracks, so a cell carried forward is cut on the same
membrane image the segmentation used.
"""

import numpy as np
import tifffile
from skimage import filters


def read_labels(path):
    """Label volume (z, y, x) and voxel size (z, y, x) in µm from an ImageJ TIFF."""
    with tifffile.TiffFile(path) as tif:
        labels = tif.asarray()
        ij = tif.imagej_metadata or {}
        xres = tif.pages[0].tags["XResolution"].value
    dx = xres[1] / xres[0]
    return labels, (float(ij.get("spacing", dx)), dx, dx)


def smooth(img, spacing, sigma_um):
    """Gaussian smoothing with sigma in µm."""
    return filters.gaussian(img.astype(np.float32), tuple(sigma_um / s for s in spacing), preserve_range=True)


def foreground_level(sm):
    """Mean intensity of the voxels above Otsu: a robust 'how bright is signal'."""
    return float(sm[sm > filters.threshold_otsu(sm)].mean())


def membrane_contrast(img, spacing, smooth_um=0.4, local_window_um=4.0, noise_floor=0.3):
    """Smoothed signal divided by its local mean, which evens out depth loss."""
    sm = smooth(img, spacing, smooth_um)
    local = smooth(sm, spacing, local_window_um)
    return (sm / (local + noise_floor)).astype(np.float32)
