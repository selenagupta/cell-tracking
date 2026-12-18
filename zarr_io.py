"""Chunked storage for long time-lapses: OME-Zarr on disk, one time point in memory at a time.

A 3D time-lapse is too big to hold in memory once it is long: 70 time points of
2 × 157 × 488 × 488 voxels are 10.5 GB as 16-bit, and 21 GB once converted to
32-bit floats for processing. This module keeps it on disk and hands out one
time point at a time:

- `convert`: Zeiss .czi to OME-Zarr (NGFF 0.4: axes t, c, z, y, x with the
  voxel size and time step, channel names and colors), written one time point
  at a time, in chunks of 1 × 1 × 32 × 256 × 256 voxels compressed with Blosc
  (zstd). OME-Zarr readers open it (checked with ome-zarr-py, the reader
  napari uses).
  Label volumes from 3d-cell-segmentation can be added as an NGFF label image.
- `open_ome_zarr`: the store as a Dask array, so nothing is read until a time
  point is used.
- `per_frame`: run a function on every time point with Dask, a few time points
  at a time, so memory stays at a few time points whatever the length.
- `LazyFrames` and `ZarrFrames`: a list of volumes that reads each from disk
  when it is used and keeps only the last few in memory, or that is written to
  a zarr array one volume at a time (`track_3d.py --chunked` uses them).

    python zarr_io.py timelapse.czi timelapse.ome.zarr
    python zarr_io.py timelapse.czi timelapse.ome.zarr --labels results/timelapse   # + <name>_tNN_cell_labels.tif
"""

import argparse
import re
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path

import numpy as np

CHUNK_ZYX = (32, 256, 256)


def blosc():
    from numcodecs import Blosc

    return Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)


# ------------------------------------------------------------------ lazy lists


class LazyFrames:
    """A time-lapse's volumes as a list: each is read by `load(t)` when used, and only the last `cache` are kept."""

    def __init__(self, n, load, cache=3):
        self.n, self.load, self.cache = n, load, cache
        self._mem = OrderedDict()

    def __len__(self):
        return self.n

    def _keep(self, t, vol):
        self._mem[t] = vol
        self._mem.move_to_end(t)
        while len(self._mem) > self.cache:
            self._mem.popitem(last=False)

    def __getitem__(self, t):
        if isinstance(t, slice):
            return [self[k] for k in range(*t.indices(self.n))]
        t = t + self.n if t < 0 else t
        if not 0 <= t < self.n:
            raise IndexError(t)
        if t in self._mem:
            self._mem.move_to_end(t)
            return self._mem[t]
        vol = self.load(t)
        self._keep(t, vol)
        return vol

    def __iter__(self):
        return (self[t] for t in range(self.n))


class ZarrFrames(LazyFrames):
    """A list of equal-sized volumes stored in a zarr array (t, z, y, x), appended one at a time."""

    def __init__(self, path, shape, dtype, cache=3):
        import zarr

        chunks = (1,) + tuple(min(c, s) for c, s in zip(CHUNK_ZYX, shape))
        self.arr = zarr.create_array(store=str(path), shape=(0, *shape), chunks=chunks, dtype=dtype,
                                     zarr_format=2, compressors=blosc(), overwrite=True)
        super().__init__(0, lambda t: self.arr[t], cache)

    def append(self, vol):
        t = self.n
        self.arr.resize((t + 1, *self.arr.shape[1:]))
        self.arr[t] = vol
        self.n = t + 1
        self._keep(t, vol)


def frames_like(example, path=None, cache=3):
    """An empty list for volumes like `example`: in memory, or a ZarrFrames at `path`."""
    if path is None:
        return []
    return ZarrFrames(path, example.shape, example.dtype, cache)


# ------------------------------------------------------------------ OME-Zarr


def ngff_attrs(name, spacing, dt, axes_names="tczyx"):
    units = dict(t="second", z="micrometer", y="micrometer", x="micrometer")
    kinds = dict(t="time", c="channel", z="space", y="space", x="space")
    axes = [dict(name=a, type=kinds[a], **({"unit": units[a]} if a in units else {})) for a in axes_names]
    scale = dict(t=dt, c=1.0, z=spacing[0], y=spacing[1], x=spacing[2])
    return dict(multiscales=[dict(version="0.4", name=name, axes=axes, datasets=[dict(
        path="0", coordinateTransformations=[dict(type="scale", scale=[float(scale[a]) for a in axes_names])])])])


def write_ome_zarr(path, n_times, frame, spacing, times, names, colors=None, labels=None):
    """Write a time-lapse as OME-Zarr, one time point at a time.

    `frame(t)` returns time point t as (c, z, y, x); `labels(t)`, if given, a
    label volume (z, y, x) for the NGFF label image `labels/cells`.
    """
    import zarr

    first = frame(0)
    nc, nz, ny, nx = first.shape
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    root.attrs.update(ngff_attrs(Path(path).name.split(".")[0], spacing, dt))
    root.attrs["omero"] = dict(channels=[dict(label=nm, color=(colors or ["FFFFFF"] * nc)[k], active=True)
                                         for k, nm in enumerate(names)])
    root.attrs["time_s"] = [float(x) for x in times]  # exact acquisition times; NGFF 0.4 has one step only
    chunks = (1, 1) + tuple(min(c, s) for c, s in zip(CHUNK_ZYX, (nz, ny, nx)))
    img = root.create_array("0", shape=(n_times, nc, nz, ny, nx), chunks=chunks, dtype=first.dtype,
                            compressors=blosc())
    lab = None
    if labels is not None:
        group = root.create_group("labels")
        group.attrs["labels"] = ["cells"]
        cells = group.create_group("cells")
        cells.attrs.update(ngff_attrs("cells", spacing, dt))
        cells.attrs["image-label"] = dict(version="0.4", source=dict(image="../../"))
        first_lab = labels(0)
        lab = cells.create_array("0", shape=(n_times, 1, nz, ny, nx), chunks=chunks, dtype=first_lab.dtype,
                                 compressors=blosc())
    for t in range(n_times):
        img[t] = first if t == 0 else frame(t)
        if lab is not None:
            lab[t, 0] = labels(t)
    return root


def open_ome_zarr(path, labels=False):
    """(Dask array t, c, z, y, x; voxel size z, y, x µm; times s; channel names) of an OME-Zarr store.

    With labels=True, the label image `labels/cells` (t, z, y, x) instead of the image.
    """
    import dask.array as da
    import zarr

    root = zarr.open_group(str(path), mode="r")
    attrs = root.attrs.asdict()
    scale = attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
    spacing = tuple(scale[2:])
    n = root["0"].shape[0]
    times = np.asarray(attrs.get("time_s", np.arange(n) * scale[0]), float)
    names = [c["label"] for c in attrs.get("omero", {}).get("channels", [])]
    if labels:
        return da.from_zarr(root["labels/cells/0"])[:, 0], spacing, times, names
    return da.from_zarr(root["0"]), spacing, times, names


def per_frame(fn, arr, workers=2):
    """[fn(time point t) for every t] of a Dask array, `workers` time points at a time (threads)."""
    import dask

    tasks = [dask.delayed(fn)(arr[t]) for t in range(arr.shape[0])]
    return list(dask.compute(*tasks, scheduler="threads", num_workers=workers))


def per_step(fn, arr, workers=2):
    """[fn(time point t - 1, time point t) for t = 1 ...], `workers` pairs at a time."""
    import dask

    tasks = [dask.delayed(fn)(arr[t - 1], arr[t]) for t in range(1, arr.shape[0])]
    return list(dask.compute(*tasks, scheduler="threads", num_workers=workers))


# ------------------------------------------------------------------ CZI


def color_name(hex_color):
    """'magenta', 'green', ... from a channel's display color (#AARRGGBB or #RRGGBB)."""
    h = (hex_color or "").lstrip("#")[-6:]
    if len(h) != 6:
        return None
    r, g, b = (int(h[k:k + 2], 16) for k in (0, 2, 4))
    if r > 128 and b > 128 and g < 128:
        return "magenta"
    names = {(1, 0, 0): "red", (0, 1, 0): "green", (0, 0, 1): "blue", (0, 1, 1): "cyan", (1, 1, 0): "yellow",
             (1, 1, 1): "white"}
    return names.get(tuple(int(v > 128) for v in (r, g, b)))


class CziTimeLapse:
    """A Zeiss .czi time-lapse read one time point at a time (processed images; raw Airyscan detector data skipped)."""

    def __init__(self, path):
        import czifile

        self.path = Path(path)
        self._czi = czifile.CziFile(str(path))
        root = ET.fromstring(self._czi.metadata())
        voxel = {d.get("Id"): float(d.findtext("Value")) * 1e6 for d in root.iter("Distance")
                 if d.get("Id") in ("X", "Y", "Z") and d.findtext("Value")}
        self.spacing = (voxel.get("Z", 1.0), voxel.get("Y", 1.0), voxel.get("X", 1.0))
        display = root.find(".//DisplaySetting/Channels")
        chans = [dict(index=k, type=(ch.findtext(".//ChannelType") or "").strip(),
                      color=(ch.findtext("Color") or "").strip())
                 for k, ch in enumerate(display if display is not None else [])]
        sums = [c for c in chans if c["type"] == "AiryScanSum"]
        self.channels = sums or [c for c in chans if "Raw" not in c["type"]] or chans
        self.names = [color_name(c["color"]) or f"ch{c['index']}" for c in self.channels]
        self.colors = [c["color"].lstrip("#")[-6:].upper() or "FFFFFF" for c in self.channels]
        self.entries = list(self._czi.filtered_subblock_directory)
        starts = [dict(zip(e.dims, e.start)) for e in self.entries]
        self.n_times = 1 + max(s.get("T", 0) for s in starts)
        self.nz = 1 + max(s.get("Z", 0) for s in starts)
        dims = dict(zip(self.entries[0].dims, self.entries[0].shape))
        self.ny, self.nx = dims["Y"], dims["X"]
        self.times = self._time_stamps()

    def _time_stamps(self):
        for att in self._czi.attachments():
            if att.attachment_entry.name == "TimeStamps":
                stamps = np.asarray(att.data(), float).ravel()
                if len(stamps) >= self.n_times:
                    return stamps[: self.n_times] - stamps[0]
        return np.arange(self.n_times, dtype=float)

    def frame(self, t):
        """Time point t as (c, z, y, x)."""
        index = {c["index"]: k for k, c in enumerate(self.channels)}
        out = np.zeros((len(self.channels), self.nz, self.ny, self.nx), self.entries[0].dtype)
        for e in self.entries:
            st = dict(zip(e.dims, e.start))
            if st.get("T", 0) != t or st.get("C", 0) not in index or st.get("H", 0):
                continue
            out[index[st.get("C", 0)], st.get("Z", 0)] = e.asimage(self._czi).asarray().reshape(self.ny, self.nx)
        return out

    def close(self):
        self._czi.close()


def convert(czi_path, out, labels_prefix=None):
    from volumes import read_labels

    movie = CziTimeLapse(czi_path)
    labels = None
    if labels_prefix is not None:
        pat = re.compile(re.escape(labels_prefix.name) + r"_t(\d+)_cell_labels\.tif$")
        files = {int(m.group(1)): f for f in labels_prefix.parent.iterdir() if (m := pat.match(f.name))}
        if len(files) != movie.n_times:
            raise SystemExit(f"found {len(files)} label volumes for {movie.n_times} time points")
        labels = lambda t: read_labels(files[t])[0]  # noqa: E731
    write_ome_zarr(out, movie.n_times, movie.frame, movie.spacing, movie.times, movie.names, movie.colors, labels)
    movie.close()
    return movie


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("czi", type=Path, help="Zeiss .czi time-lapse")
    ap.add_argument("out", type=Path, help="output .ome.zarr folder")
    ap.add_argument("--labels", type=Path, metavar="PREFIX",
                    help="results/<name>: add <name>_tNN_cell_labels.tif from segment_3d.py --time as labels/cells")
    p = ap.parse_args()
    movie = convert(p.czi, p.out, p.labels)
    print(f"{movie.n_times} time points × {len(movie.names)} channels ({', '.join(movie.names)}) × "
          f"{movie.nz} × {movie.ny} × {movie.nx}, voxel {np.round(movie.spacing, 4).tolist()} µm -> {p.out}")


if __name__ == "__main__":
    main()
