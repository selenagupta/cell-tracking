"""Render tracked cells and their paths in Blender.

The cells of one time point (meshes from 3d-cell-segmentation's mesh_3d.py, run
on `<name>_tNN_tracks.tif`, so each mesh is named by its track id) are drawn
see-through in their track colors, the same colors as `<name>_tracks.png` and
`render_cells.py --color-by-id`. Each track's path through the time points is
drawn as a tube from its centroid, with a sphere at every time point. Cells
move little between time points, so each path is drawn `--scale` times longer
than it is (from the track's first position), like the arrows in
`<name>_tracks.png`. Paths use the positions in the first time point's frame
(drift removed, or aligned with --align), so draw them over the first time
point's cells, or over any time point's cells after --align.

Runs inside Blender or with the `bpy` module (pip install bpy):

    python mesh_3d.py results/timelapse_t00_tracks.tif -o results/meshes_t00   # in 3d-cell-segmentation
    python blender/render_tracks.py results/timelapse_tracks.csv results/meshes_t00/cells.obj \\
        -o results/tracks_render.png

Inside Blender use `blender -b -P blender/render_tracks.py -- <args>`. Add
--blend to also save the scene. 1 Blender unit = 1 µm; z is depth into the stack.
"""

import argparse
import colorsys
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import bmesh  # after bpy: the pip bpy module registers bmesh on import
from mathutils import Matrix, Vector

GRAY = (0.5, 0.5, 0.5, 1.0)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", type=Path, help="<name>_tracks.csv from track_3d.py")
    ap.add_argument("meshes", type=Path, nargs="+", help="cells.obj (or STLs) from mesh_3d.py on <name>_tNN_tracks.tif")
    ap.add_argument("-o", "--out", type=Path, help="rendered PNG (default: next to the tracks CSV)")
    ap.add_argument("--scale", type=float, default=5.0, help="paths are drawn this many times longer")
    ap.add_argument("--min-points", type=int, default=None,
                    help="draw tracks with at least this many time points (default: all of them)")
    ap.add_argument("--alpha", type=float, default=0.18, help="opacity of the cells")
    ap.add_argument("--tube", type=float, default=0.35, help="path tube radius, µm")
    ap.add_argument("--blend", type=Path, help="also save the scene as this .blend file")
    ap.add_argument("--size", type=int, nargs=2, default=[1400, 1000], metavar=("W", "H"))
    ap.add_argument("--samples", type=int, default=32, help="Cycles samples")
    ap.add_argument("--view", type=float, nargs=2, default=[35.0, 50.0], metavar=("ELEV", "AZIM"),
                    help="camera elevation and azimuth, degrees")
    return ap.parse_args(argv)


def id_rgba(tid):
    """Fixed color per track id: hues spaced by the golden ratio (matches track_3d.id_color)."""
    r, g, b = colorsys.hsv_to_rgb((tid * 0.618034) % 1.0, 0.6, 0.95)
    return (r, g, b, 1.0)


def material(name, rgba, alpha=1.0, emission=0.0):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.45
    bsdf.inputs["Alpha"].default_value = alpha
    if emission:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def read_paths(path, min_points):
    """Track id -> positions (x, y, z µm, first time point's frame) in time order."""
    rows = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[int(r["track"])].append((int(r["t"]), float(r["x_drift_corrected_um"]),
                                          float(r["y_drift_corrected_um"]), float(r["z_drift_corrected_um"])))
    n_times = len({t for pts in rows.values() for t, *_ in pts})
    need = min_points or n_times
    return {tid: [Vector(p[1:]) for p in sorted(pts)] for tid, pts in rows.items() if len(pts) >= need}


def import_cells(paths, tracked, alpha):
    for path in paths:
        if path.suffix.lower() == ".stl":
            bpy.ops.wm.stl_import(filepath=str(path))
        else:
            bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z")
    cells = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in cells:
        m = re.search(r"cell_(\d+)", o.name)
        tid = int(m.group(1)) if m else None
        if tid in tracked:
            mat = material(f"track_{tid}", id_rgba(tid), alpha)
        else:
            mat = material("untracked", GRAY, alpha * 0.4)
        o.data.materials.clear()
        o.data.materials.append(mat)
        for poly in o.data.polygons:
            poly.use_smooth = True
    return cells


def add_path(tid, pts, scale, tube):
    """A tube along the (scaled) path, and a sphere at every time point."""
    start = pts[0]
    drawn = [start + (p - start) * scale for p in pts]
    curve = bpy.data.curves.new(f"path_{tid}", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = tube
    curve.bevel_resolution = 4
    spline = curve.splines.new("POLY")
    spline.points.add(len(drawn) - 1)
    for k, p in enumerate(drawn):
        spline.points[k].co = (p.x, p.y, p.z, 1.0)
    obj = bpy.data.objects.new(f"path_{tid}", curve)
    bpy.context.scene.collection.objects.link(obj)
    mat = material(f"path_{tid}", id_rgba(tid), 1.0, emission=1.5)
    obj.data.materials.append(mat)
    bm = bmesh.new()
    for k, p in enumerate(drawn):
        radius = tube * (2.6 if k == len(drawn) - 1 else 1.8)  # the last position is the biggest
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius, matrix=Matrix.Translation(p))
    mesh = bpy.data.meshes.new(f"steps_{tid}")
    bm.to_mesh(mesh)
    bm.free()
    dots = bpy.data.objects.new(f"steps_{tid}", mesh)
    bpy.context.scene.collection.objects.link(dots)
    dots.data.materials.append(mat)


def bounds(objs):
    corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector([min(c[i] for c in corners) for i in range(3)])
    hi = Vector([max(c[i] for c in corners) for i in range(3)])
    return (lo + hi) / 2, (hi - lo).length / 2


def setup_scene(p):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.25, 0.25, 0.25, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    scene.world = world
    scene.render.film_transparent = True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = p.samples
    scene.render.resolution_x, scene.render.resolution_y = p.size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"  # transparent film composited on black
    scene.view_settings.view_transform = "Standard"  # keeps the glowing paths in their track colors
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    scene.collection.objects.link(sun)
    return scene, cam, sun


def aim(cam, sun, center, view_dir, up, distance):
    """Camera at center - view_dir * distance looking along view_dir, with `up` up."""
    view_dir, up = view_dir.normalized(), up.normalized()
    right = view_dir.cross(up).normalized()
    up = right.cross(view_dir)
    cam.matrix_world = Matrix((
        (right.x, up.x, -view_dir.x, 0), (right.y, up.y, -view_dir.y, 0),
        (right.z, up.z, -view_dir.z, 0), (0, 0, 0, 1)))
    cam.location = center - view_dir * distance
    light_dir = (view_dir - 0.5 * up + 0.3 * right).normalized()
    sun.rotation_euler = (-light_dir).to_track_quat("Z", "Y").to_euler()


def main():
    p = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    paths = read_paths(p.tracks, p.min_points)
    cells = import_cells(p.meshes, set(paths), p.alpha)
    for tid, pts in paths.items():
        add_path(tid, pts, p.scale, p.tube)
    center, radius = bounds(cells)
    scene, cam, sun = setup_scene(p)
    elev, azim = (math.radians(a) for a in p.view)
    # The stack's z points into the sample, so look from negative z (the coverslip side).
    look = -Vector((math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), -math.sin(elev)))
    cam.data.lens = 50
    cam.data.clip_end = radius * 20
    aim(cam, sun, center, look, Vector((0, 0, -1)), radius / math.tan(cam.data.angle / 2) * 1.05)
    out = p.out or p.tracks.with_name(p.tracks.stem + "_render.png")
    scene.render.filepath = str(out.resolve())
    bpy.ops.render.render(write_still=True)
    print(f"{len(paths)} tracks drawn, paths x{p.scale:g} -> {out}")
    if p.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(p.blend.resolve()))


if __name__ == "__main__":
    main()
