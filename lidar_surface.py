"""Shrink-wrap a metric LiDAR point cloud with a continuous elevation mesh."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from math import sqrt
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
DEFAULT_RESOLUTION = 256
MAX_RESOLUTION = 1024
DEFAULT_TENSION = 1.0
DEFAULT_STIFFNESS = 0.15
DEFAULT_STRETCH = 0.02
DEFAULT_SIDE_SUCTION = 0.75
SIDE_SLOPE = 0.75
SIDE_CHUNK_SIZE = 250_000
CHUNK_SIZE = 1_000_000
MAX_ITERATIONS = 1_200
SOLVER_TOLERANCE = 1e-7
STL_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
MAX_PREVIEW_TRIANGLES = 100_000


@dataclass
class Surface:
    x: FloatArray
    y: FloatArray
    z: FloatArray
    occupied_cells: int
    iterations: int
    residual: float
    converged: bool
    side_wrap: dict | None = None


def _resolution_and_controls(resolution, tension, stiffness, stretch):
    if not isinstance(resolution, (int, np.integer)) or not 2 <= resolution <= MAX_RESOLUTION:
        raise ValueError(f"Resolution must be an integer from 2 to {MAX_RESOLUTION}.")
    if not all(np.isfinite(value) and value >= 0 for value in (tension, stiffness, stretch)):
        raise ValueError("Tension, stiffness, and stretch must be finite and nonnegative.")


def _check_side_suction(strength):
    if not 0 <= strength <= 1:
        raise ValueError("Side suction must be between 0 and 1.")


def _class_codes(classes):
    if classes is None:
        return None
    if not classes or any(not isinstance(code, (int, np.integer)) or not 0 <= code <= 255 for code in classes):
        raise ValueError("Classes must be a nonempty list of integer LAS classification codes from 0 to 255.")
    return tuple(sorted({int(code) for code in classes}))


def _read_points(path: Path, classes: tuple[int, ...] | None):
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        raise ValueError("Choose the preprocessor's NPZ archive with a named 'points' array.")
    with loaded as archive:
        if "points" not in archive:
            raise ValueError("The NPZ input must contain a 'points' array from lidar_preprocess.py.")
        raw_points = archive["points"]
        if raw_points.ndim != 2 or raw_points.shape[1] != 3 or raw_points.dtype.kind not in "iuf":
            raise ValueError("The 'points' array must contain real XYZ coordinates with shape (N, 3).")
        points = raw_points.astype(np.float64, copy=False)
        selected = points
        if classes is not None:
            if "classification" not in archive:
                raise ValueError("This point cloud has no LAS classification array. Omit --classes.")
            classification = archive["classification"]
            if classification.shape != (len(points),) or classification.dtype.kind not in "iu":
                raise ValueError("The classification array must contain one integer LAS code per point.")
            selected = points[np.isin(classification, classes)]
            if not len(selected):
                raise ValueError("No points matched --classes.")
        return selected, points


def _contact_floor(points, x, y, min_elevation):
    """Make a conservative floor for both triangles in each occupied cell."""
    top = np.full((len(y) - 1, len(x) - 1), -np.inf)
    for start in range(0, len(points), CHUNK_SIZE):
        chunk = points[start:start + CHUNK_SIZE]
        col = np.minimum(np.searchsorted(x, chunk[:, 0], side="right") - 1, len(x) - 2)
        row = np.minimum(np.searchsorted(y, chunk[:, 1], side="right") - 1, len(y) - 2)
        np.maximum.at(top, (row, col), chunk[:, 2])

    occupied = int(np.count_nonzero(np.isfinite(top)))
    floor = np.full((len(y), len(x)), min_elevation)
    for corner in (floor[:-1, :-1], floor[:-1, 1:], floor[1:, :-1], floor[1:, 1:]):
        np.maximum(corner, top, out=corner)
    return floor, occupied


def _laplacian(values, weight_x, weight_y):
    """Positive grid Laplacian with free edges."""
    result = np.zeros_like(values)
    horizontal = weight_x * (values[:, :-1] - values[:, 1:])
    result[:, :-1] += horizontal
    result[:, 1:] -= horizontal
    vertical = weight_y * (values[:-1, :] - values[1:, :])
    result[:-1, :] += vertical
    result[1:, :] -= vertical
    return result


def _drape(floor, tension, stiffness, stretch, weight_x, weight_y):
    """Minimize slope and curvature energy plus downward load, above the floor."""
    height = np.ones_like(floor)
    if stretch == 0 or np.all(floor == 1):
        return height, 0, 0.0, True
    if tension == 0 and stiffness == 0:
        return floor.copy(), 0, 0.0, True

    # Rescale the weights together to avoid overflowing the step-size calculation.
    scale = max(tension, stiffness, stretch)
    tension, stiffness, stretch = tension / scale, stiffness / scale, stretch / scale
    lap_bound = 4 * (weight_x + weight_y)
    gradient_bound = tension * lap_bound + stiffness * lap_bound**2
    step = 1 / max(gradient_bound, stretch)

    def project(values):
        slopes = _laplacian(values, weight_x, weight_y)
        gradient = tension * slopes + stretch
        if stiffness:
            gradient += stiffness * _laplacian(slopes, weight_x, weight_y)
        return np.clip(values - step * gradient, floor, 1.0)

    extrapolated = height
    momentum = 1.0
    residual = 0.0
    for iteration in range(1, MAX_ITERATIONS + 1):
        updated = project(extrapolated)
        if iteration % 10 == 0 or iteration == MAX_ITERATIONS:
            residual = float(np.max(np.abs(project(updated) - updated)))
            if residual <= SOLVER_TOLERANCE:
                return updated, iteration, residual, True
        next_momentum = (1 + sqrt(1 + 4 * momentum**2)) / 2
        extrapolated = updated + ((momentum - 1) / next_momentum) * (updated - height)
        height, momentum = updated, next_momentum
    return height, MAX_ITERATIONS, residual, False


def _top_wrap(points, resolution, tension, stiffness, stretch, xy_bounds=None):
    _resolution_and_controls(resolution, tension, stiffness, stretch)
    low, high = points.min(axis=0), points.max(axis=0)
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("The point cloud contains non-finite XYZ coordinates.")
    if xy_bounds is not None:
        low[:2], high[:2] = xy_bounds
    span = high - low
    if not np.isfinite(span).all() or np.any(span[:2] <= 0):
        raise ValueError("The surface needs finite bounds with points spread across both X and Y.")

    x = np.linspace(low[0], high[0], resolution)
    y = np.linspace(low[1], high[1], resolution)
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("The XY span is too small for this resolution. Try a lower --resolution.")
    floor, occupied = _contact_floor(points, x, y, low[2])
    if span[2] == 0:
        return Surface(x, y, floor, occupied, 0, 0.0, True)

    # Each axis has the same node count, so spacing ratios equal span ratios.
    ratio = float(min(span[:2]) / max(span[:2]))
    weight_x, weight_y = (ratio**2, 1.0) if span[0] > span[1] else (1.0, ratio**2)
    height, iterations, residual, converged = _drape(
        (floor - low[2]) / span[2], tension, stiffness, stretch, weight_x, weight_y,
    )
    z = np.maximum(low[2] + span[2] * height, floor)
    return Surface(x, y, z, occupied, iterations, residual, converged)


def _refine_axis(axis, scores, strength):
    candidates = np.flatnonzero(scores >= SIDE_SLOPE)
    slots = min(MAX_RESOLUTION - len(axis), int(np.ceil(strength * (len(axis) - 1) / 3)))
    if not slots or not len(candidates):
        return axis
    selected = candidates[np.argsort(-scores[candidates], kind="stable")[:slots]]
    mids = axis[selected] + np.diff(axis)[selected] / 2
    return np.sort(np.concatenate((axis, mids[(mids > axis[selected]) & (mids < axis[selected + 1])])))


def _side_slopes(x, y, z):
    return np.abs(np.diff(z, axis=1)) / np.diff(x), np.abs(np.diff(z, axis=0)) / np.diff(y)[:, None]


def _triangle_contacts(x, y, xy):
    """The LL→UR split gives one vertex of each (row + column) % 3 color."""
    px, py = xy.T
    col = np.clip(np.searchsorted(x, px, side="right") - 1, 0, len(x) - 2)
    row = np.clip(np.searchsorted(y, py, side="right") - 1, 0, len(y) - 2)
    tx = (px - x[col]) / (x[col + 1] - x[col])
    ty = (py - y[row]) / (y[row + 1] - y[row])
    ll = row * len(x) + col
    nodes = (ll, ll + np.where(tx >= ty, 1, len(x)), ll + len(x) + 1)
    weights = (1 - np.maximum(tx, ty), np.abs(tx - ty), np.minimum(tx, ty))
    return nodes, weights, (row + col) % 3


def _triangle_height(z, nodes, weights):
    a, b, c = nodes
    wa, wb, wc = weights
    return z[a] * wa + z[b] * wb + z[c] * wc


def _tighten_vertices(x, y, z, points, strength):
    """Lower the steep-side shoulders, limiting each move by exact return heights."""
    sx, sy = _side_slopes(x, y, z)
    pressure = np.zeros_like(z)
    for view, slope in ((pressure[:, :-1], sx), (pressure[:, 1:], sx),
                        (pressure[:-1], sy), (pressure[1:], sy)):
        np.maximum(view, slope, out=view)
    pressure = np.clip(pressure / SIDE_SLOPE, 0, 1)

    # Nearby observations set the pull targets; every observation is a collision constraint.
    target = np.full(z.shape, -np.inf)
    mid_x, mid_y = x[:-1] + np.diff(x) / 2, y[:-1] + np.diff(y) / 2
    for start in range(0, len(points), SIDE_CHUNK_SIZE):
        px, py, pz = points[start:start + SIDE_CHUNK_SIZE].T
        np.maximum.at(target, (np.searchsorted(mid_y, py), np.searchsorted(mid_x, px)), pz)
    target = np.where(np.isfinite(target), np.minimum(z, target), z)
    goals = (z - strength * pressure * (z - target)).ravel()
    height = z.ravel().copy()
    rows, cols = np.ogrid[:len(y), :len(x)]
    colors = ((rows + cols) % 3).ravel()
    # Reverse the second sweep to reduce dependence on which vertex moves first.
    for color in (0, 1, 2, 2, 1, 0):
        drop = np.maximum(height - goals, 0)
        active = colors == color
        if not np.any(drop[active]):
            continue
        for start in range(0, len(points), SIDE_CHUNK_SIZE):
            chunk = points[start:start + SIDE_CHUNK_SIZE]
            nodes, weights, first_color = _triangle_contacts(x, y, chunk[:, :2])
            index = (color - first_color) % 3
            vertex = np.choose(index, nodes)
            weight = np.choose(index, weights)
            slack = np.maximum(_triangle_height(height, nodes, weights) - chunk[:, 2], 0)
            blocked = weight * drop[vertex] > slack
            np.minimum.at(drop, vertex[blocked], slack[blocked] / weight[blocked])
        height[active] -= drop[active]
    return height.reshape(z.shape)


def _mesh_origin(surface):
    return float(surface.x[0]), float(surface.y[0]), float(surface.z.min())


def stl_coordinates(x, y, z, origin, *, protect):
    """Convert grid coordinates to the shared local float32 STL representation."""
    xs = (x - origin[0]).astype(np.float32)
    ys = (y - origin[1]).astype(np.float32)
    local_z = z - origin[2]
    zs = local_z.astype(np.float32)
    if protect:
        # Float32 STL vertices must not round the footprint inward or the roof downward.
        for axis, source, offset in ((xs, x, origin[0]), (ys, y, origin[1])):
            if axis[-1] < source[-1] - offset:
                axis[-1] = np.nextafter(axis[-1], np.float32(np.inf))
        np.nextafter(zs, np.float32(np.inf), out=zs, where=zs < local_z)
    if (not all(np.isfinite(a).all() for a in (xs, ys, zs))
            or np.any(np.diff(xs) <= 0) or np.any(np.diff(ys) <= 0)):
        raise ValueError("This geometry cannot be represented by STL at the requested resolution.")
    return xs, ys, zs


def write_stl_facets(stream, vertices):
    """Write binary STL facets with normals computed from the emitted vertices."""
    records = np.zeros(len(vertices), dtype=STL_TRIANGLE)
    records["vertices"] = vertices
    triangles = records["vertices"].astype(np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1)
    if not np.isfinite(length).all() or np.any(length == 0):
        raise ValueError("This geometry cannot be represented by STL at the requested resolution.")
    records["normal"] = normals / length[:, None]
    stream.write(records.tobytes())


def _minimum_clearance(axes, points, origin=(0, 0, 0)):
    x, y, grid = axes
    z = grid.ravel()
    clearance = np.inf
    for start in range(0, len(points), SIDE_CHUNK_SIZE):
        chunk = points[start:start + SIDE_CHUNK_SIZE] - origin
        if (np.any(chunk[:, :2].min(axis=0) < [x[0], y[0]])
                or np.any(chunk[:, :2].max(axis=0) > [x[-1], y[-1]])):
            raise ValueError("The mesh does not contain the full LiDAR footprint.")
        nodes, weights, _ = _triangle_contacts(x, y, chunk[:, :2])
        clearance = min(clearance, float(np.min(_triangle_height(z, nodes, weights) - chunk[:, 2])))
    return clearance


def _certify_surface(surface, points):
    """Check both the full-precision grid and the exact coordinates written to STL."""
    grid_clearance = _minimum_clearance((surface.x, surface.y, surface.z), points)
    origin = _mesh_origin(surface)
    stl_clearance = _minimum_clearance(
        stl_coordinates(surface.x, surface.y, surface.z, origin, protect=True), points, origin,
    )
    minimum = min(grid_clearance, stl_clearance)
    lift = 0.0
    if minimum < 0:
        # A uniform lift corrects float rounding without changing the side shape.
        lift = -minimum + 32 * np.spacing(max(1.0, float(np.max(np.abs(surface.z)))))
        surface.z += lift
        grid_clearance = _minimum_clearance((surface.x, surface.y, surface.z), points)
        origin = _mesh_origin(surface)
        stl_clearance = _minimum_clearance(
            stl_coordinates(surface.x, surface.y, surface.z, origin, protect=True), points, origin,
        )
    if min(grid_clearance, stl_clearance) < 0:
        raise ValueError("Could not verify non-penetration for every LiDAR point at export precision.")
    return grid_clearance, stl_clearance, lift


def _side_wrap(surface, points, strength, all_used_in_top):
    initial = surface.z
    x, y = surface.x, surface.y
    occupied = surface.occupied_cells
    min_elevation = float(points[:, 2].min())
    if not all_used_in_top:
        floor, occupied = _contact_floor(points, x, y, min_elevation)
        initial = np.maximum(initial, floor)
    sx, sy = _side_slopes(x, y, initial)
    refined_x = _refine_axis(x, sx.max(axis=0), strength)
    refined_y = _refine_axis(y, sy.max(axis=1), strength)
    extra = len(refined_x) - len(x), len(refined_y) - len(y)
    if any(extra):
        # Resample the drape on the refined grid and restore the conservative floor.
        interpolated_x = np.array([np.interp(refined_x, x, row) for row in initial])
        initial = np.array([np.interp(refined_y, y, col) for col in interpolated_x.T]).T
        x, y = refined_x, refined_y
        floor, occupied = _contact_floor(points, x, y, min_elevation)
        initial = np.maximum(initial, floor)
    wrapped = _tighten_vertices(x, y, initial, points, strength)
    surface = replace(surface, x=x, y=y, z=wrapped, occupied_cells=occupied)
    lowered = int(np.count_nonzero(wrapped < initial))
    grid_clearance, stl_clearance, lift = _certify_surface(surface, points)
    surface.side_wrap = {
        "point_count": len(points),
        "lowered_vertices": lowered,
        "added_nodes": {"x": extra[0], "y": extra[1]},
        "minimum_clearance_m": grid_clearance,
        "stl_minimum_clearance_m": stl_clearance,
        "rounding_lift_m": lift,
    }
    return surface


def make_surface(points: FloatArray, *, resolution: int = DEFAULT_RESOLUTION,
                 tension: float = DEFAULT_TENSION, stiffness: float = DEFAULT_STIFFNESS,
                 stretch: float = DEFAULT_STRETCH, side_suction: float = DEFAULT_SIDE_SUCTION,
                 contact_points: FloatArray | None = None) -> Surface:
    """Drape the point cloud, then tighten the sides with all raw returns as contacts."""
    _check_side_suction(side_suction)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("The surface needs at least three XYZ points.")
    xy_bounds = None
    all_used_in_top = contact_points is None or contact_points is points
    raw = points if all_used_in_top else np.asarray(contact_points, dtype=np.float64)
    if side_suction and not all_used_in_top:
        if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 3 or not np.isfinite(raw).all():
            raise ValueError("Side suction needs finite raw XYZ coordinates with shape (N, 3).")
        xy_bounds = raw[:, :2].min(axis=0), raw[:, :2].max(axis=0)
        if np.any(points[:, :2].min(axis=0) < xy_bounds[0]) or np.any(points[:, :2].max(axis=0) > xy_bounds[1]):
            raise ValueError("Drape points must be within the raw point cloud footprint.")
    surface = _top_wrap(points, resolution, tension, stiffness, stretch, xy_bounds)
    if side_suction:
        surface = _side_wrap(surface, raw, side_suction, all_used_in_top)
    return surface


def _write_stl(path: Path, surface: Surface, origin: tuple[float, float, float], *, protect=False):
    """Write upward triangles using the lower-left to upper-right diagonal."""
    xs, ys, zs = stl_coordinates(surface.x, surface.y, surface.z, origin, protect=surface.side_wrap is not None or protect)
    count = 2 * (len(xs) - 1) * (len(ys) - 1)
    with path.open("wb") as stream:
        stream.write(b"Topo Shrinko heightfield | local XYZ in metres".ljust(80, b" "))
        stream.write(struct.pack("<I", count))
        vertices = np.empty((2 * (len(xs) - 1), 3, 3), dtype=np.float32)
        for row in range(len(ys) - 1):
            bottom = np.column_stack((xs, np.full_like(xs, ys[row]), zs[row]))
            top = np.column_stack((xs, np.full_like(xs, ys[row + 1]), zs[row + 1]))
            vertices[0::2, 0] = vertices[1::2, 0] = bottom[:-1]
            vertices[0::2, 1] = bottom[1:]
            vertices[0::2, 2] = vertices[1::2, 1] = top[1:]
            vertices[1::2, 2] = top[:-1]
            write_stl_facets(stream, vertices)
    return count


def _write_preview(path: Path, surface: Surface):
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    x0, x1, y0, y1 = surface.x[0], surface.x[-1], surface.y[0], surface.y[-1]
    dx = (x1 - x0) / (len(surface.x) - 1)
    dy = (y1 - y0) / (len(surface.y) - 1)
    if surface.side_wrap and any(surface.side_wrap["added_nodes"].values()):
        fill = ax.pcolormesh(surface.x, surface.y, surface.z, cmap="terrain", shading="nearest")
    else:
        fill = ax.imshow(surface.z, origin="lower", cmap="terrain", interpolation="bilinear",
                         extent=(x0 - dx / 2, x1 + dx / 2, y0 - dy / 2, y1 + dy / 2))
    ax.set(title="Topo Shrinko · Shrink-wrap surface", xlabel="X (m)", ylabel="Y (m)",
           xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.ticklabel_format(useOffset=False)
    figure.colorbar(fill, ax=ax, label="Surface elevation (m)")
    figure.savefig(path, dpi=140)


def _preview_facets(path, bounds, max_triangles=MAX_PREVIEW_TRIANGLES):
    with path.open("rb") as stream:
        stream.seek(80)
        count_bytes = stream.read(4)
        if len(count_bytes) != 4:
            raise ValueError("The preview needs a binary STL export.")
        count, = struct.unpack("<I", count_bytes)
        stream.seek(0, 2)
        if not count or stream.tell() != 84 + count * STL_TRIANGLE.itemsize:
            raise ValueError("The STL has no triangles or an invalid binary length.")

    facets = np.memmap(path, dtype=STL_TRIANGLE, mode="r", offset=84, shape=(count,))
    if bounds is None:
        selected = facets
    else:
        vertices = facets["vertices"]
        xmin, ymin, xmax, ymax = bounds
        mask = ((vertices[:, :, 0] >= xmin) & (vertices[:, :, 0] <= xmax)
                & (vertices[:, :, 1] >= ymin) & (vertices[:, :, 1] <= ymax)).all(axis=1)
        selected = facets[mask]
    if len(selected) == 0:
        raise ValueError("The preview bounds contain no complete STL triangles.")
    if len(selected) > max_triangles:
        raise ValueError(f"The preview contains more than {max_triangles:,} triangles. "
                         "Use --bounds to select a smaller XY area.")
    vertices = selected["vertices"].astype(np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("The STL preview contains non-finite coordinates.")
    return vertices, count


def _render_preview(path, triangles):
    points = triangles.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    extent = high - low
    if not np.all(extent[:2] > 0):
        raise ValueError("The STL preview must cover an area in XY.")

    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal_length = np.linalg.norm(normals, axis=1)
    if np.any(normal_length == 0):
        raise ValueError("The STL preview contains a degenerate triangle.")
    light = np.array([0.36, -0.52, 0.77])
    brightness = 0.64 + 0.36 * np.maximum(normals @ light / (normal_length * np.linalg.norm(light)), 0)
    cmap = LinearSegmentedColormap.from_list(
        "topo", ["#24475c", "#3f7e86", "#79aa98", "#cdd2a4", "#f0d4a4", "#fff0cf"],
    )
    normalize = Normalize(low[2], high[2])
    # Use a common roof elevation for both halves of a vertical wall quad.
    # Coloring each triangle by its mean height creates false diagonal stripes.
    color_height = triangles[:, :, 2].mean(axis=1)
    vertical = np.abs(normals[:, 2]) <= 1e-8 * normal_length
    color_height[vertical] = triangles[vertical, :, 2].max(axis=1)
    colors = cmap(normalize(color_height))
    colors[:, :3] *= brightness[:, None]

    figure = Figure(figsize=(10, 6), facecolor="#f5f7fa")
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0.035, 0.077, 0.80, 0.81), projection="3d")
    ax.set_facecolor("none")
    ax.set_proj_type("ortho")
    ax.view_init(elev=32, azim=-58)
    ax.set_axis_off()
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=np.column_stack((np.tile([.72,.75,.78],(len(brightness),1))*brightness[:,None],np.ones(len(brightness)))), edgecolors="none", antialiaseds=False))
    dots = np.unique(triangles.reshape(-1,3),axis=0)
    ax.scatter(dots[:,0],dots[:,1],dots[:,2],c=dots[:,2],cmap=cmap,norm=normalize,s=1.2,depthshade=False,linewidths=0)
    padding = max(extent) * 0.035
    min_limit, max_limit = low - padding, high + padding
    ax.set_xlim(min_limit[0], max_limit[0])
    ax.set_ylim(min_limit[1], max_limit[1])
    ax.set_zlim(min_limit[2], max_limit[2])
    ax.set_box_aspect(max_limit - min_limit, zoom=1.22)
    figure.text(0.069, 0.912, "Shrink-wrap surface", color="#182b38", fontsize=22, weight="bold")
    figure.text(0.07, 0.865, f"Orthographic STL view  ·  {extent[0]:.0f} × {extent[1]:.0f} m",
                color="#536a7a", fontsize=11)
    color_ax = figure.add_axes((0.855, 0.31, 0.014, 0.38))
    color_bar = figure.colorbar(ScalarMappable(norm=normalize, cmap=cmap), cax=color_ax)
    color_bar.set_label("Height above STL origin (m)", color="#394e5e", fontsize=10)
    color_bar.ax.tick_params(colors="#536a7a", labelsize=9)
    color_bar.outline.set_edgecolor("#c2cdd5")
    figure.savefig(path, dpi=160)


def render_stl_preview(input_path: str | Path, output_path: str | Path, *, bounds=None, max_triangles=MAX_PREVIEW_TRIANGLES) -> tuple[int, int]:
    """Render a binary surface STL with an orthographic camera and optional local XY crop."""
    input_path, output_path = Path(input_path), Path(output_path)
    if bounds is not None and (len(bounds) != 4 or not np.isfinite(bounds).all()
                               or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]):
        raise ValueError("Preview bounds must be finite XMIN YMIN XMAX YMAX in increasing order.")
    if output_path.suffix.lower() != ".png":
        raise ValueError("The preview output must have a .png extension.")
    if output_path.exists() or output_path.is_symlink():
        raise ValueError(f"Output already exists: {output_path}. Choose a different --output.")
    if not isinstance(max_triangles,int) or not 1<=max_triangles<=1_000_000:raise ValueError('Preview triangle limit must be 1–1,000,000')
    triangles, total = _preview_facets(input_path, bounds, max_triangles)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as staging:
        result = Path(staging) / "preview.png"
        _render_preview(result, triangles)
        result.rename(output_path)
    return len(triangles), total


def _preview_main(argv):
    parser = argparse.ArgumentParser(prog="lidar_surface.py preview-stl",
                                     description="Render a surface STL from a three-quarter orthographic viewpoint.")
    parser.add_argument("input", type=Path, help="Binary surface.stl")
    parser.add_argument("--output", type=Path, help="PNG path (default: INPUT_preview.png beside the STL)")
    parser.add_argument("--bounds", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                        help="Crop window in local STL metres")
    args = parser.parse_args(argv)
    output = args.output or args.input.with_name(f"{args.input.stem}_preview.png")
    try:
        rendered, total = render_stl_preview(args.input, output, bounds=args.bounds)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Rendered {rendered:,} of {total:,} triangles to {output}.")
    return 0


def _write_footprint_stl(path, vertices, faces, origin):
    local=(vertices-np.asarray(origin)).astype(np.float32)
    with path.open('wb') as stream:
        stream.write(b'Topo Shrinko footprint surface; local XYZ metres'.ljust(80,b' '))
        stream.write(struct.pack('<I',len(faces)))
        for start in range(0,len(faces),100000):
            write_stl_facets(stream,local[faces[start:start+100000]])
    return len(faces)


def _write_footprint_preview(path, vertices, faces):
    from matplotlib.collections import PolyCollection
    triangles=vertices[faces]
    xy=triangles[:,:,:2]
    cross=(xy[:,1,0]-xy[:,0,0])*(xy[:,2,1]-xy[:,0,1])-(xy[:,1,1]-xy[:,0,1])*(xy[:,2,0]-xy[:,0,0])
    keep=cross>1e-12
    figure=Figure(figsize=(8,6),layout='constrained');FigureCanvasAgg(figure);ax=figure.subplots()
    poly=PolyCollection(xy[keep],array=triangles[keep,:,2].mean(axis=1),cmap='terrain',edgecolors='none')
    ax.add_collection(poly);ax.autoscale_view();ax.set_aspect('equal');ax.ticklabel_format(useOffset=False)
    ax.set(title='LiDAR-supported footprint surface',xlabel='X (m)',ylabel='Y (m)')
    figure.colorbar(poly,ax=ax,label='Elevation (m)');figure.savefig(path,dpi=140)


def _footprint_surface(input_path, output_dir, raw, resolution):
    from lidar_building_mesh import load_footprints, footprint_mesh, lidar_bounds
    with np.load(input_path,allow_pickle=False) as archive:
        groups=archive['classification_group'] if 'classification_group' in archive else None
    if groups is None or groups.shape != (len(raw),):
        raise ValueError('Footprint surface requires aligned LiDAR classification groups')
    ground=raw[groups==1]
    if len(ground)<3:
        raise ValueError('Footprint surface requires classified LiDAR ground returns')
    metadata_file=input_path.parent/'metadata.json'
    if not metadata_file.is_file():raise ValueError('Footprint surface needs preprocessing metadata.json')
    scan_meta=json.loads(metadata_file.read_text())
    crs=scan_meta.get('crs_wkt') or scan_meta.get('crs')
    if not crs:raise ValueError('Footprint surface needs a known CRS')
    low,high=lidar_bounds(raw,groups)
    loaded=load_footprints(input_path.parent,crs,(low[0],low[1],high[0],high[1]))
    if loaded is None:return None
    features,stats=loaded
    vertices,faces,perimeter,(x,y,z),stats=footprint_mesh(raw,groups,features,stats,resolution)
    origin=[float(x[0]),float(y[0]),float(vertices[:,2].min())]
    metadata={'schema_version':2,'input':input_path.name,'input_point_count':len(raw),'point_count':len(raw),
              'units':{'x':'m','y':'m','z':'m'},'mesh_origin':origin,'mesh_boundary':'open perimeter',
              'mesh_type':'footprint-constrained', 'triangle_count':len(faces),
              'footprint_guidance':stats,'parameters':{'resolution':resolution},
              'solver':{'converged':True,'method':'constrained triangulation'},
              'notes':['Ground uses classified ground returns; roofs use LiDAR non-ground returns within footprints.',
                       'Non-noise returns outside selected footprints constrain the surface; roof elevations are the maximum supported return, not measured roof planes.',
                       'Footprints with no LiDAR height evidence are not extruded.']}
    output_dir.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage=Path(temporary)
        np.savez_compressed(stage/'surface.npz',x=x,y=y,z=z,vertices=vertices,faces=faces,perimeter=perimeter)
        _write_footprint_stl(stage/'surface.stl',vertices,faces,origin)
        _write_footprint_preview(stage/'surface.png',vertices,faces)
        (stage/'surface_metadata.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
        for name in ('surface.npz','surface.stl','surface.png','surface_metadata.json'):(stage/name).rename(output_dir/name)
    return metadata


def generate_surface(input_path: str | Path, output_dir: str | Path, *,
                     resolution: int = DEFAULT_RESOLUTION, tension: float = DEFAULT_TENSION,
                     stiffness: float = DEFAULT_STIFFNESS, stretch: float = DEFAULT_STRETCH,
                     classes: tuple[int, ...] | None = None, side_suction: float = DEFAULT_SIDE_SUCTION,
                     osm_refine: bool = False) -> dict:
    """Generate a surface from points.npz and return its JSON metadata."""
    _resolution_and_controls(resolution, tension, stiffness, stretch)
    _check_side_suction(side_suction)
    classes = _class_codes(classes)
    input_path, output_dir = Path(input_path), Path(output_dir)
    if input_path.suffix.lower() != ".npz":
        raise ValueError("Choose a metric points.npz file from lidar_preprocess.py.")
    filenames = ("surface.npz", "surface.stl", "surface.png", "surface_metadata.json")
    for name in filenames:
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Choose a different --output-dir.")

    points, raw = _read_points(input_path, classes)
    if classes is None and not osm_refine:
        if (input_path.parent / 'microsoft_buildings.geojson').is_file() or (input_path.parent / 'osm_features.geojson').is_file():
            result=_footprint_surface(input_path,output_dir,raw,resolution)
            if result is not None:return result
    surface = make_surface(points, resolution=resolution, tension=tension, stiffness=stiffness, stretch=stretch,
                           side_suction=side_suction, contact_points=raw)
    osm_result = None
    if osm_refine:
        from lidar_osm_3d import smooth_flat_roofs
        feature_path = input_path.parent / "osm_features.geojson"
        metadata_path = input_path.parent / "metadata.json"
        if not feature_path.is_file() or not metadata_path.is_file():
            raise ValueError("OSM refinement requires osm_features.geojson and metadata.json alongside points.npz")
        with np.load(input_path, allow_pickle=False) as archive:
            groups = archive['classification_group'] if 'classification_group' in archive else None
        scan_meta = json.loads(metadata_path.read_text(encoding='utf-8'))
        contacts = raw if side_suction else points
        if classes is not None and not side_suction:
            raise ValueError("OSM refinement with --classes requires side suction to preserve all point contacts")
        osm_result = smooth_flat_roofs(surface, contacts, groups, feature_path, scan_meta.get('crs_wkt') or scan_meta.get('crs'))
    origin = _mesh_origin(surface)
    metadata = {
        "schema_version": 1,
        "input": input_path.name,
        "input_point_count": len(raw),
        "point_count": len(raw) if side_suction else len(points),
        "classes": classes,
        "units": {"x": "m", "y": "m", "z": "m"},
        "mesh_origin": origin,
        "mesh_boundary": "open perimeter",
        "mesh_diagonal": "lower-left to upper-right",
        "bounds": {"min": origin, "max": [float(surface.x[-1]), float(surface.y[-1]), float(surface.z.max())]},
        "occupied_cells": surface.occupied_cells,
        "parameters": {"resolution": int(resolution), "tension": float(tension),
                       "stiffness": float(stiffness), "stretch": float(stretch)},
        "solver": {"converged": surface.converged, "iterations": surface.iterations,
                   "normalized_residual": surface.residual, "tolerance": SOLVER_TOLERANCE},
    }
    if osm_result is not None:
        metadata["osm_3d_refinement"] = osm_result
    if surface.side_wrap is not None:
        metadata["parameters"]["side_suction"] = float(side_suction)
        metadata["side_wrap"] = surface.side_wrap
        metadata["drape_point_count"] = len(points)
    del points, raw
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        np.savez_compressed(stage / "surface.npz", x=surface.x, y=surface.y, z=surface.z)
        metadata["triangle_count"] = _write_stl(stage / "surface.stl", surface, origin, protect=osm_refine)
        _write_preview(stage / "surface.png", surface)
        (stage / "surface_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8")
        for name in filenames:
            (stage / name).rename(output_dir / name)
    return metadata


def _parse_classes(value: str) -> tuple[int, ...]:
    try:
        return _class_codes(tuple(int(part) for part in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated LAS class codes from 0 to 255.") from exc


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["preview-stl"]:
        return _preview_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Run 'lidar_surface.py preview-stl --help' to render a surface STL.")
    parser.add_argument("input", type=Path, help="Metric points.npz from lidar_preprocess.py")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: INPUT_surface beside the input)")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION,
                        help=f"Initial mesh nodes per axis, 2–{MAX_RESOLUTION} (default: {DEFAULT_RESOLUTION})")
    parser.add_argument("--tension", type=float, default=DEFAULT_TENSION,
                        help=f"Resistance to slope (default: {DEFAULT_TENSION})")
    parser.add_argument("--stiffness", type=float, default=DEFAULT_STIFFNESS,
                        help=f"Resistance to sharp bends (default: {DEFAULT_STIFFNESS})")
    parser.add_argument("--stretch", type=float, default=DEFAULT_STRETCH,
                        help=f"Downward pull between returns (default: {DEFAULT_STRETCH})")
    parser.add_argument("--side-suction", type=float, default=DEFAULT_SIDE_SUCTION,
                        help=f"Side tightening strength, 0 to disable, 1 for full pull (default: {DEFAULT_SIDE_SUCTION})")
    parser.add_argument("--classes", type=_parse_classes, help="LAS classes for the top drape, e.g. 2,5")
    parser.add_argument("--osm-refine", action="store_true", help="Use LiDAR-supported OSM flat-roof hints to smooth the mesh")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input.with_name(f"{args.input.stem}_surface")
    try:
        metadata = generate_surface(args.input, output, resolution=args.resolution, tension=args.tension,
                                    stiffness=args.stiffness, stretch=args.stretch, classes=args.classes,
                                    side_suction=args.side_suction, osm_refine=args.osm_refine)
    except (ValueError, OSError, EOFError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Wrapped {metadata['point_count']:,} points in {metadata['triangle_count']:,} triangles at {output}.")
    if not metadata["solver"]["converged"]:
        print("Warning: The solver reached the iteration limit. The mesh still covers all selected returns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
