"""Shrink-wrap a metric LiDAR point cloud with a continuous elevation mesh."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import sqrt
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
DEFAULT_RESOLUTION = 256
DEFAULT_TENSION = 1.0
DEFAULT_STIFFNESS = 0.15
DEFAULT_STRETCH = 0.02
CHUNK_SIZE = 1_000_000
MAX_ITERATIONS = 1_200
SOLVER_TOLERANCE = 1e-7
STL_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


@dataclass
class Surface:
    x: FloatArray
    y: FloatArray
    z: FloatArray
    occupied_cells: int
    iterations: int
    residual: float
    converged: bool


def _resolution_and_controls(resolution, tension, stiffness, stretch):
    if not isinstance(resolution, (int, np.integer)) or not 2 <= resolution <= 1024:
        raise ValueError("Resolution must be an integer from 2 to 1024.")
    if not all(np.isfinite(value) and value >= 0 for value in (tension, stiffness, stretch)):
        raise ValueError("Tension, stiffness, and stretch must be finite and nonnegative.")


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
        count = len(points)
        if classes is not None:
            if "classification" not in archive:
                raise ValueError("This point cloud has no LAS classification array. Omit --classes.")
            classification = archive["classification"]
            if classification.shape != (count,) or classification.dtype.kind not in "iu":
                raise ValueError("The classification array must contain one integer LAS code per point.")
            points = points[np.isin(classification, classes)]
            if not len(points):
                raise ValueError("No points matched --classes.")
        return points, count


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


def make_surface(points: FloatArray, *, resolution: int = DEFAULT_RESOLUTION,
                 tension: float = DEFAULT_TENSION, stiffness: float = DEFAULT_STIFFNESS,
                 stretch: float = DEFAULT_STRETCH) -> Surface:
    """Wrap finite XYZ points in metres from above and return a regular heightfield."""
    _resolution_and_controls(resolution, tension, stiffness, stretch)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("The surface needs at least three XYZ points.")
    low, high = points.min(axis=0), points.max(axis=0)
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("The point cloud contains non-finite XYZ coordinates.")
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


def _write_stl(path: Path, surface: Surface, origin: tuple[float, float, float]):
    """Write upward triangles using the lower-left to upper-right diagonal."""
    xs = surface.x - origin[0]
    ys = surface.y - origin[1]
    zs = surface.z - origin[2]
    count = 2 * (len(xs) - 1) * (len(ys) - 1)
    with path.open("wb") as stream:
        stream.write(b"Topo Shrinko heightfield | local XYZ in metres".ljust(80, b" "))
        stream.write(struct.pack("<I", count))
        records = np.zeros(2 * (len(xs) - 1), dtype=STL_TRIANGLE)
        vertices = records["vertices"]
        for row in range(len(ys) - 1):
            bottom = np.column_stack((xs, np.full_like(xs, ys[row]), zs[row]))
            top = np.column_stack((xs, np.full_like(xs, ys[row + 1]), zs[row + 1]))
            vertices[0::2, 0] = vertices[1::2, 0] = bottom[:-1]
            vertices[0::2, 1] = bottom[1:]
            vertices[0::2, 2] = vertices[1::2, 1] = top[1:]
            vertices[1::2, 2] = top[:-1]
            triangles = vertices.astype(np.float64)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            length = np.linalg.norm(normals, axis=1)
            if not np.isfinite(length).all() or np.any(length == 0):
                raise ValueError("This geometry cannot be represented by STL at the requested resolution.")
            records["normal"] = normals / length[:, None]
            stream.write(records.tobytes())
    return count


def _write_preview(path: Path, surface: Surface):
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    x0, x1, y0, y1 = surface.x[0], surface.x[-1], surface.y[0], surface.y[-1]
    dx = (x1 - x0) / (len(surface.x) - 1)
    dy = (y1 - y0) / (len(surface.y) - 1)
    fill = ax.imshow(surface.z, origin="lower", cmap="terrain", interpolation="bilinear",
                     extent=(x0 - dx / 2, x1 + dx / 2, y0 - dy / 2, y1 + dy / 2))
    ax.set(title="Topo Shrinko · Shrink-wrap surface", xlabel="X (m)", ylabel="Y (m)",
           xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.ticklabel_format(useOffset=False)
    figure.colorbar(fill, ax=ax, label="Surface elevation (m)")
    figure.savefig(path, dpi=140)


def generate_surface(input_path: str | Path, output_dir: str | Path, *,
                     resolution: int = DEFAULT_RESOLUTION, tension: float = DEFAULT_TENSION,
                     stiffness: float = DEFAULT_STIFFNESS, stretch: float = DEFAULT_STRETCH,
                     classes: tuple[int, ...] | None = None) -> dict:
    """Generate a surface from points.npz and return its JSON metadata."""
    _resolution_and_controls(resolution, tension, stiffness, stretch)
    classes = _class_codes(classes)
    input_path, output_dir = Path(input_path), Path(output_dir)
    if input_path.suffix.lower() != ".npz":
        raise ValueError("Choose a metric points.npz file from lidar_preprocess.py.")
    filenames = ("surface.npz", "surface.stl", "surface.png", "surface_metadata.json")
    for name in filenames:
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Choose a different --output-dir.")

    points, total = _read_points(input_path, classes)
    surface = make_surface(points, resolution=resolution, tension=tension, stiffness=stiffness, stretch=stretch)
    origin = (float(surface.x[0]), float(surface.y[0]), float(surface.z.min()))
    metadata = {
        "schema_version": 1,
        "input": input_path.name,
        "input_point_count": total,
        "point_count": len(points),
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
    del points
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        np.savez_compressed(stage / "surface.npz", x=surface.x, y=surface.y, z=surface.z)
        metadata["triangle_count"] = _write_stl(stage / "surface.stl", surface, origin)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Metric points.npz from lidar_preprocess.py")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: INPUT_surface beside the input)")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION,
                        help=f"Mesh nodes per axis, 2–1024 (default: {DEFAULT_RESOLUTION})")
    parser.add_argument("--tension", type=float, default=DEFAULT_TENSION,
                        help=f"Resistance to slope (default: {DEFAULT_TENSION})")
    parser.add_argument("--stiffness", type=float, default=DEFAULT_STIFFNESS,
                        help=f"Resistance to sharp bends (default: {DEFAULT_STIFFNESS})")
    parser.add_argument("--stretch", type=float, default=DEFAULT_STRETCH,
                        help=f"Downward pull between returns (default: {DEFAULT_STRETCH})")
    parser.add_argument("--classes", type=_parse_classes, help="Optional comma-separated LAS classes, e.g. 2,5")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input.with_name(f"{args.input.stem}_surface")
    try:
        metadata = generate_surface(args.input, output, resolution=args.resolution, tension=args.tension,
                                    stiffness=args.stiffness, stretch=args.stretch, classes=args.classes)
    except (ValueError, OSError, EOFError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Wrapped {metadata['point_count']:,} points in {metadata['triangle_count']:,} triangles at {output}.")
    if not metadata["solver"]["converged"]:
        print("Warning: The solver reached the iteration limit. The mesh still covers all selected returns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
