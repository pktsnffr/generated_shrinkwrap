"""Export the air between a Topo Shrinko surface and a flat lid as a closed STL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from lidar_surface import stl_coordinates, write_stl_facets


def _read_surface(path: Path):
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        raise ValueError("Choose a surface.npz archive with named x, y, and z arrays.")
    with loaded as archive:
        if not all(name in archive for name in ("x", "y", "z")):
            raise ValueError("The surface archive must contain x, y, and z arrays.")
        x, y, z = (archive[name] for name in ("x", "y", "z"))
    if any(a.dtype.kind not in "iuf" for a in (x, y, z)):
        raise ValueError("The surface coordinates must be real numbers.")
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2 or z.shape != (len(y), len(x)):
        raise ValueError("The surface needs 1D x and y axes with at least two nodes each and a z[y, x] grid.")
    x, y, z = (a.astype(np.float64, copy=False) for a in (x, y, z))
    if not all(np.isfinite(a).all() for a in (x, y, z)):
        raise ValueError("The surface contains non-finite coordinates.")
    if np.any(x[1:] <= x[:-1]) or np.any(y[1:] <= y[:-1]):
        raise ValueError("Surface x and y axes must be strictly increasing.")
    return x, y, z


def _air_volume(x, y, depth):
    """Integrate the depth over the two planar triangles in each LL→UR cell."""
    mean_depth = ((depth[:-1, :-1] + depth[1:, 1:]) * 2 + depth[:-1, 1:] + depth[1:, :-1]) / 6
    return float(np.diff(y) @ mean_depth @ np.diff(x))


def _row(x, y, z):
    return np.column_stack((x, np.full_like(x, y), z))


def _write_floor(stream, x, y, z):
    faces = np.empty((2 * (len(x) - 1), 3, 3), dtype=np.float32)
    lower = _row(x, y[0], z[0])
    for i in range(1, len(y)):
        upper = _row(x, y[i], z[i])
        # Reverse the same triangles used in the upward-facing surface.
        faces[0::2, 0] = faces[1::2, 0] = lower[:-1]
        faces[0::2, 1] = upper[1:]
        faces[0::2, 2] = lower[1:]
        faces[1::2, 1] = upper[:-1]
        faces[1::2, 2] = upper[1:]
        write_stl_facets(stream, faces)
        lower = upper


def _perimeter(x, y, z):
    """List each boundary vertex once, counterclockwise from the southwest corner."""
    south = _row(x, y[0], z[0])[:-1]
    east = np.column_stack((np.full_like(y, x[-1]), y, z[:, -1]))[:-1]
    north = _row(x, y[-1], z[-1])[:0:-1]
    west = np.column_stack((np.full_like(y, x[0]), y, z[:, 0]))[:0:-1]
    return np.concatenate((south, east, north, west))


def _write_stl(path: Path, x, y, z, height):
    edge = _perimeter(x, y, z)
    next_edge = np.roll(edge, -1, axis=0)
    lid_edge = edge.copy()
    lid_edge[:, 2] = height
    next_lid_edge = np.roll(lid_edge, -1, axis=0)
    count = 2 * (len(x) - 1) * (len(y) - 1) + 3 * len(edge)
    if count > 0xFFFFFFFF:
        raise ValueError("The mesh exceeds the binary STL triangle limit.")
    with path.open("wb") as stream:
        stream.write(b"Topo Shrinko above-surface air | local XYZ in metres".ljust(80, b" "))
        stream.write(struct.pack("<I", count))
        _write_floor(stream, x, y, z)
        write_stl_facets(stream, np.stack((edge, next_edge, next_lid_edge), axis=1))
        write_stl_facets(stream, np.stack((edge, next_lid_edge, lid_edge), axis=1))

        # A fan closes the lid with the same boundary edges used by the walls.
        center = np.array([x[-1] / 2, y[-1] / 2, height], dtype=np.float32)
        write_stl_facets(stream, np.stack((np.broadcast_to(center, edge.shape), lid_edge, next_lid_edge), axis=1))
    return count


def generate_volume(input_path: str | Path, output_dir: str | Path, *,
                    height: float | None = None, clearance: float | None = None) -> dict:
    """Export a watertight air volume and return metric geometry and volume metadata."""
    if (height is None) == (clearance is None):
        raise ValueError("Specify exactly one of --height or --clearance.")
    value = float(height if height is not None else clearance)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Height or clearance must be a finite positive number in metres.")

    input_path, output_dir = Path(input_path), Path(output_dir)
    if input_path.suffix.lower() != ".npz":
        raise ValueError("Choose a metric surface.npz file from lidar_surface.py.")
    filenames = ("volume.stl", "volume_metadata.json")
    for name in filenames:
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Choose a different --output-dir.")

    with np.load(input_path, allow_pickle=False) as archive:
        mesh_surface = all(key in archive for key in ('vertices','faces','perimeter'))
    if mesh_surface:
        from lidar_mesh_volume import generate_mesh_volume
        return generate_mesh_volume(input_path,output_dir,height=height,clearance=clearance)
    x, y, z = _read_surface(input_path)
    origin = (float(x[0]), float(y[0]), float(z.min()))
    local_z = z - origin[2]
    relief = float(local_z.max())
    mode = "height" if height is not None else "clearance"
    block_height = value if height is not None else relief + value
    elevation = origin[2] + block_height
    if not np.isfinite(block_height) or not np.isfinite(elevation) or block_height > float(np.finfo(np.float32).max):
        raise ValueError("The requested volume height cannot be represented in STL.")
    if block_height <= relief:
        if clearance is not None:
            raise ValueError("The clearance is too small to keep the lid above the surface. Increase --clearance.")
        raise ValueError(f"The lid must be above the highest surface point. Use --height greater than {relief:.9g} m "
                         "or specify --clearance above the highest point.")

    sx, sy, sz = stl_coordinates(x, y, z, origin, protect=True)
    stl_height = np.float32(block_height)
    if float(stl_height) < block_height:
        stl_height = np.nextafter(stl_height, np.float32(np.inf))
    if stl_height <= sz.max():
        raise ValueError("The lid and surface touch at STL precision. Increase the height or clearance.")

    volume = _air_volume(x, y, block_height - local_z)
    stl_volume = _air_volume(sx.astype(np.float64), sy.astype(np.float64),
                             float(stl_height) - sz.astype(np.float64))
    metadata = {
        "schema_version": 1,
        "input": input_path.name,
        "units": {"x": "m", "y": "m", "z": "m", "volume": "m^3"},
        "mesh_origin": origin,
        "height_specification": {"mode": mode, "value_m": value},
        "height_m": block_height,
        "top_elevation_m": elevation,
        "clearance_m": block_height - relief,
        "surface_relief_m": relief,
        "footprint_area_m2": float((x[-1] - x[0]) * (y[-1] - y[0])),
        "volume_m3": volume,
        "stl_height_m": float(stl_height),
        "stl_volume_m3": stl_volume,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        metadata["triangle_count"] = _write_stl(stage / "volume.stl", sx, sy, sz, stl_height)
        (stage / "volume_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
        for name in filenames:
            (stage / name).rename(output_dir / name)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Metric surface.npz from lidar_surface.py")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: INPUT_volume beside the input)")
    height = parser.add_mutually_exclusive_group(required=True)
    height.add_argument("--height", type=float, help="Cuboid height in metres from the lowest surface point")
    height.add_argument("--clearance", type=float, help="Lid clearance in metres above the highest surface point")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input.with_name(f"{args.input.stem}_volume")
    try:
        result = generate_volume(args.input, output, height=args.height, clearance=args.clearance)
    except (ValueError, OSError, EOFError, RuntimeError, BadZipFile) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Wrote {result['volume_m3']:,.6g} m³ of air in {result['triangle_count']:,} triangles to {output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
