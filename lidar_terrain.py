"""Overlay LiDAR elevation contours on a georeferenced terrain raster."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import laspy
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
from pyproj.exceptions import ProjError
import rasterio
from rasterio.errors import RasterioError
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from lidar_preprocess import (
    CONTOUR_UNITS, DEFAULT_GRID_SIZE, LENGTH_UNITS, _contour_units, _crs_name,
    load_scan, make_preview,
)


def _select_band(dataset, requested):
    if requested is not None:
        if not 1 <= requested <= dataset.count:
            raise ValueError(f"Terrain band must be between 1 and {dataset.count}.")
        return requested
    descriptions = [(name or "").strip().casefold() for name in dataset.descriptions]
    for name in ("idw", "mean"):
        if name in descriptions:
            return descriptions.index(name) + 1
    if dataset.count == 1:
        return 1
    raise ValueError("The terrain raster has multiple bands. Select an elevation band with --band.")


def _number(value):
    """Keep non-finite nodata values valid in JSON metadata."""
    if value is None:
        return None
    return float(value) if np.isfinite(value) else str(value)


def _read_terrain(path, preview, crs, band):
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise ValueError("The terrain raster needs a coordinate reference system.")
        selected = _select_band(dataset, band)
        dx = float(preview.x[1] - preview.x[0])
        dy = float(preview.y[1] - preview.y[0])
        # Raster rows run north to south; the LiDAR preview rows run south to north.
        transform = from_origin(preview.x[0] - dx / 2, preview.y[-1] + dy / 2, dx, dy)
        raster = np.full(preview.z.shape, np.nan, dtype=np.float64)
        reproject(
            source=rasterio.band(dataset, selected), destination=raster,
            src_transform=dataset.transform, src_crs=dataset.crs,
            src_nodata=dataset.nodatavals[selected - 1], dst_transform=transform,
            dst_crs=crs.to_wkt(), dst_nodata=np.nan, resampling=Resampling.bilinear,
            init_dest_nodata=True,
        )
        scale = dataset.scales[selected - 1]
        offset = dataset.offsets[selected - 1]
        raster = (raster * scale + offset)[::-1].copy()
        raster[~np.isfinite(raster)] = np.nan
        overlap = np.isfinite(raster) & np.isfinite(preview.z)
        if not overlap.any():
            raise ValueError("The terrain raster has no valid data within the LiDAR preview footprint.")
        metadata = {
            "file": Path(path).name,
            "driver": dataset.driver,
            "crs": dataset.crs.to_string(),
            "width": dataset.width,
            "height": dataset.height,
            "bounds": list(dataset.bounds),
            "transform": list(dataset.transform)[:6],
            "bands": [
                {"index": index, "description": dataset.descriptions[index - 1],
                 "dtype": dataset.dtypes[index - 1], "unit": dataset.units[index - 1],
                 "nodata": _number(dataset.nodatavals[index - 1]),
                 "scale": _number(dataset.scales[index - 1]), "offset": _number(dataset.offsets[index - 1])}
                for index in range(1, dataset.count + 1)
            ],
            "selected_band": selected,
            "resampling": "bilinear",
            "valid_preview_cells": int(np.count_nonzero(np.isfinite(raster))),
            "overlapping_preview_cells": int(np.count_nonzero(overlap)),
            "aligned_value_range": [float(np.nanmin(raster)), float(np.nanmax(raster))],
        }
    return raster, metadata


def _write_terrain_contour(path, preview, terrain, display, crs=None):
    fig = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    grid = np.meshgrid(preview.x, preview.y) if display.transform is not None else (preview.x, preview.y)
    x, y = display.xy(*grid)
    ax.pcolormesh(x, y, terrain, shading="nearest", cmap="gray")
    fill = ax.pcolormesh(x, y, preview.z / display.metres_per_z,
                         shading="nearest", cmap="terrain", alpha=0.6)
    if preview.lines:
        paths = [np.column_stack(display.xy(line[:, 0], line[:, 1])) for _, line in preview.lines]
        ax.add_collection(LineCollection(paths, colors="#26332d", linewidths=0.7))
    x_label, y_label, z_label = (
        "source units" if unit == "source" else unit for unit in (display.x, display.y, display.z)
    )
    ax.set(title="LiDAR elevation over terrain", xlabel=f"X ({x_label})", ylabel=f"Y ({y_label})",
           xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    ax.set_aspect("equal", adjustable="box")
    ax.ticklabel_format(useOffset=False)
    fig.colorbar(fill, ax=ax, label=f"LiDAR elevation ({z_label})")
    if crs is not None:
        from lidar_preprocess import annotate_geographic
        annotate_geographic(ax,preview,crs)
    fig.savefig(path, dpi=140)


def preprocess_terrain(input_path, terrain_path, output_dir, *, band=None, grid_size=DEFAULT_GRID_SIZE,
                       levels=8, source_crs=None, z_unit=None, units="native"):
    """Save a raster aligned to the LiDAR preview and a terrain-backed contour plot."""
    if units not in CONTOUR_UNITS:
        raise ValueError("Choose contour units of native, m, ft, or us-ft.")
    output_dir = Path(output_dir)
    filenames = ("terrain.npz", "terrain_metadata.json", "terrain_contour.png")
    for name in filenames:
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Choose a different --output-dir.")

    scan = load_scan(input_path, source_crs=source_crs, z_unit=z_unit)
    if scan.crs is None:
        raise ValueError("The LiDAR input needs a CRS to align it to the terrain raster. Use --source-crs.")
    preview = make_preview(scan.points, grid_size, levels)
    display = _contour_units(scan, units)
    terrain, raster_metadata = _read_terrain(terrain_path, preview, scan.crs, band)
    metadata = {
        "input": Path(input_path).name,
        "point_count": len(scan.points),
        "crs": _crs_name(scan.crs),
        "xy_units": "m",
        "lidar_z_units": "m",
        "terrain": raster_metadata,
        "contour": {
            "grid_size": grid_size,
            "levels": (preview.levels / display.metres_per_z).tolist(),
            "elevation_unit": display.z,
            "feature_count": len(preview.lines),
        },
        "warnings": scan.warnings,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as directory:
        stage = Path(directory)
        np.savez_compressed(stage / "terrain.npz", x=preview.x, y=preview.y,
                            lidar_z=preview.z, terrain=terrain)
        (stage / "terrain_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
        _write_terrain_contour(stage / "terrain_contour.png", preview, terrain, display, scan.crs)
        for name in filenames:
            (stage / name).rename(output_dir / name)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="LiDAR scan or ZIP of elevation layers")
    parser.add_argument("terrain", type=Path, help="Georeferenced terrain GeoTIFF")
    parser.add_argument("--output-dir", type=Path, help="Output folder (default: INPUT_terrain)")
    parser.add_argument("--band", type=int, help="One-based terrain elevation band")
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE, help="Preview samples per axis, 8–512")
    parser.add_argument("--levels", type=int, default=8, help="Number of contour levels, 1–50")
    parser.add_argument("--source-crs", help="Assign a CRS to an input scan without one")
    parser.add_argument("--z-unit", choices=LENGTH_UNITS, help="Input LiDAR elevation unit override")
    parser.add_argument("--units", choices=CONTOUR_UNITS, default="native", help="Contour display units")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input.with_name(f"{args.input.stem}_terrain")
    try:
        result = preprocess_terrain(args.input, args.terrain, output, band=args.band, grid_size=args.grid_size,
                                    levels=args.levels, source_crs=args.source_crs, z_unit=args.z_unit,
                                    units=args.units)
    except (ValueError, OSError, EOFError, RuntimeError, ProjError, BadZipFile,
            laspy.errors.LaspyException, RasterioError) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Wrote terrain contour with {result['contour']['feature_count']:,} lines to {output}.")
    for warning in result["warnings"]:
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
