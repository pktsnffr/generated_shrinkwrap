"""Import aerial LiDAR and generate a coarse elevation contour preview."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import contourpy
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
import laspy
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError
import shapefile


XYZ = NDArray[np.float64]
CHUNK_SIZE = 1_000_000
LAS_ATTRIBUTES = ("classification", "return_number", "number_of_returns")
ELEVATION_FIELDS = (
    "elevation", "elev", "z", "elevation_m", "elev_m", "elevation_ft", "elev_ft",
    "z_m", "z_ft", "altitude", "height", "height_m", "height_ft",
)
GEOMETRY_DEPTH = {
    "Point": 0, "MultiPoint": 1, "LineString": 1, "MultiLineString": 2,
    "Polygon": 2, "MultiPolygon": 3,
}


@dataclass
class Scan:
    points: XYZ
    crs: CRS | None
    sources: list[dict]
    attributes: dict[str, NDArray] = field(default_factory=dict)
    xml_metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Preview:
    x: XYZ
    y: XYZ
    z: XYZ
    levels: XYZ
    lines: list[tuple[float, XYZ]]
    grid_size: int


def _source(name, kind, point_count, metadata):
    return {"name": name, "type": kind, "point_count": point_count, "metadata": metadata}


def _read_las(path: Path) -> Scan:
    with laspy.open(path) as reader:
        header = reader.header
        if not header.point_count:
            raise ValueError("The LiDAR file contains no points.")
        points = np.empty((header.point_count, 3), dtype=np.float64)
        attributes = {
            name: np.empty(header.point_count, dtype=np.uint8) for name in LAS_ATTRIBUTES
        }
        start = 0
        for chunk in reader.chunk_iterator(CHUNK_SIZE):
            end = start + len(chunk)
            points[start:end, 0] = chunk.x
            points[start:end, 1] = chunk.y
            points[start:end, 2] = chunk.z
            for name in attributes:
                attributes[name][start:end] = chunk[name]
            start = end
        if start != header.point_count:
            raise ValueError(f"The LAS header declares {header.point_count} points, but {start} were read.")

        records = [*header.vlrs, *(header.evlrs or [])]
        metadata = {
            "version": str(header.version),
            "point_format": header.point_format.id,
            "compressed": header.are_points_compressed,
            "scales": header.scales.tolist(),
            "offsets": header.offsets.tolist(),
            "dimensions": list(header.point_format.dimension_names),
            "creation_date": header.creation_date.isoformat() if header.creation_date else None,
            "system_identifier": header.system_identifier,
            "generating_software": header.generating_software,
            "variable_length_records": [
                {"user_id": record.user_id, "record_id": record.record_id,
                 "description": record.description}
                for record in records
            ],
        }
        return Scan(
            points, header.parse_crs(),
            [_source(path.name, path.suffix[1:].upper(), len(points), metadata)],
            attributes,
        )


def _elevation(properties, field_name):
    """Pick a finite number from case-insensitive attribute names."""
    available = {name.casefold(): value for name, value in properties.items()}
    candidates = (field_name.casefold(),) if field_name else ELEVATION_FIELDS
    for name in candidates:
        value = available.get(name)
        if value is None or isinstance(value, bool):
            continue
        try:
            z = float(value)
        except (ValueError, TypeError, OverflowError):
            continue
        if np.isfinite(z):
            return z
    return None


def _samples(vertices, properties, elevation_field):
    attribute_z = _elevation(properties, elevation_field)
    for vertex in vertices:
        if len(vertex) < 2:
            continue
        x, y = vertex[:2]
        z = vertex[2] if len(vertex) > 2 else None
        if z is None or (elevation_field is not None and attribute_z is not None):
            z = attribute_z
        if z is None:
            continue
        xyz = float(x), float(y), float(z)
        if np.isfinite(xyz).all():
            yield xyz
        elif attribute_z is not None and np.isfinite(xyz[:2]).all():
            yield xyz[0], xyz[1], attribute_z


def _zip_members(archive):
    members = {}
    for member in archive.infolist():
        if member.is_dir():
            continue
        path = PurePosixPath(member.filename.replace("\\", "/"))
        if not path.parts or path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
            raise ValueError(f"Unsafe ZIP member path: {member.filename}")
        key = path.as_posix().casefold()
        if key in members:
            raise ValueError(f"Ambiguous ZIP member name: {member.filename}")
        members[key] = member
    return members


def _read_shapefile(archive, members, key, elevation_field):
    stem = key.rsplit(".", 1)[0]
    with ExitStack() as stack:
        streams = {
            suffix: stack.enter_context(archive.open(members[f"{stem}.{suffix}"]))
            for suffix in ("shp", "shx", "dbf", "cpg") if f"{stem}.{suffix}" in members
        }
        reader = stack.enter_context(shapefile.Reader(**streams, encodingErrors="replace"))
        var_fields = [
            {"name": name, "type": kind, "width": width, "decimals": decimals}
            for name, kind, width, decimals in reader.fields[1:]
        ] if "dbf" in streams else []
        if "dbf" in streams:
            records = ((r.shape, r.record.as_dict()) for r in reader.iterShapeRecords())
        else:
            records = ((s, {}) for s in reader.iterShapes())

        points = []
        skipped = 0
        for shape, properties in records:
            z_values = getattr(shape, "z", None)
            vertices = (
                ((x, y, z) for (x, y), z in zip(shape.points, z_values, strict=True))
                if z_values is not None else shape.points
            )
            start = len(points)
            points.extend(_samples(vertices, properties, elevation_field))
            skipped += len(points) == start
        metadata = {"shape_type": reader.shapeTypeName, "fields": var_fields,
                    "records_without_elevation": skipped}

    prj = members.get(f"{stem}.prj")
    crs = None
    if prj:
        metadata["projection_file"] = prj.filename
        metadata["projection_wkt"] = archive.read(prj).decode("utf-8-sig").strip()
        if points and metadata["projection_wkt"]:
            crs = CRS.from_wkt(metadata["projection_wkt"])
    return points, crs, metadata


def _coordinate_vertices(coordinates, depth):
    if depth == 0:
        yield coordinates
    else:
        for part in coordinates:
            yield from _coordinate_vertices(part, depth - 1)


def _geometry_vertices(geometry):
    if geometry is None:
        return
    kind = geometry["type"]
    if kind == "GeometryCollection":
        for child in geometry["geometries"]:
            yield from _geometry_vertices(child)
    elif kind in GEOMETRY_DEPTH:
        yield from _coordinate_vertices(geometry["coordinates"], GEOMETRY_DEPTH[kind])
    else:
        raise ValueError(f"Unsupported GeoJSON geometry type: {kind}")


def _read_geojson(archive, member, elevation_field):
    with archive.open(member) as stream:
        document = json.load(stream)
    kind = document["type"]
    if kind == "FeatureCollection":
        features = document["features"]
    elif kind == "Feature":
        features = [document]
    else:
        features = [{"geometry": document}]
    points = []
    skipped = 0
    for feature in features:
        vertices = _geometry_vertices(feature["geometry"])
        start = len(points)
        points.extend(_samples(vertices, feature.get("properties") or {}, elevation_field))
        skipped += len(points) == start
    metadata = {"features_without_elevation": skipped}
    metadata.update({key: document[key] for key in ("name", "bbox", "crs") if key in document})
    legacy_crs = document.get("crs")
    if points and legacy_crs:
        if legacy_crs.get("type") != "name":
            raise ValueError("Only named legacy GeoJSON coordinate systems are supported.")
        crs = CRS.from_user_input(legacy_crs["properties"]["name"])
    else:
        crs = CRS.from_epsg(4326)
    return points, crs, metadata


def _xml_tree(node):
    return {
        "tag": node.tag,
        "attributes": node.attrib,
        "text": (node.text or "").strip(),
        "children": [_xml_tree(child) for child in node],
    }


def _horizontal(crs):
    for part in crs.sub_crs_list if crs.is_compound else (crs,):
        if part.is_projected or part.is_geographic:
            return part.to_2d()
    raise ValueError(f"No geographic or projected horizontal CRS found in {crs.to_string()}.")


def _read_zip(path: Path, elevation_field: str | None) -> Scan:
    sources, layers, warnings = [], [], []
    xml_metadata = {}
    with ZipFile(path) as archive:
        members = _zip_members(archive)
        for key, member in sorted(members.items()):
            if key.endswith(".xml"):
                try:
                    with archive.open(member) as stream:
                        xml_metadata[member.filename] = _xml_tree(ElementTree.parse(stream).getroot())
                except (ElementTree.ParseError, DefusedXmlException, RecursionError) as exc:
                    warnings.append(f"Could not parse metadata {member.filename}: {exc}")
                continue
            try:
                if key.endswith(".shp"):
                    kind = "Shapefile"
                    points, crs, metadata = _read_shapefile(archive, members, key, elevation_field)
                elif key.endswith(".geojson"):
                    kind = "GeoJSON"
                    points, crs, metadata = _read_geojson(archive, member, elevation_field)
                else:
                    continue
            except (ValueError, KeyError, TypeError, ProjError, shapefile.ShapefileException) as exc:
                raise ValueError(f"Could not read {member.filename}: {exc}") from exc

            metadata["crs"] = crs.to_string() if crs else None
            sources.append(_source(member.filename, kind, len(points), metadata))
            if points:
                layers.append((member.filename, np.asarray(points, dtype=np.float64), crs))
            else:
                warnings.append(f"Skipped {member.filename} because it has no usable elevations.")

    if not layers:
        raise ValueError("No usable elevation points found in the ZIP. Supply Z coordinates or an elevation field.")

    crs = next((crs for _, _, crs in layers if crs and crs.is_projected), layers[0][2])
    for name, points, layer_crs in layers:
        if (crs is None) != (layer_crs is None):
            raise ValueError(
                "ZIP contains elevation layers with both known and missing coordinate systems. "
                "Supply the missing .prj or package the layers separately."
            )
        if crs and layer_crs and not _horizontal(crs).equals(_horizontal(layer_crs), ignore_axis_order=True):
            transform = Transformer.from_crs(_horizontal(layer_crs), _horizontal(crs), always_xy=True)
            points[:, 0], points[:, 1] = transform.transform(points[:, 0], points[:, 1], errcheck=True)
            warnings.append(f"Reprojected horizontal coordinates for {name}. Elevations retain their input units.")
    points = layers[0][1] if len(layers) == 1 else np.concatenate([layer[1] for layer in layers])
    return Scan(points, crs, sources, xml_metadata=xml_metadata, warnings=warnings)


def load_scan(path: str | Path, elevation_field: str | None = None) -> Scan:
    """Read a .laz, .las, or vector .zip into a scaled float64 (N, 3) array."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".laz", ".las"}:
        return _read_las(path)
    if suffix == ".zip":
        return _read_zip(path, elevation_field)
    raise ValueError("Choose a .laz, .las, or .zip input file.")


def make_preview(points: XYZ, grid_size: int = 64, level_count: int = 8) -> Preview:
    """Interpolate cell-high LiDAR points over a coarse, footprint-limited grid."""
    if not 8 <= grid_size <= 512 or not 1 <= level_count <= 50:
        raise ValueError("Use a grid size from 8 to 512 and a contour level count from 1 to 50.")
    if len(points) < 3:
        raise ValueError("At least three non-collinear elevation points are needed for a contour.")

    low, high = points.min(axis=0), points.max(axis=0)
    span = high[:2] - low[:2]
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("The scan contains non-finite XYZ coordinates.")
    if not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("A contour requires points spread across both X and Y.")

    def cell_indices(chunk):
        xy = (chunk[:, :2] - low[:2]) / span
        col, row = np.rint(xy.T * (grid_size - 1)).astype(np.intp)
        return row * grid_size + col

    highest = np.full(grid_size**2, -np.inf)
    for start in range(0, len(points), CHUNK_SIZE):
        chunk = points[start:start + CHUNK_SIZE]
        np.maximum.at(highest, cell_indices(chunk), chunk[:, 2])

    sample_indices = np.full(grid_size**2, len(points), dtype=np.intp)
    for start in range(0, len(points), CHUNK_SIZE):
        chunk = points[start:start + CHUNK_SIZE]
        cells = cell_indices(chunk)
        top = np.flatnonzero(chunk[:, 2] == highest[cells])
        np.minimum.at(sample_indices, cells[top], start + top)
    samples = points[sample_indices[sample_indices < len(points)]]
    if len(samples) < 3:
        raise ValueError("The coarse grid has fewer than three occupied cells. Increase --grid-size.")

    try:
        interpolate = LinearNDInterpolator((samples[:, :2] - low[:2]) / span, samples[:, 2])
    except QhullError as exc:
        raise ValueError("The retained points do not cover a 2D area. Check the scan or increase --grid-size.") from exc
    positions = np.linspace(0, 1, grid_size)
    z = interpolate(*np.meshgrid(positions, positions))
    if not np.isfinite(z).any():
        raise ValueError("No grid samples fall inside the scan footprint. Increase --grid-size.")
    x = low[0] + positions * span[0]
    y = low[1] + positions * span[1]
    bottom, top = float(np.nanmin(z)), float(np.nanmax(z))
    levels = np.array([], dtype=float)
    lines = []
    if np.ptp(samples[:, 2]) and top > bottom:
        levels = np.linspace(bottom, top, level_count + 2)[1:-1]
        generator = contourpy.contour_generator(x=x, y=y, z=z)
        lines = [(float(level), line) for level in levels for line in generator.lines(level)
                 if len(line) >= 2 and np.any(line[1:] != line[:-1])]
    return Preview(x, y, z, levels, lines, grid_size)


def _contour_geojson(preview, crs):
    transform = Transformer.from_crs(_horizontal(crs), 4326, always_xy=True) if crs else None
    features = []
    for level, line in preview.lines:
        if transform:
            x, y = transform.transform(line[:, 0], line[:, 1], errcheck=True)
            line = np.column_stack((x, y))
        features.append({
            "type": "Feature",
            "properties": {"elevation": level},
            "geometry": {"type": "LineString", "coordinates": line.tolist()},
        })
    collection = {"type": "FeatureCollection", "features": features}
    if not crs:
        collection["coordinate_reference"] = "native; CRS unknown"
    return collection


def _write_png(path, preview):
    fig = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fill = ax.pcolormesh(preview.x, preview.y, preview.z, shading="nearest", cmap="terrain")
    if preview.lines:
        ax.add_collection(LineCollection([line for _, line in preview.lines],
                                         colors="#26332d", linewidths=0.7))
    ax.set(title="Topo Shrinko · Elevation preview", xlabel="X (source CRS)", ylabel="Y (source CRS)",
           xlim=(preview.x[0], preview.x[-1]), ylim=(preview.y[0], preview.y[-1]))
    ax.set_aspect("equal", adjustable="box")
    ax.ticklabel_format(useOffset=False)
    fig.colorbar(fill, ax=ax, label="Elevation (input units)")
    fig.savefig(path, dpi=140)


def preprocess(input_path: str | Path, output_dir: str | Path, *, grid_size: int = 64,
               levels: int = 8, elevation_field: str | None = None) -> dict:
    """Write the point-array, source metadata and contour preview. Return the metadata."""
    output_dir = Path(output_dir)
    filenames = ("points.npz", "metadata.json", "contour.geojson", "contour.png")
    for name in filenames:
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Choose a different --output-dir.")

    scan = load_scan(input_path, elevation_field)
    preview = make_preview(scan.points, grid_size, levels)
    contours = _contour_geojson(preview, scan.crs)
    if not scan.crs:
        scan.warnings.append("No CRS was provided. Contour coordinates use native XY, not standard WGS84 GeoJSON.")
    if not preview.lines:
        scan.warnings.append(
            "No contour lines were resolved on the preview grid. The retained elevations may be flat "
            "or the sampled footprint may be too narrow at this grid size."
        )
    metadata = {
        "schema_version": 1,
        "point_count": len(scan.points),
        "bounds": {"min": scan.points.min(axis=0).tolist(), "max": scan.points.max(axis=0).tolist()},
        "crs": scan.crs.to_string() if scan.crs else None,
        "crs_wkt": scan.crs.to_wkt() if scan.crs else None,
        "sources": scan.sources,
        "xml_metadata": scan.xml_metadata,
        "warnings": scan.warnings,
        "contour": {
            "grid_size": preview.grid_size,
            "levels": preview.levels.tolist(),
            "feature_count": len(contours["features"]),
            "coordinate_reference": "WGS84" if scan.crs else "native",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as stage:
        stage = Path(stage)
        np.savez_compressed(stage / "points.npz", points=scan.points, **scan.attributes)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
        (stage / "contour.geojson").write_text(json.dumps(contours, allow_nan=False) + "\n", encoding="utf-8")
        _write_png(stage / "contour.png", preview)
        for name in filenames:
            (stage / name).rename(output_dir / name)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A .laz or .las point cloud, or a ZIP of vector layers")
    parser.add_argument("--output-dir", type=Path, help="Output folder (default: INPUT_preprocessed beside the input)")
    parser.add_argument("--grid-size", type=int, default=64, help="Preview grid samples per axis, 8–512 (default: 64)")
    parser.add_argument("--levels", type=int, default=8, help="Number of contour levels, 1–50 (default: 8)")
    parser.add_argument("--elevation-field", help="ZIP attribute to use for elevation, case-insensitively")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input.with_name(f"{args.input.stem}_preprocessed")
    try:
        metadata = preprocess(args.input, output, grid_size=args.grid_size, levels=args.levels,
                              elevation_field=args.elevation_field)
    except (ValueError, OSError, EOFError, RuntimeError, ProjError, BadZipFile, laspy.errors.LaspyException) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Imported {metadata['point_count']:,} points and wrote "
          f"{metadata['contour']['feature_count']:,} contour lines to {output}.")
    for warning in metadata["warnings"]:
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
