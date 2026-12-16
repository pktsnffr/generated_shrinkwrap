"""Import aerial LiDAR in metres and generate an elevation contour preview."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
from math import isclose
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import contourpy
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
import laspy
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
from numpy.typing import NDArray
from pyproj import CRS, Transformer, database
from pyproj.exceptions import ProjError
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError
import shapefile


XYZ = NDArray[np.float64]
CHUNK_SIZE = 1_000_000
DEFAULT_GRID_SIZE = 256
LENGTH_UNITS = {"m": ("metre", 1.0), "ft": ("foot", 0.3048), "us-ft": ("US survey foot", 1200 / 3937)}
CONTOUR_UNITS = ("native", *LENGTH_UNITS)
LAS_ATTRIBUTES = ("classification", "return_number", "number_of_returns")
# Group IDs are stable values in points.npz. Original LAS codes remain available.
CLASSIFICATION_GROUPS = {
    0: ("unclassified", "#a6a6a6"),
    1: ("ground", "#b57a46"),
    2: ("water", "#3b82b8"),
    3: ("bridge deck", "#a56bc1"),
    4: ("vegetation", "#57a35c"),
    5: ("building", "#dc8950"),
    6: ("noise", "#dd4160"),
    7: ("other", "#69798d"),
}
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
    local_xy_unit: str | None = None


@dataclass
class Preview:
    x: XYZ
    y: XYZ
    z: XYZ
    levels: XYZ
    lines: list[tuple[float, XYZ]]
    grid_size: int
    sample_indices: NDArray[np.intp]


@dataclass
class ContourUnits:
    x: str
    y: str
    z: str
    metres_per_z: float = 1.0
    metres_per_xy: float = 1.0
    transform: Transformer | None = None

    def xy(self, x: XYZ, y: XYZ) -> tuple[XYZ, XYZ]:
        if self.transform is not None:
            return self.transform.transform(x, y, errcheck=True)
        return x / self.metres_per_xy, y / self.metres_per_xy


def _source(name, kind, point_count, metadata):
    return {"name": name, "type": kind, "point_count": point_count, "metadata": metadata}


def _classification_groups(classification, las_version):
    """Map LAS codes to stable categories while preserving vendor-defined codes."""
    groups = np.full(classification.shape, 7, dtype=np.uint8)
    groups[np.isin(classification, (0, 1))] = 0
    groups[classification == 2] = 1
    groups[classification == 9] = 2
    groups[np.isin(classification, (3, 4, 5))] = 4
    groups[classification == 6] = 5
    groups[classification == 7] = 6
    # Codes 17 and 18 were user-definable before LAS 1.4.
    if las_version >= (1, 4):
        groups[classification == 17] = 3
        groups[classification == 18] = 6
    return groups


def _read_las(path: Path, source_crs: CRS | None, z_unit: str | None) -> Scan:
    warnings = []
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

        groups = _classification_groups(attributes["classification"], (header.version.major, header.version.minor))
        attributes["classification_group"] = groups
        attributes["noise_mask"] = groups == 6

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
        crs = _source_crs(header.parse_crs(), source_crs, metadata)
        _normalize_z(points, crs, z_unit, metadata, path.name, warnings, records)

    target = _metric_crs(crs, points) if crs else None
    if target is not None:
        _transform_xy(points, crs, target)
    return Scan(
        points, target,
        [_source(path.name, path.suffix[1:].upper(), len(points), metadata)],
        attributes, warnings=warnings,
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


def _crs_name(crs):
    if crs is None:
        return None
    # A close EPSG match can use a slightly different grid origin after unit conversion.
    authority = crs.to_authority(min_confidence=100)
    return ":".join(authority) if authority else crs.to_string()


def _source_crs(declared, fallback, metadata):
    crs = declared or fallback
    metadata["source_crs"] = _crs_name(crs)
    metadata["source_crs_wkt"] = crs.to_wkt() if crs else None
    metadata["source_crs_origin"] = "input" if declared else "override" if fallback else None
    return crs


def _height_axis(crs):
    return next((axis for axis in crs.axis_info if axis.direction in ("up", "down")), None)


def _geotiff_height_unit(records):
    # laspy's CRS parser reads the legacy horizontal keys but omits vertical keys.
    keys = {
        key.id: key.value_offset
        for record in records if record.user_id == "LASF_Projection" and record.record_id == 34735
        for key in getattr(record, "geo_keys", ())
        if key.tiff_tag_location == 0 and key.count == 1
    }
    if 4099 in keys:
        units = database.get_units_map(auth_name="EPSG", category="linear", allow_deprecated=True)
        for unit in units.values():
            if unit.code == str(keys[4099]):
                return unit.name, unit.conv_factor
        raise ValueError(f"Unknown GeoTIFF vertical unit {keys[4099]}. Supply --z-unit.")
    if 4096 in keys and 1024 <= keys[4096] <= 32766:
        vertical = CRS.from_epsg(keys[4096])
        if vertical.is_vertical:
            axis = _height_axis(vertical)
            if axis:
                return axis.unit_name, axis.unit_conversion_factor
    return None


def _normalize_z(points, crs, override, metadata, name, warnings, records=()):
    if override is not None:
        unit, factor = LENGTH_UNITS[override]
        origin = "override"
    else:
        axis = _height_axis(crs) if crs else None
        if axis:
            unit, factor = axis.unit_name, axis.unit_conversion_factor
            origin = "crs"
        elif geotiff_unit := _geotiff_height_unit(records):
            unit, factor = geotiff_unit
            origin = "geotiff"
        else:
            unit, factor = LENGTH_UNITS["m"]
            origin = "assumed"
            warnings.append(
                f"{name} has no declared elevation unit. Assuming metres for metric conversion. "
                "Use --z-unit to specify it."
            )
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f"Invalid elevation unit for {name}. Supply --z-unit.")
    if factor != 1:
        points[:, 2] *= factor
    metadata.update(source_z_unit=_unit_symbol(unit, factor), source_z_unit_name=unit,
                    z_to_meters=factor, z_unit_source=origin)


def _unit_symbol(name, factor):
    return next((key for key, (_, value) in LENGTH_UNITS.items() if isclose(value, factor, rel_tol=1e-12)), name)


def _metric_crs(crs, points):
    """Keep projected coordinates in the source projection, using metre axes."""
    horizontal = _horizontal(crs)
    if horizontal.is_projected:
        if all(axis.unit_conversion_factor == 1.0 for axis in horizontal.axis_info):
            return horizontal
        definition = horizontal.to_json_dict()
        projected = definition["source_crs"] if horizontal.is_bound else definition
        projected.pop("id", None)
        projected["name"] += " (metres)"
        for axis in projected["coordinate_system"]["axis"]:
            axis["unit"] = "metre"
        return CRS.from_json_dict(definition)

    # Choose a local metric projection from the center of the geographic tile.
    xy = points[:, :2]
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    longitude, latitude = Transformer.from_crs(horizontal, 4326, always_xy=True).transform(*center, errcheck=True)
    if latitude > 84 or latitude < -80:
        return CRS.from_epsg(32661 if latitude >= 0 else 32761)
    zone = min(60, max(1, int((longitude + 180) // 6) + 1))
    return CRS.from_epsg((32600 if latitude >= 0 else 32700) + zone)


def _transform_xy(points, source, target):
    horizontal = _horizontal(source)
    if horizontal.equals(target, ignore_axis_order=True):
        return
    transform = Transformer.from_crs(horizontal, target, always_xy=True)
    for start in range(0, len(points), CHUNK_SIZE):
        chunk = points[start:start + CHUNK_SIZE]
        chunk[:, 0], chunk[:, 1] = transform.transform(chunk[:, 0], chunk[:, 1], errcheck=True)


def _read_zip(path: Path, elevation_field: str | None, source_crs: CRS | None, z_unit: str | None) -> Scan:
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

            sources.append(_source(member.filename, kind, len(points), metadata))
            crs = _source_crs(crs, source_crs, metadata)
            if points:
                layers.append((member.filename, np.asarray(points, dtype=np.float64), crs, metadata))
            else:
                warnings.append(f"Skipped {member.filename} because it has no usable elevations.")

    if not layers:
        raise ValueError("No usable elevation points found in the ZIP. Supply Z coordinates or an elevation field.")

    reference = next((layer for layer in layers if layer[2] and layer[2].is_projected), layers[0])
    target = _metric_crs(reference[2], reference[1]) if reference[2] else None
    for name, points, crs, metadata in layers:
        if (target is None) != (crs is None):
            raise ValueError(
                "ZIP contains elevation layers with both known and missing coordinate systems. "
                "Supply the missing .prj or use --source-crs."
            )
        if target is not None:
            _transform_xy(points, crs, target)
        _normalize_z(points, crs, z_unit, metadata, name, warnings)
    points = layers[0][1] if len(layers) == 1 else np.concatenate([layer[1] for layer in layers])
    return Scan(points, target, sources, xml_metadata=xml_metadata, warnings=warnings)


def load_scan(path: str | Path, elevation_field: str | None = None, *,
              source_crs: str | CRS | None = None, z_unit: str | None = None,
              xy_unit: str | None = None) -> Scan:
    """Read an elevation file into a float64 (N, 3) array of XYZ metres."""
    path = Path(path)
    if z_unit is not None and z_unit not in LENGTH_UNITS:
        raise ValueError("Choose a Z unit of m, ft, or us-ft.")
    if xy_unit is not None and xy_unit not in LENGTH_UNITS:
        raise ValueError("Choose an XY unit of m, ft, or us-ft.")
    fallback = CRS.from_user_input(source_crs) if source_crs is not None else None
    suffix = path.suffix.lower()
    if suffix in {".laz", ".las"}:
        scan = _read_las(path, fallback, z_unit)
    elif suffix == ".zip":
        scan = _read_zip(path, elevation_field, fallback, z_unit)
    else:
        raise ValueError("Choose a .laz, .las, or .zip input file.")
    if xy_unit is not None:
        if scan.crs is not None:
            raise ValueError("--xy-unit applies only to inputs without a horizontal CRS.")
        scan.points[:, :2] *= LENGTH_UNITS[xy_unit][1]
        scan.local_xy_unit = xy_unit
    elif scan.crs is None:
        scan.warnings.append(
            "No horizontal CRS was provided. Assuming XY metres for metric conversion. "
            "Use --source-crs or --xy-unit to specify the input coordinates."
        )
    return scan


def make_preview(points: XYZ, grid_size: int = DEFAULT_GRID_SIZE, level_count: int = 8, *, cell_min: bool = False) -> Preview:
    """Interpolate cell-high points, or cell-low points for a ground seed."""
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

    highest = np.full(grid_size**2, np.inf if cell_min else -np.inf)
    for start in range(0, len(points), CHUNK_SIZE):
        chunk = points[start:start + CHUNK_SIZE]
        (np.minimum if cell_min else np.maximum).at(highest, cell_indices(chunk), chunk[:, 2])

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
    return Preview(x, y, z, levels, lines, grid_size, sample_indices.reshape(grid_size, grid_size))


def _contour_units(scan: Scan, mode: str) -> ContourUnits:
    if mode != "native":
        _, factor = LENGTH_UNITS[mode]
        return ContourUnits(mode, mode, mode, metres_per_z=factor, metres_per_xy=factor)

    sources = [source["metadata"] for source in scan.sources if source["point_count"]]
    z_units = [
        ("source" if source["z_unit_source"] == "assumed" else source["source_z_unit"], source["z_to_meters"])
        for source in sources
    ]
    z_unit, z_factor = z_units[0]
    if any(unit != z_unit or not isclose(factor, z_factor, rel_tol=1e-12) for unit, factor in z_units[1:]):
        z_unit, z_factor = "m", 1.0
        scan.warnings.append("Input layers use different elevation units. Using metres for contour elevations.")

    if scan.crs is None:
        xy_unit = scan.local_xy_unit or "source"
        xy_factor = LENGTH_UNITS[scan.local_xy_unit][1] if scan.local_xy_unit else 1.0
        return ContourUnits(xy_unit, xy_unit, z_unit, metres_per_z=z_factor, metres_per_xy=xy_factor)

    horizontals = [_horizontal(CRS.from_wkt(source["source_crs_wkt"])) for source in sources]
    native = horizontals[0]
    if not all(native.equals(other, ignore_axis_order=True) for other in horizontals[1:]):
        scan.warnings.append("Input layers use different horizontal CRSs. Using metres for the preview axes.")
        return ContourUnits("m", "m", z_unit, metres_per_z=z_factor)

    x_axis, y_axis = native.axis_info
    if x_axis.direction in ("north", "south") and y_axis.direction in ("east", "west"):
        x_axis, y_axis = y_axis, x_axis
    symbols = [
        _unit_symbol(axis.unit_name, axis.unit_conversion_factor) if native.is_projected else axis.unit_name
        for axis in (x_axis, y_axis)
    ]
    transform = None
    if not scan.crs.equals(native, ignore_axis_order=True):
        transform = Transformer.from_crs(scan.crs, native, always_xy=True)
    return ContourUnits(*symbols, z_unit, metres_per_z=z_factor, transform=transform)


def _contour_geojson(preview, crs, units: ContourUnits):
    transform = Transformer.from_crs(_horizontal(crs), 4326, always_xy=True) if crs else None
    features = []
    for level, line in preview.lines:
        if transform is not None:
            xy = transform.transform(line[:, 0], line[:, 1], errcheck=True)
        else:
            xy = units.xy(line[:, 0], line[:, 1])
        features.append({
            "type": "Feature",
            "properties": {"elevation": level / units.metres_per_z, "elevation_unit": units.z},
            "geometry": {"type": "LineString", "coordinates": np.column_stack(xy).tolist()},
        })
    collection = {"type": "FeatureCollection", "features": features}
    if not crs:
        collection["coordinate_reference"] = "local; CRS unknown"
        collection["coordinate_units"] = {"x": units.x, "y": units.y}
    return collection


def _write_png(path, preview, units: ContourUnits, crs=None):
    fig = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    grid = np.meshgrid(preview.x, preview.y) if units.transform is not None else (preview.x, preview.y)
    x, y = units.xy(*grid)
    fill = ax.pcolormesh(x, y, preview.z / units.metres_per_z, shading="nearest", cmap="terrain")
    if preview.lines:
        paths = [np.column_stack(units.xy(line[:, 0], line[:, 1])) for _, line in preview.lines]
        ax.add_collection(LineCollection(paths, colors="#26332d", linewidths=0.7))
    x_label, y_label, z_label = ("source units" if unit == "source" else unit for unit in (units.x, units.y, units.z))
    ax.set(title="Topo Shrinko · Elevation preview", xlabel=f"X ({x_label})", ylabel=f"Y ({y_label})",
           xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    ax.set_aspect("equal", adjustable="box")
    ax.ticklabel_format(useOffset=False)
    fig.colorbar(fill, ax=ax, label=f"Elevation ({z_label})")
    if crs is not None:
        annotate_geographic(ax,preview,crs)
    fig.savefig(path, dpi=140)


def annotate_geographic(ax, preview, crs):
    tx=Transformer.from_crs(crs,4326,always_xy=True)
    west,south=tx.transform(preview.x[0],preview.y[0])
    east,north=tx.transform(preview.x[-1],preview.y[-1])
    ax.text(.01,.99,f"SW: {south:.5f}°, {west:.5f}°\nNE: {north:.5f}°, {east:.5f}°\nlatitude, longitude (WGS84)",transform=ax.transAxes,va="top",fontsize=8,bbox=dict(facecolor="white",alpha=.85,edgecolor="none"))


def _classification_summary(scan):
    classification = scan.attributes.get("classification")
    if classification is None:
        return {"available": False, "reason": "no classification field"}

    groups = scan.attributes["classification_group"]
    codes, counts = np.unique(classification, return_counts=True)
    group_counts = np.bincount(groups, minlength=len(CLASSIFICATION_GROUPS))
    available = bool(np.any(groups != 0))
    return {
        "available": available,
        "reason": None if available else "all points are unclassified",
        "codes": {str(int(code)): int(count) for code, count in zip(codes, counts, strict=True)},
        "groups": {
            str(code): {"name": name, "point_count": int(group_counts[code])}
            for code, (name, _) in CLASSIFICATION_GROUPS.items()
        },
        "noise_point_count": int(group_counts[6]),
        "preview_method": "classification of the highest point in each occupied preview cell" if available else None,
    }


def _write_classification_png(path, preview, units: ContourUnits, groups, *, show_contours):
    indices = preview.sample_indices
    occupied = indices < len(groups)
    classes = np.zeros(indices.shape, dtype=np.uint8)
    classes[occupied] = groups[indices[occupied]]
    classes = np.ma.array(classes, mask=~occupied)

    fig = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    grid = np.meshgrid(preview.x, preview.y) if units.transform is not None else (preview.x, preview.y)
    x, y = units.xy(*grid)
    colors = [value[1] for value in CLASSIFICATION_GROUPS.values()]
    colormap = ListedColormap(colors)
    colormap.set_bad("white")
    ax.pcolormesh(x, y, classes, shading="nearest", cmap=colormap,
                  norm=BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors)))
    if show_contours and preview.lines:
        paths = [np.column_stack(units.xy(line[:, 0], line[:, 1])) for _, line in preview.lines]
        ax.add_collection(LineCollection(paths, colors="#26332d", linewidths=0.7))
    x_label, y_label = ("source units" if unit == "source" else unit for unit in (units.x, units.y))
    title = "Classification and elevation contours" if show_contours else "Highest-point classification"
    ax.set(title=title, xlabel=f"X ({x_label})", ylabel=f"Y ({y_label})",
           xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    ax.set_aspect("equal", adjustable="box")
    ax.ticklabel_format(useOffset=False)
    present = np.unique(classes.compressed())
    handles = [Patch(facecolor=CLASSIFICATION_GROUPS[int(code)][1],
                     label=CLASSIFICATION_GROUPS[int(code)][0].capitalize()) for code in present]
    ax.legend(handles=handles, title="LAS classification", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(path, dpi=140)


def preprocess(input_path: str | Path, output_dir: str | Path, *, grid_size: int = DEFAULT_GRID_SIZE,
               levels: int = 8, elevation_field: str | None = None, source_crs: str | CRS | None = None,
               z_unit: str | None = None, xy_unit: str | None = None, units: str = "native",
               osm: bool = False, osm_xml: str | Path | None = None,
               osm_line_buffer: float = 2.0, osm_point_buffer: float = 1.0,
               ms_buildings: bool = False, ms_index: str | Path | None = None,
               ms_cache: str | Path | None = None, classification_previews: bool = False,
               ms_allow_osm_fallback: bool = False, osm_optional: bool = False) -> dict:
    """Write the point-array, source metadata and contour preview. Return the metadata."""
    if units not in CONTOUR_UNITS:
        raise ValueError("Choose contour units of native, m, ft, or us-ft.")
    output_dir = Path(output_dir)
    scan = load_scan(input_path, elevation_field, source_crs=source_crs, z_unit=z_unit, xy_unit=xy_unit)
    classification = _classification_summary(scan)
    filenames = ("points.npz", "metadata.json", "contour.geojson", "contour.png")
    if osm or osm_xml is not None:
        filenames += ("osm_raw.xml", "osm_features.geojson")
    if ms_buildings:
        filenames += ("microsoft_buildings.geojson",)
        if classification_previews:
            filenames += ("building_topdown.png", "building_source.npz")
    if classification["available"] and classification_previews:
        filenames += ("classification_contour.png", "classification.png")
    for name in filenames:
        path = output_dir / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Choose a different --output-dir.")

    classification["previews_written"] = bool(classification_previews and classification["available"])
    if not classification["previews_written"]:
        classification["preview_method"] = None
    osm_result = None
    if osm or osm_xml is not None:
        from lidar_infrastructure import classify_scan
        try:
            osm_result = classify_scan(scan, osm_xml, osm_line_buffer, osm_point_buffer)
        except (OSError, EOFError) as exc:
            if not osm_optional or not ms_buildings:
                raise
            scan.warnings.append(f'OSM backup unavailable; continuing with Microsoft data: {exc}')
            filenames = tuple(n for n in filenames if n not in ('osm_raw.xml', 'osm_features.geojson'))
        if osm_result is not None:
            scan.attributes['infrastructure_class'] = osm_result[0]
            scan.attributes['osm_offsets'] = osm_result[1]
            scan.attributes['osm_feature_indices'] = osm_result[2]

    ms_result = None
    if ms_buildings:
        from lidar_ms_buildings import load_buildings, topdown_labels, INDEX_URL
        try:
            ms_features, ms_metadata = load_buildings(scan, index=ms_index or INDEX_URL, cache=ms_cache)
        except (OSError, EOFError) as exc:
            if not ms_allow_osm_fallback or osm_result is None:
                raise
            scan.warnings.append(f'Microsoft building data unavailable; using OSM fallback: {exc}')
            ms_features = []
            ms_metadata = {'source': 'Microsoft GlobalMLBuildingFootprints', 'error': str(exc),
                           'missing_quadkeys': [], 'feature_count': 0, 'fallback': 'OSM'}
        if ms_metadata['missing_quadkeys']:
            scan.warnings.append('No Microsoft catalog entry for queried tile(s): ' + ', '.join(ms_metadata['missing_quadkeys']) + '. Missing coverage is not evidence of no buildings.')
        categories, sources = topdown_labels(scan, ms_features, osm_result)
        scan.attributes['topdown_class'] = categories
        scan.attributes['topdown_building_source'] = sources
        values, counts = np.unique(sources, return_counts=True)
        ms_metadata['point_source_counts'] = {str(int(k)): int(v) for k,v in zip(values,counts)}
        ms_result = (ms_features, ms_metadata)

    preview = make_preview(scan.points, grid_size, levels)
    display = _contour_units(scan, units)
    contours = _contour_geojson(preview, scan.crs, display)
    if not preview.lines:
        scan.warnings.append(
            "No contour lines were resolved on the preview grid. The retained elevations may be flat "
            "or the sampled footprint may be too narrow at this grid size."
        )
    source_crs_names = {source["metadata"]["source_crs"] for source in scan.sources if source["point_count"]}
    metadata = {
        "schema_version": 3,
        "point_count": len(scan.points),
        "bounds": {"min": scan.points.min(axis=0).tolist(), "max": scan.points.max(axis=0).tolist()},
        "units": {"x": "m", "y": "m", "z": "m"},
        "source_crs": next(iter(source_crs_names)) if len(source_crs_names) == 1 else None,
        "source_xy_unit": scan.local_xy_unit,
        "crs": _crs_name(scan.crs),
        "crs_wkt": scan.crs.to_wkt() if scan.crs else None,
        "sources": scan.sources,
        "xml_metadata": scan.xml_metadata,
        "warnings": scan.warnings,
        "classification": classification,
        "infrastructure": osm_result[5] if osm_result else None,
        "microsoft_buildings": ms_result[1] if ms_result else None,
        "contour": {
            "grid_size": preview.grid_size,
            "levels": (preview.levels / display.metres_per_z).tolist(),
            "units": units,
            "axis_units": {"x": display.x, "y": display.y, "z": display.z},
            "elevation_unit": display.z,
            "feature_count": len(contours["features"]),
            "coordinate_reference": "WGS84" if scan.crs else "native",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as stage:
        stage = Path(stage)
        np.savez_compressed(stage / "points.npz", points=scan.points, **scan.attributes)
        if osm_result is not None:
            (stage / "osm_raw.xml").write_bytes(osm_result[4])
            (stage / "osm_features.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": osm_result[3]}), encoding="utf-8")
        if ms_result is not None:
            from lidar_ms_buildings import render_topdown
            (stage / "microsoft_buildings.geojson").write_text(json.dumps({"type":"FeatureCollection", "features":ms_result[0]},allow_nan=False),encoding="utf-8")
            if classification_previews:
                render_topdown(stage / "building_topdown.png", stage / "building_source.npz", scan, preview, display, ms_result[0], osm_result)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
        (stage / "contour.geojson").write_text(json.dumps(contours, allow_nan=False) + "\n", encoding="utf-8")
        _write_png(stage / "contour.png", preview, display, scan.crs)
        if classification["available"] and classification_previews:
            groups = scan.attributes["classification_group"]
            _write_classification_png(stage / "classification_contour.png", preview, display, groups,
                                      show_contours=True)
            _write_classification_png(stage / "classification.png", preview, display, groups,
                                      show_contours=False)
        for name in filenames:
            (stage / name).rename(output_dir / name)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A .laz or .las point cloud, or a ZIP of vector layers")
    parser.add_argument("--output-dir", type=Path, help="Output folder (default: INPUT_preprocessed beside the input)")
    parser.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE,
                        help=f"Preview grid samples per axis, 8–512 (default: {DEFAULT_GRID_SIZE})")
    parser.add_argument("--levels", type=int, default=8, help="Number of contour levels, 1–50 (default: 8)")
    parser.add_argument("--elevation-field", help="ZIP attribute to use for elevation, case-insensitively")
    parser.add_argument("--source-crs", help="Assign a CRS to sources without one, e.g. EPSG:26915")
    parser.add_argument("--units", choices=CONTOUR_UNITS, default="native",
                        help="Contour units (native by default, ft is international feet)")
    parser.add_argument("--z-unit", choices=LENGTH_UNITS, help="Input elevation unit override")
    parser.add_argument("--xy-unit", choices=LENGTH_UNITS, help="Input XY unit for data without a horizontal CRS")
    parser.add_argument("--osm", action="store_true", help="Fetch OSM once for the scan footprint")
    parser.add_argument("--osm-xml", type=Path, help="Reuse a saved OSM map API XML response; avoids network access")
    parser.add_argument("--osm-line-buffer", type=float, default=2.0, help="Line association distance in metres")
    parser.add_argument("--osm-point-buffer", type=float, default=1.0, help="Point association distance in metres")
    parser.add_argument("--ms-allow-osm-fallback", action="store_true", help="Use OSM when Microsoft data download fails")
    parser.add_argument("--classification-previews", action="store_true", help="Write classification and building overlay images")
    parser.add_argument("--microsoft-buildings", action="store_true", help="Find Microsoft building footprints covering the scan")
    parser.add_argument("--ms-index", help="Microsoft dataset-links.csv URL or local file (default: pinned current release)")
    parser.add_argument("--ms-cache", type=Path, help="Reusable cache for Microsoft index and downloaded tiles")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input.with_name(f"{args.input.stem}_preprocessed")
    try:
        metadata = preprocess(args.input, output, grid_size=args.grid_size, levels=args.levels,
                              elevation_field=args.elevation_field, source_crs=args.source_crs,
                              z_unit=args.z_unit, xy_unit=args.xy_unit, units=args.units,
                              osm=args.osm, osm_xml=args.osm_xml, osm_line_buffer=args.osm_line_buffer,
                              osm_point_buffer=args.osm_point_buffer, ms_buildings=args.microsoft_buildings,
                              ms_index=args.ms_index, ms_cache=args.ms_cache,
                              classification_previews=args.classification_previews,
                              ms_allow_osm_fallback=args.ms_allow_osm_fallback)
    except (ValueError, OSError, EOFError, RuntimeError, ProjError, BadZipFile, laspy.errors.LaspyException) as exc:
        parser.exit(1, f"Topo Shrinko: {exc}\n")
    print(f"Imported {metadata['point_count']:,} points and wrote "
          f"{metadata['contour']['feature_count']:,} contour lines to {output}.")
    for warning in metadata["warnings"]:
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
