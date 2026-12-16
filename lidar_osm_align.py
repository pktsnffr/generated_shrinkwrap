"""Align a LiDAR scan, a GeoTIFF and OSM map evidence on the raster grid."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import laspy
import numpy as np
import rasterio
import shapely
from shapely.geometry import Point, LineString, Polygon, shape, mapping
from shapely.ops import polygonize, unary_union, transform as geom_transform
from shapely.strtree import STRtree
from collections import Counter
from datetime import datetime, timezone
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from pyproj import CRS, Transformer

KEYS = ('building', 'building:part', 'highway', 'railway', 'waterway', 'man_made', 'power', 'landuse', 'natural', 'amenity', 'bridge', 'tunnel', 'aeroway', 'barrier', 'water', 'leisure', 'public_transport', 'telecom', 'pipeline', 'historic', 'emergency', 'military', 'boundary', 'route', 'shop', 'office', 'craft', 'tourism', 'healthcare', 'emergency', 'historic', 'telecom', 'seamark:type', 'industrial')


def map_features(data):
    root = ET.fromstring(data)
    nodes = {n.attrib['id']: (float(n.attrib['lon']), float(n.attrib['lat'])) for n in root.findall('node')}
    ways = {w.attrib['id']: w for w in root.findall('way')}
    features = []
    skipped_relations = 0

    def way_coords(way):
        refs = [n.attrib['ref'] for n in way.findall('nd')]
        return [nodes[r] for r in refs] if len(refs) >= 2 and all(r in nodes for r in refs) else None

    for element in list(root):
        if element.tag not in ('node', 'way', 'relation'):
            continue
        tags = {t.attrib['k']: t.attrib['v'] for t in element.findall('tag')}
        if not any(k in tags for k in KEYS):
            continue
        if element.tag == 'node':
            geom = Point(nodes[element.attrib['id']])
        elif element.tag == 'way':
            coords = way_coords(element)
            if coords is None:
                continue
            is_area = len(coords) >= 4 and coords[0] == coords[-1] and (any(k in tags for k in ('building', 'building:part', 'landuse', 'natural', 'amenity', 'leisure')) or tags.get('area') == 'yes') and tags.get('area') != 'no'
            geom = Polygon(coords) if is_area else LineString(coords)
        else:
            if tags.get('type') not in ('multipolygon', 'boundary'):
                skipped_relations += 1
                continue
            rings = {'outer': [], 'inner': []}
            incomplete = False
            for member in element.findall('member'):
                role = member.get('role') or 'outer'
                if member.get('type') != 'way' or role not in rings or member.get('ref') not in ways:
                    incomplete = True
                    break
                coords = way_coords(ways[member.get('ref')])
                if not coords:
                    incomplete = True
                    break
                rings[role].append(LineString(coords))
            outer = list(polygonize(unary_union(rings['outer']))) if rings['outer'] else []
            inner = list(polygonize(unary_union(rings['inner']))) if rings['inner'] else []
            # Reject incomplete linework rather than silently fabricating partial areas.
            if incomplete or not outer or (rings['inner'] and not inner) or abs(unary_union(rings['outer']).length - unary_union([p.boundary for p in outer]).length) > 1e-9:
                skipped_relations += 1
                continue
            geom = unary_union(outer)
            if inner:
                geom = geom.difference(unary_union(inner))
        if geom.is_empty or not geom.is_valid:
            if element.tag == 'relation':
                skipped_relations += 1
            continue
        features.append({'type': 'Feature', 'id': element.tag + '/' + element.attrib['id'], 'properties': {'osm_type': element.tag, 'osm_id': element.attrib['id'], 'tags': tags}, 'geometry': mapping(geom)})
    return features, skipped_relations


def label(tags):
    # Preserve all tags in the feature table; this is just the preview label.
    if tags.get('highway') == 'footway' and tags.get('footway'):
        return 'highway=footway + footway=' + tags['footway']
    for k in ('building:part', 'building', 'highway', 'railway', 'waterway', 'bridge', 'tunnel', 'aeroway', 'power', 'man_made', 'barrier', 'amenity', 'landuse', 'natural', 'water', 'leisure', 'public_transport', 'telecom', 'pipeline', 'historic', 'emergency', 'military', 'boundary', 'route', 'shop', 'office', 'craft', 'tourism', 'healthcare', 'seamark:type', 'industrial'):
        if k in tags:
            return k + '=' + tags[k]
    return 'other'


def classify_points(las, las_crs, features, bbox, line_buffer, point_buffer):
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    zone = min(60, max(1, int((lon + 180) / 6) + 1))
    metric = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)
    to_metric = Transformer.from_crs(4326, metric, always_xy=True).transform
    px, py = Transformer.from_crs(las_crs, metric, always_xy=True).transform(np.asarray(las.x), np.asarray(las.y))
    points = shapely.points(px, py)
    tree = STRtree(points)
    point_indices, feature_indices = [], []
    for idx, feature in enumerate(features):
        geom = geom_transform(to_metric, shape(feature['geometry']))
        if geom.geom_type in ('LineString', 'MultiLineString'):
            geom = geom.buffer(line_buffer)
        elif geom.geom_type in ('Point', 'MultiPoint'):
            geom = geom.buffer(point_buffer)
        indices = tree.query(geom, predicate='intersects')
        point_indices.extend(indices.tolist())
        feature_indices.extend([idx] * len(indices))
    order = np.argsort(point_indices, kind='stable')
    points_index = np.asarray(point_indices, dtype=np.int64)[order]
    features_index = np.asarray(feature_indices, dtype=np.int32)[order]
    offsets = np.concatenate(([0], np.cumsum(np.bincount(points_index, minlength=len(points)), dtype=np.int64)))
    return offsets, features_index, metric.to_string()


def preview(output, raster, src, rows, cols, inside, offsets, matches, features):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    descriptions = list(src.descriptions)
    band = descriptions.index('idw') if 'idw' in descriptions else 0
    data = raster[band]
    fig, ax = plt.subplots(figsize=(12, 8))
    extent = (src.bounds.left, src.bounds.right, src.bounds.bottom, src.bounds.top)
    ax.imshow(data, extent=extent, cmap='Greys', origin='upper', alpha=.35)
    xs = src.transform.c + (np.arange(src.width) + .5) * src.transform.a
    ys = src.transform.f + (np.arange(src.height) + .5) * src.transform.e
    if src.transform.b == 0 and src.transform.d == 0 and data.count() and float(data.max()) > float(data.min()):
        cs = ax.contour(xs, ys, data, levels=10, colors='#666666', linewidths=.45, alpha=.7)
        ax.clabel(cs, fontsize=6, inline=True)
    names = [label(f['properties']['tags']) for f in features]
    # Most specific features first; each point retains all matches in the NPZ.
    priority = lambda name: (0 if 'footway=' in name else 1 if name.startswith(('building', 'bridge', 'waterway')) else 2 if name.startswith('highway') else 3, name)
    unique = sorted(set(names), key=priority)
    ranks = {name: i + 1 for i, name in enumerate(unique)}
    cell = np.zeros((src.height, src.width), dtype=np.int32)
    for i in np.flatnonzero((np.diff(offsets) > 0) & inside):
        rank = min(ranks[names[j]] for j in matches[offsets[i]:offsets[i+1]])
        r, c = rows[i], cols[i]
        if cell[r, c] == 0 or rank < cell[r, c]: cell[r, c] = rank
    present = sorted(set(cell.ravel()) - {0})
    colors = plt.get_cmap('gist_ncar', max(len(unique), 1))(np.arange(max(len(unique), 1)))
    shown = np.ma.masked_where(cell == 0, cell)
    if present:
        ax.imshow(shown, extent=extent, origin='upper', cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(.5, len(unique) + 1.5), len(unique)), interpolation='nearest', alpha=.85)
        ax.legend(handles=[Patch(color=colors[i-1], label=unique[i-1]) for i in present], fontsize=6, loc='center left', bbox_to_anchor=(1.01, .5), title='OSM point associations', title_fontsize=7)
    ax.set_title('LiDAR elevation contours with OSM classifications')
    ax.set_xlabel('Easting (raster CRS)'); ax.set_ylabel('Northing (raster CRS)')
    fig.text(.01, .01, '© OpenStreetMap contributors | Line and point associations use configurable proximity buffers', fontsize=7)
    fig.savefig(output / 'classified_contour.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    return Counter(names[j] for j in matches)


def run(laz, tif, output, osm_xml=None, line_buffer=2.0, point_buffer=1.0):
    if line_buffer <= 0 or point_buffer <= 0:
        raise ValueError("Association buffers must be positive metres")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    las = laspy.read(laz)
    las_crs = las.header.parse_crs()
    if las_crs is None:
        raise ValueError('LiDAR CRS is missing')
    with rasterio.open(tif) as src:
        if src.crs is None:
            raise ValueError('Raster CRS is missing')
        bbox = transform_bounds(src.crs, 'EPSG:4326', *src.bounds, densify_pts=21)
        if osm_xml:
            data = Path(osm_xml).read_bytes()
            osm_source = str(osm_xml)
        else:
            url = 'https://api.openstreetmap.org/api/0.6/map?' + urlencode({'bbox': ','.join(map(str, bbox))})
            with urlopen(Request(url, headers={'User-Agent': 'TopoShrinko/1.0 (geospatial research)'}), timeout=60) as response:
                data = response.read()
            osm_source = url
        (output / 'osm_raw.xml').write_bytes(data)
        features, relations = map_features(data)
        (output / 'osm_features.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': features}, allow_nan=False))
        tx = Transformer.from_crs(las_crs, CRS.from_user_input(src.crs), always_xy=True)
        x, y = tx.transform(np.asarray(las.x), np.asarray(las.y))
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        raster = src.read(masked=True)
        point_counts = np.zeros((src.height, src.width), dtype=np.uint32)
        np.add.at(point_counts, (rows[inside], cols[inside]), 1)
        arrays = {'lidar_point_count': point_counts}
        for key in KEYS:
            shapes = [(transform_geom('EPSG:4326', src.crs, f['geometry']), 1) for f in features if key in f['properties']['tags']]
            arrays['osm_' + key] = rasterize(shapes, out_shape=(src.height, src.width), transform=src.transform, fill=0, dtype='uint8') if shapes else np.zeros((src.height, src.width), dtype='uint8')
        np.savez_compressed(output / 'aligned_grid.npz', **arrays)
        offsets, matches, metric_crs = classify_points(las, las_crs, features, bbox, line_buffer, point_buffer)
        np.savez_compressed(output / 'classified_points.npz', points=np.column_stack((las.x, las.y, las.z)), classification=np.asarray(las.classification), osm_offsets=offsets, osm_feature_indices=matches)
        match_counts = preview(output, raster, src, rows, cols, inside, offsets, matches, features)
        descriptions = list(src.descriptions)
        comparison = {}
        if 'min' in descriptions and 'max' in descriptions:
            lo, hi = raster[descriptions.index('min')], raster[descriptions.index('max')]
            rr, cc = rows[inside], cols[inside]
            z = np.asarray(las.z)[inside]
            valid = ~np.ma.getmaskarray(lo)[rr, cc] & ~np.ma.getmaskarray(hi)[rr, cc]
            out = (z[valid] < np.asarray(lo)[rr[valid], cc[valid]] - 0.011) | (z[valid] > np.asarray(hi)[rr[valid], cc[valid]] + 0.011)
            comparison = {'points_in_valid_min_max_cells': int(valid.sum()), 'points_outside_raster_min_max_tolerance_0_011': int(out.sum()), 'note': 'Compares numerical values only; vertical datum and units must be verified.'}
        classes, counts = np.unique(np.asarray(las.classification), return_counts=True)
        summary = {'lidar': str(laz), 'raster': str(tif), 'osm_source': osm_source, 'osm_attribution': '© OpenStreetMap contributors, https://www.openstreetmap.org/copyright', 'osm_license': 'ODbL', 'raster_crs': src.crs.to_string(), 'transform': list(src.transform)[:6], 'shape_rows_columns': [src.height, src.width], 'raster_bands': descriptions, 'raster_nodata': src.nodata, 'osm_query_bbox_wgs84_west_south_east_north': bbox, 'point_count': len(las.points), 'points_inside_raster_bounds': int(inside.sum()), 'lidar_classes': {str(k): int(v) for k, v in zip(classes, counts)}, 'osm_feature_count': len(features), 'osm_features_by_tag': {k: sum(k in f['properties']['tags'] for f in features) for k in KEYS}, 'osm_relations_skipped': relations, 'processed_at_utc': datetime.now(timezone.utc).isoformat(), 'lidar_crs': las_crs.to_string(), 'point_association_crs': metric_crs, 'line_buffer_m': line_buffer, 'point_buffer_m': point_buffer, 'points_with_osm_matches': int(np.count_nonzero(np.diff(offsets))), 'osm_point_match_counts_by_preview_label': dict(match_counts), 'comparison': comparison, 'notes': ['OSM matches supplement the original LAS classification. Zero grid masks mean no rasterized mapped feature.', 'Incomplete and unsupported relations are retained in raw XML and counted as skipped. Proximity buffers do not establish road widths or vertical association.', 'Bounding-box overlap and elevation range agreement do not establish registration accuracy.', 'Raster grid distances may be distorted; reproject to a suitable local CRS for metric measurements.']}
        (output / 'alignment_metadata.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lidar'); p.add_argument('tif'); p.add_argument('--output-dir', required=True)
    p.add_argument('--line-buffer', type=float, default=2.0, help='Line association distance in ground metres (default 2)')
    p.add_argument('--point-buffer', type=float, default=1.0, help='Point association distance in ground metres (default 1)')
    p.add_argument('--osm-xml', help='Use a previously downloaded OSM map API XML response')
    args = p.parse_args()
    run(args.lidar, args.tif, args.output_dir, args.osm_xml, args.line_buffer, args.point_buffer)
