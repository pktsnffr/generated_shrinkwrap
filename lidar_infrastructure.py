"""Assign broad surface categories using original LAS classes and OSM features."""
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer
from lidar_osm_align import classify_points, map_features

# Stable IDs, priority is explicit below. OSM is an XY association, not a 3D survey.
CATEGORIES = {0: ('unknown', '#b6bec6'), 1: ('ground', '#b59b78'),
              2: ('vegetation', '#409650'), 3: ('building', '#e77d38'),
              4: ('road / path', '#4d596b'), 5: ('water', '#3c8ec5'),
              6: ('bridge', '#b462bd'), 7: ('railway', '#d6ac35'),
              8: ('other structure', '#e6cb9d'), 9: ('noise', '#d84964')}


def osm_category(tags):
    if tags.get('bridge', 'no') not in ('no', 'false', '0') or tags.get('man_made') == 'bridge': return 6
    if any(tags.get(k) not in (None, 'no') for k in ('building', 'building:part')): return 3
    if tags.get('waterway') or tags.get('water') or tags.get('natural') in ('water', 'wetland'): return 5
    if tags.get('railway') and tags['railway'] not in ('abandoned', 'disused'): return 7
    if tags.get('highway'): return 4
    if tags.get('natural') in ('wood', 'scrub', 'tree', 'grassland') or tags.get('landuse') in ('forest', 'grass', 'meadow'): return 2
    if tags.get('man_made') or tags.get('power') or tags.get('aeroway'): return 8
    return 0


def fetch_map(bbox, source=None):
    if source is not None:
        data = Path(source).read_bytes()
        origin = str(source)
    else:
        if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 0.25:
            raise ValueError('OSM map API limit is 0.25 square degrees; use a smaller area or a local extract.')
        origin = 'https://api.openstreetmap.org/api/0.6/map?' + urlencode({'bbox': ','.join(map(str, bbox))})
        with urlopen(Request(origin, headers={'User-Agent': 'TopoShrinko/1.0 (https://github.com/pktsnffr/generated_shrinkwrap)'}), timeout=60) as response:
            data = response.read()
    root = ET.fromstring(data)
    if root.tag != 'osm': raise ValueError('OSM response is not map API XML')
    bounds = root.find('bounds')
    if bounds is not None:
        b = bounds.attrib
        if (bbox[0] < float(b['minlon']) - 1e-6 or bbox[1] < float(b['minlat']) - 1e-6 or
            bbox[2] > float(b['maxlon']) + 1e-6 or bbox[3] > float(b['maxlat']) + 1e-6):
            raise ValueError('OSM XML bounds do not cover the LiDAR extent')
    return data, origin


def classify_scan(scan, source=None, line_buffer=2.0, point_buffer=1.0):
    if scan.crs is None: raise ValueError('OSM classification requires a known LiDAR CRS')
    if 'classification_group' not in scan.attributes: raise ValueError('OSM classification requires LAS/LAZ classifications')
    if line_buffer <= 0 or point_buffer <= 0: raise ValueError('OSM association buffers must be positive')
    p = scan.points
    tx = Transformer.from_crs(scan.crs, 4326, always_xy=True)
    bbox = tx.transform_bounds(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max(), densify_pts=21)
    raw, origin = fetch_map(bbox, source)
    features, skipped = map_features(raw)
    proxy = SimpleNamespace(x=p[:, 0], y=p[:, 1])
    offsets, matches, metric = classify_points(proxy, scan.crs, features, bbox, line_buffer, point_buffer)
    # Strong LAS classes remain authoritative. Ground can be refined to a road or
    # railway; unclassified returns are not labeled as road or railway; ground under a building footprint remains ground. Unclassified
    # returns can inherit an OSM category, but a footprint does not prove height.
    groups = scan.attributes['classification_group']
    out = np.zeros(len(p), dtype=np.uint8)
    for las_group, category in ((1,1), (2,5), (3,6), (4,2), (5,3), (6,9), (7,8)):
        out[groups == las_group] = category
    from lidar_osm_3d import metres, tags_3d
    feature_cat = np.array([osm_category(f['properties']['tags']) for f in features], dtype=np.uint8)
    # Use ground returns inside each associated feature as an approximate base.
    # OSM heights are relative heights, never absolute elevations.
    all_positions = np.arange(len(matches), dtype=np.int64)
    point_ids = np.searchsorted(offsets, all_positions, side='right') - 1
    ground_mask = groups[point_ids] == 1
    ground_count = np.bincount(matches[ground_mask], minlength=len(features))
    ground_sum = np.bincount(matches[ground_mask], weights=p[point_ids[ground_mask], 2], minlength=len(features))
    base = np.divide(ground_sum, ground_count, out=np.full(len(features), np.nan), where=ground_count >= 3)
    heights = np.array([metres(f['properties']['tags'].get('height')) or np.nan for f in features])
    mins = np.array([metres(f['properties']['tags'].get('min_height')) or 0 for f in features])
    del all_positions, point_ids, ground_mask, ground_sum

    priorities = (8, 2, 5, 7, 4, 3, 6)
    for category in priorities:
        # Build point indices from CSR offsets once for this category.
        # searchsorted handles points with no associations and repeated offsets.
        positions = np.flatnonzero(feature_cat[matches] == category)
        if not len(positions): continue
        indices = np.searchsorted(offsets, positions, side='right') - 1
        allowed = ((groups[indices] == 0) & (category not in (4, 7))) | ((groups[indices] == 1) & (category in (4, 7)))
        # Apply vertical OSM bounds only to unclassified returns when a
        # LiDAR ground reference is available. Strong LAS classes are untouched.
        feature_ids = matches[positions]
        dz = p[indices, 2] - base[feature_ids]
        valid_base = np.isfinite(dz)
        inside_height = (~valid_base | ((dz >= mins[feature_ids] - 2.0) &
                         (~np.isfinite(heights[feature_ids]) | (dz <= heights[feature_ids] + 2.0))))
        allowed &= ((groups[indices] != 0) | inside_height)
        out[indices[allowed]] = category
    metadata = {'source': origin, 'bbox_wgs84': bbox, 'association_crs': metric,
                'line_buffer_m': line_buffer, 'point_buffer_m': point_buffer,
                'matched_points': int(np.count_nonzero(np.diff(offsets))), 'features': len(features),
                'skipped_relations': skipped, 'features_with_3d_tags': sum(any(k not in ('building', 'building:part') for k in tags_3d(f['properties']['tags'])) for f in features), 'height_check_grounded_features': int(np.isfinite(base).sum()), 'classes': {str(k): {'name': v[0], 'count': int(np.count_nonzero(out == k))} for k,v in CATEGORIES.items()},
                'attribution': '© OpenStreetMap contributors, https://www.openstreetmap.org/copyright',
                'note': '2D OSM associations refine but do not change original LAS classes. Footprints do not prove height or vertical correspondence.'}
    return out, offsets, matches, features, raw, metadata
