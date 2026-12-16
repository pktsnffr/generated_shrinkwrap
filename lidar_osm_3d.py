"""Conservative LiDAR-supported refinement using Simple 3D Buildings tags."""
import json
import re
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
import shapely
from shapely.geometry import shape
from shapely.ops import transform as transform_geometry


def metres(value):
    """Parse OSM lengths in metres or explicit ft; reject levels and ambiguous text."""
    if value is None: return None
    m = re.fullmatch(r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(m|meter|metre|ft|feet)?\s*', str(value), re.I)
    if not m: return None
    result = float(m.group(1)) * (0.3048 if (m.group(2) or '').lower() in ('ft', 'feet') else 1)
    return result if np.isfinite(result) and result >= 0 else None


def tags_3d(tags):
    return {key: tags[key] for key in ('building', 'building:part', 'height', 'min_height', 'building:levels', 'building:min_level', 'roof:shape', 'roof:height', 'roof:levels', 'roof:orientation', 'roof:direction', 'roof:material') if key in tags}


def smooth_flat_roofs(surface, points, groups, features_path, crs, *, min_points=30):
    """Apply only LiDAR-supported flat roof targets without crossing any return.

    OSM identifies candidate footprints and flat roofs; heights are checked when
    independent local ground returns exist. A shallow plane is fit to upper
    non-ground returns; all mesh lowering is bounded by all input returns.
    """
    from lidar_surface import _triangle_contacts, _triangle_height, SIDE_CHUNK_SIZE, _certify_surface
    if crs is None: raise ValueError('OSM roof refinement needs preprocessing CRS metadata')
    if groups is None or len(groups) != len(points): raise ValueError('OSM roof refinement needs aligned LAS classification groups')
    data = json.loads(Path(features_path).read_text())
    if data.get('type') != 'FeatureCollection': raise ValueError('OSM features must be a GeoJSON FeatureCollection')
    transform = Transformer.from_crs(4326, CRS.from_user_input(crs), always_xy=True).transform
    x, y = surface.x, surface.y
    grid_x, grid_y = np.meshgrid(x, y)
    grid_points = shapely.points(grid_x.ravel(), grid_y.ravel())
    scan_xy = shapely.points(points[:, 0], points[:, 1])
    grid_spacing = max(float(np.max(np.diff(x))), float(np.max(np.diff(y))))
    summary = {'method': 'lidar-constrained OSM flat-roof planes', 'features_examined': 0, 'features_applied': 0, 'vertices_lowered': 0, 'skipped': {}, 'features': []}
    def skip(reason): summary['skipped'][reason] = summary['skipped'].get(reason, 0) + 1
    _certify_surface(surface, points)
    for feature in data.get('features', []):
        tags = feature.get('properties', {}).get('tags', {})
        if tags.get('roof:shape', '').lower() != 'flat' or not any(tags.get(k) not in (None, 'no') for k in ('building', 'building:part')): continue
        summary['features_examined'] += 1
        geom = transform_geometry(transform, shape(feature['geometry']))
        if geom.geom_type not in ('Polygon', 'MultiPolygon') or not geom.is_valid:
            skip('invalid geometry'); continue
        interior = geom.buffer(-1.5 * grid_spacing)
        if interior.is_empty:
            skip('footprint too small for grid'); continue
        nodes = shapely.intersects(interior, grid_points).reshape(surface.z.shape)
        if nodes.sum() < 4:
            skip('too few interior nodes'); continue
        inside = shapely.intersects(geom, scan_xy)
        usable = inside & np.isin(groups, (0, 5))
        returns = points[usable]
        if len(returns) < min_points:
            skip('insufficient roof returns'); continue
        upper = returns[returns[:, 2] >= np.quantile(returns[:, 2], .65)]
        if len(upper) < min_points:
            skip('insufficient upper returns'); continue
        center = np.median(upper[:, :2], axis=0)
        design = np.column_stack((upper[:, :2] - center, np.ones(len(upper))))
        if np.linalg.matrix_rank(design) < 3:
            skip('degenerate returns'); continue
        plane, *_ = np.linalg.lstsq(design, upper[:, 2], rcond=None)
        residual = upper[:, 2] - design @ plane
        if np.linalg.norm(plane[:2]) > .15 or np.quantile(np.abs(residual), .9) > .5:
            skip('LiDAR does not support a flat roof'); continue
        height = metres(tags.get('height'))
        min_height = metres(tags.get('min_height'))
        if tags.get('min_height') is not None and (min_height is None or min_height > 0):
            skip('raised or ambiguous building part'); continue
        # Ground inside or near the footprint provides an independent height check.
        ground = points[(groups == 1) & shapely.intersects(geom.buffer(3 * grid_spacing), scan_xy), 2]
        if height is not None and len(ground) >= 10:
            observed = float(np.median(upper[:, 2]) - np.median(ground))
            if abs(height - observed) > max(3.0, .25 * height):
                skip('OSM height conflicts with LiDAR'); continue
        # Never use an OSM numeric height to replace LiDAR elevations.
        target = plane[0]*(grid_x-center[0]) + plane[1]*(grid_y-center[1]) + plane[2] + max(0, np.quantile(residual, .99))
        goal = np.where(nodes, np.minimum(surface.z, target), surface.z).ravel()
        original = surface.z.copy()
        heights = surface.z.ravel().copy()
        colors = ((np.indices(surface.z.shape).sum(axis=0)) % 3).ravel()
        for color in (0, 1, 2, 2, 1, 0):
            drop = np.maximum(heights - goal, 0)
            active = colors == color
            if not np.any(drop[active]): continue
            for start in range(0, len(points), SIDE_CHUNK_SIZE):
                chunk = points[start:start + SIDE_CHUNK_SIZE]
                indices, weights, first = _triangle_contacts(x, y, chunk[:, :2])
                idx = (color - first) % 3
                vertex = np.choose(idx, indices); weight = np.choose(idx, weights)
                slack = np.maximum(_triangle_height(heights, indices, weights) - chunk[:, 2], 0)
                blocked = weight * drop[vertex] > slack
                np.minimum.at(drop, vertex[blocked], slack[blocked] / weight[blocked])
            heights[active] -= drop[active]
        candidate = heights.reshape(surface.z.shape)
        plane_grid = plane[0]*(grid_x-center[0]) + plane[1]*(grid_y-center[1]) + plane[2]
        before = float(np.std((original-plane_grid)[nodes])); after = float(np.std((candidate-plane_grid)[nodes]))
        lowered = int(np.count_nonzero(original - candidate > 1e-8))
        if not lowered or after >= before:
            skip('no safe improvement'); continue
        surface.z[:] = candidate
        summary['features_applied'] += 1; summary['vertices_lowered'] += lowered
        summary['features'].append({'id': feature.get('id'), 'roof_returns': len(upper), 'plane_residual_std_before_m': before, 'plane_residual_std_after_m': after, 'osm_tags': tags_3d(tags), 'height_check': 'passed' if height is not None and len(ground) >= 10 else 'not available'})
    grid_clearance, stl_clearance, lift = _certify_surface(surface, points)
    summary.update({'minimum_clearance_m': grid_clearance, 'stl_minimum_clearance_m': stl_clearance, 'rounding_lift_m': lift})
    return summary
