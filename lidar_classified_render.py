"""Render the actual binary STL triangles, colored by nearby classified LiDAR."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from lidar_surface import _preview_facets
from lidar_infrastructure import CATEGORIES


def render(stl, metadata, points_file, output, bounds=None, max_distance=10, vertical_exaggeration=1):
    if Path(output).exists(): raise ValueError('Output already exists')
    if max_distance <= 0 or vertical_exaggeration <= 0: raise ValueError('Distances and exaggeration must be positive')
    triangles, _ = _preview_facets(Path(stl), bounds)
    origin = np.array(json.loads(Path(metadata).read_text())['mesh_origin'])
    with np.load(points_file) as archive:
        points = archive['points']; classes = archive['infrastructure_class']
    if classes.shape != (len(points),): raise ValueError('Point classification length does not match points')
    center = triangles.mean(axis=1) + origin
    # Local selection keeps large point clouds manageable for cropped previews.
    lo, hi = center.min(axis=0), center.max(axis=0)
    near = ((points >= lo - max_distance) & (points <= hi + max_distance)).all(axis=1)
    if not near.any(): raise ValueError('No LiDAR points near the selected STL triangles')
    distance, indices = cKDTree(points[near]).query(center, distance_upper_bound=max_distance)
    codes = np.zeros(len(center), dtype=np.uint8)
    valid = np.isfinite(distance)
    codes[valid] = classes[near][indices[valid]]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1)
    light = np.array([.36, -.52, .77]); brightness = .62 + .38 * np.maximum(normals @ light / np.maximum(length * np.linalg.norm(light), 1e-12), 0)
    colors = np.array([to_rgba(CATEGORIES[int(c)][1]) for c in codes]); colors[:, :3] *= brightness[:,None]
    fig = Figure(figsize=(11, 7), facecolor='white'); FigureCanvasAgg(fig)
    ax = fig.add_axes((.02,.03,.75,.9), projection='3d'); ax.set_proj_type('ortho'); ax.view_init(elev=32, azim=-58); ax.set_axis_off()
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors='none', antialiaseds=False))
    low = triangles.min(axis=(0,1)); high = triangles.max(axis=(0,1)); span = high-low
    pad = max(span)*.02
    ax.set_xlim(low[0]-pad,high[0]+pad); ax.set_ylim(low[1]-pad,high[1]+pad); ax.set_zlim(low[2]-pad,high[2]+pad)
    ax.set_box_aspect((span[0],span[1], max(span[2]*vertical_exaggeration, max(span[:2])*.02)))
    handles = [Patch(facecolor=CATEGORIES[int(c)][1], label=CATEGORIES[int(c)][0]) for c in np.unique(codes)]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.78,.5), title='Surface category')
    fig.text(.04,.94,'Classified LiDAR shrink-wrap surface',fontsize=17,weight='bold')
    fig.text(.04,.90,f'STL triangles · vertical exaggeration {vertical_exaggeration:g}× · nearest return within {max_distance:g} m',fontsize=9)
    fig.text(.04,.025,'© OpenStreetMap contributors | Color is an XY/XYZ association, not STL material',fontsize=8)
    fig.savefig(output,dpi=160)
    return {CATEGORIES[int(c)][0]: int((codes == c).sum()) for c in np.unique(codes)}

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stl'); p.add_argument('surface_metadata'); p.add_argument('points'); p.add_argument('--output', required=True)
    p.add_argument('--bounds',type=float,nargs=4); p.add_argument('--max-distance',type=float,default=10); p.add_argument('--vertical-exaggeration',type=float,default=1)
    a=p.parse_args(); print(render(a.stl,a.surface_metadata,a.points,a.output,a.bounds,a.max_distance,a.vertical_exaggeration))
