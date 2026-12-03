# Example scan and outputs

This example uses the uploaded aerial scan of 5,026,219 LiDAR returns. The
checked-in STL shows the original single-pass drape.

| File | Contents |
| --- | --- |
| [scan.laz](scan.laz) | Original compressed LiDAR input. |
| [contour.png](contour.png) | Native-unit contour preview on a 256 × 256 grid. |
| [contour.geojson](contour.geojson) | 445 contour lines with WGS84 XY coordinates. |
| [surface.stl](surface.stl) | Shrink-wrap surface with 130,050 triangles and an open perimeter. |
| [surface_metadata.json](surface_metadata.json) | Mesh origin, metric bounds, and solver settings. |
| [surface-stl-preview.png](surface-stl-preview.png) | Orthographic render of a crop from the side-tightened STL. |

The scan declares EPSG:3857 with XY in metres. It does not declare an elevation
unit, so the preview labels elevations as source units and numeric conversions
assume metres. STL coordinates use metres relative to `mesh_origin`.

From the repository root, after installing the dependencies, run:

```sh
python lidar_preprocess.py examples/scan.laz --output-dir ./example_preprocessed
python lidar_surface.py ./example_preprocessed/points.npz --side-suction 0 --output-dir ./example_surface
```

Omit `--side-suction 0` when generating a new surface with side tightening.

To reproduce the orthographic preview with side tightening enabled:

```sh
python lidar_surface.py ./example_preprocessed/points.npz --output-dir ./example_side_wrap
python lidar_surface.py preview-stl ./example_side_wrap/surface.stl \
  --bounds 390 225 565 440 --output ./surface-stl-preview.png
```
