# Topo Shrinko

Topo Shrinko imports aerial LiDAR, previews contours, and wraps the point cloud
from above with a continuous surface. Both stages use metric point arrays.

The [example data](examples/README.md) includes the test LAZ, its contour
exports, and the resulting shrink-wrap STL.

## Run preprocessing

Use Python 3.10 or later. From the repository checkout, create an environment
and install the dependencies:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python lidar_preprocess.py /path/to/aerial.laz --output-dir ./aerial_preview
```

Pass a local file path. LAZ is the primary input. Uncompressed LAS and ZIP
archives of shapefiles and GeoJSON layers are also supported. If you omit
`--output-dir`, the program creates an adjacent `<input-stem>_preprocessed`
directory. Use a fresh destination when repeating a run.

The preview defaults to 256 grid samples per axis and 8 elevation levels. Set
`--grid-size` (8–512) and `--levels` (1–50) to adjust it.

## Contour units for USGS scans

Contours default to `--units native`. The PNG uses the scan's horizontal
coordinates on its axes and the scan's elevation units on its color bar.
Use `--units m`, `--units ft` (international feet), or `--units us-ft` (US
survey feet) to choose a common unit for the preview and contour elevations.
For georeferenced GeoJSON, XY is always WGS84 longitude and latitude.

```sh
python lidar_preprocess.py /path/to/survey.laz --units ft --output-dir ./survey_preview
```

Topo Shrinko reads the embedded LAS/LAZ coordinate reference system (CRS).
The saved point cloud uses metres. For that array, projected data retains
its horizontal projection, with X and Y converted to metres as needed.
Geographic data is projected to a local metric CRS, typically UTM.

The vertical CRS or legacy GeoTIFF keys determine the elevation unit. If the
file omits a unit, the native preview preserves the input values and labels
them as source units. Metric conversions assume metres for missing unit
metadata and issue a warning. Supply `--z-unit` to specify the input
elevation unit, `--source-crs` to assign a missing horizontal CRS, or
`--xy-unit` to specify XY units for local data without a CRS. Elevation
conversion preserves the source vertical datum.

```sh
python lidar_preprocess.py /path/to/survey.laz --z-unit us-ft --units m --output-dir ./survey_metric
```

## ZIP archives

Shapefile sidecars (`.shx`, `.dbf`, `.prj`, and optional `.cpg`) are matched
to their `.shp` by name and directory. XML files are recorded as metadata.
GeoJSON uses WGS84 longitude and latitude unless it declares a named legacy CRS.

The importer uses geometry Z values or a numeric elevation attribute. Line and
polygon layers contribute their vertices when they carry elevations. Use
`--elevation-field FIELD` to choose a specific DBF or GeoJSON attribute. For
example:

```sh
python lidar_preprocess.py /path/to/survey.zip --elevation-field ELEV_FT --z-unit ft
```

Layers without elevations are skipped with a warning. An archive needs at least
one elevation-bearing layer. If layers declare different horizontal coordinate
systems, XY is converted to a common metric CRS. Supply projections consistently
and use the same elevation datum across layers. The `--z-unit` override applies
to all layers in the ZIP. Native previews use metres for axes whose source
layers use different coordinate systems or units.

## Output files

| File | Contents |
| --- | --- |
| `points.npz` | Float64 array `points` of shape `(N, 3)` in X, Y, Z order, in metres. LAS/LAZ also saves aligned `classification`, `return_number`, and `number_of_returns` arrays. |
| `metadata.json` | Point count, metric bounds, input and output CRS when available, Z conversion factors and assumptions, parsed XML, and contour settings. |
| `contour.geojson` | Elevation isolines with an `elevation_unit` property. Georeferenced XY coordinates use WGS84 longitude and latitude. Unknown-CRS scans export local XY and need a CRS before GIS use. |
| `contour.png` | Elevation and isoline preview with unit labels for the map axes and elevation legend. |

The preview retains the highest point per grid cell and interpolates linearly
inside the retained points' convex hull. It can bridge gaps and include canopy
and roofs. Flat scans produce a color preview with no isolines. The point array
preserves the full resolution of the usable input.

Python callers can import `load_scan` and access the array directly, or reload a
saved array with `numpy.load("aerial_preview/points.npz")["points"]`.

## Generate the shrink-wrap surface

```sh
python lidar_surface.py ./aerial_preview/points.npz --output-dir ./aerial_surface
```

The sheet starts at the highest selected return. Downward pull settles it
against the points while smoothing spreads sharp changes into nearby cells.
Each occupied cell keeps both of its triangles at or above its highest return.
The mesh fills the rectangular XY bounds, including unsampled areas, and has
an open outer edge. It represents one height for each XY location.

| Option | Default | Effect |
| --- | --- | --- |
| `--resolution` | `256` | Grid nodes per axis (2–1024). Higher values capture narrower features and create more triangles. |
| `--tension` | `1` | Resists changes in height between neighboring nodes. |
| `--stiffness` | `0.15` | Resists sharp bends. |
| `--stretch` | `0.02` | Pulls the sheet down into gaps. Zero leaves it flat at the highest return. |
| `--classes` | All returns | Limits the points used to specified LAS codes, such as `2` for ground or `2,5,6` for ground, high vegetation, and buildings. |

Tension, stiffness, and stretch are nonnegative relative weights. For a stable
comparison between settings, keep the resolution fixed. High returns affect
their whole grid cell, so larger cells can broaden narrow peaks.

| File | Contents |
| --- | --- |
| `surface.npz` | One-dimensional `x` and `y` axes and a `z[y, x]` array, all in metres. This grid is the input for future volume generation. |
| `surface.stl` | Binary STL of the upward-facing surface. Coordinates are in metres relative to `mesh_origin` in the metadata. Each cell is split from lower left to upper right. |
| `surface.png` | Top-down preview colored by surface elevation. |
| `surface_metadata.json` | Metric bounds, settings, point and triangle counts, STL origin, and solver convergence. |

Run both stages' regression tests with:

```sh
python -m unittest discover -s tests -v
```
