# Topo Shrinko

Topo Shrinko imports aerial LiDAR, previews contours, wraps the point cloud
from above, and exports the air above the wrap as a watertight STL. The surface
and volume stages use metre-based coordinates.

The [example data](examples/README.md) includes the test LAZ, its contour
exports, and the resulting shrink-wrap STL.

![Orthographic view of a small LiDAR surface crop with three raised structures and surrounding terrain](examples/surface-stl-preview.png)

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

The first pass drapes a sheet from above. The second pass adds grid nodes
across steep edges and pulls the raised shoulders toward nearby lower returns.
Each move is limited by the exact heights of the triangles at every input
point. The program checks all returns again against the saved grid and against
the STL's rounded vertices before exporting. When a class filter is used, only
the top drape follows the filter. Side suction still respects all returns.

The mesh fills the rectangular XY bounds and has an open outer edge. It
represents one height for each XY location. Multiple returns at the same XY
stay below the top face. Overhangs and undercuts cannot be reproduced by this
heightfield.

| Option | Default | Effect |
| --- | --- | --- |
| `--resolution` | `256` | Initial grid nodes per axis (2–1024). Side suction can add nodes near steep features, up to 1024 on either axis. |
| `--tension` | `1` | Resists changes in height between neighboring nodes. |
| `--stiffness` | `0.15` | Resists sharp bends. |
| `--stretch` | `0.02` | Pulls the sheet down into gaps. Zero leaves it flat at the highest return. |
| `--side-suction` | `0.75` | Side tightening strength from 0 to 1. Use 0 to run just the original top drape. |
| `--classes` | All returns | Guides the top drape with selected LAS codes, such as `2` for ground. With side suction enabled, excluded returns still constrain the final surface. |

Tension, stiffness, and stretch are nonnegative relative weights. For a stable
comparison between settings, keep the resolution fixed. Fine sides are limited
by the grid spacing and available returns.

| File | Contents |
| --- | --- |
| `surface.npz` | One-dimensional `x` and `y` axes and a `z[y, x]` array, all in metres. Axes can be unevenly spaced after side suction. This grid is the input for volume generation. |
| `surface.stl` | Binary STL of the upward-facing surface. Coordinates are in metres relative to `mesh_origin` in the metadata. Each cell is split from lower left to upper right. |
| `surface.png` | Top-down preview colored by surface elevation. |
| `surface_metadata.json` | Metric bounds, settings, point and triangle counts, STL origin, solver convergence, and side-pass clearance checks. |

### Preview the STL from an angle

```sh
python lidar_surface.py preview-stl ./aerial_surface/surface.stl \
  --bounds 390 225 565 440 --output ./aerial_surface/surface-stl-preview.png
```

The renderer reads the binary STL and draws its triangles with a three-quarter
orthographic camera. `--bounds` takes `XMIN YMIN XMAX YMAX` in local STL
metres and selects whole triangles inside that rectangle. Omit it to render a
small mesh in full. Larger meshes need a crop with at most 100,000 triangles.

## Generate the above-surface volume

```sh
python lidar_volume.py ./aerial_surface/surface.npz --clearance 10 --output-dir ./aerial_volume
```

`--clearance 10` places the flat lid 10 metres above the highest point of the
surface. To specify the overall cuboid height instead, use `--height` in
metres. Its reference is the lowest point of the surface, so the height must
exceed the surface's elevation range.

The air volume uses the surface's XY footprint. It is bounded by the wrapped
surface below, four vertical walls, and the flat lid. The volume uses the
projected grid distances in the input surface.

| File | Contents |
| --- | --- |
| `volume.stl` | Closed, outward-facing binary STL. Coordinates are in metres relative to `mesh_origin`. |
| `volume_metadata.json` | Lid elevation, clearance, geometry origin, triangle count, and air volume in cubic metres. `volume_m3` uses the full-precision grid. `stl_volume_m3` accounts for the STL's coordinate rounding. |

Run the regression tests with:

```sh
python -m unittest discover -s tests -v
```

December 5, 2026

## Classify LiDAR using a GeoTIFF and OpenStreetMap

```sh
python lidar_preprocess.py /path/to/scan.laz --output-dir ./scan_preprocessed
python lidar_osm_align.py /path/to/scan.laz /path/to/raster.tif --output-dir ./aligned
python lidar_surface.py ./scan_preprocessed/points.npz --output-dir ./scan_surface
```

Both inputs need a CRS. The alignment step queries the OpenStreetMap map API
for the TIF bounds; use `--osm-xml /path/to/osm_raw.xml` to repeat offline.
The map API supports small extents and may reject large or dense requests.

- `classified_points.npz` holds source-coordinate `points`, the original LAS
  `classification`, and a many-to-many mapping to the ordered features in
  `osm_features.geojson`. For point `i`, look up indices in
  `osm_feature_indices[osm_offsets[i]:osm_offsets[i+1]]`; each corresponding
  GeoJSON feature contains its OSM ID and full tags. Overlapping classifications
  are preserved, and an empty range means no match.
- `classified_contour.png` plots the TIF's `idw` band (or first band) as
  contours, with matched LiDAR cells colored by OSM type and subtype. A cell
  with multiple matches displays one prioritized label; all matches remain in
  the NPZ. The TIF must contain elevation values for these to be elevation contours.
- `aligned_grid.npz` contains point counts and OSM tag-key masks on the TIF
  grid; the input TIF remains the source of raster values.
- `alignment_metadata.json` records CRS, affine transform, source details,
  match counts, proximity distances and overlap checks. `osm_raw.xml` preserves
  the map API response.

Point associations are 2D: polygons use containment, lines use a 2 m buffer
and mapped points use a 1 m buffer in a local UTM CRS. Change the latter two
with `--line-buffer` and `--point-buffer`. These distances are association
rules, not mapped road widths; stacked roads, bridges, building footprints and
underground features can overlap ground returns in XY. The original LAS classes
are retained and are not rewritten as OSM types. Complete multipolygon and
boundary relations are supported; missing or unsupported relations are counted
as skipped and retained in raw XML. Feature tags such as `bridge`, `layer`,
`highway`, and `footway` remain available even when the preview shows only a
single label. The input TIF and LAS may have unknown vertical units and datums.
A shared grid alone does not measure physical alignment accuracy.

The pilot visualization is [classified contour](examples/classified-contour.png).
Its TIF is a six-band LiDAR elevation-statistics raster, not aerial imagery.
OSM data © OpenStreetMap contributors, available under the ODbL:
https://www.openstreetmap.org/copyright.
