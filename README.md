# Topo Shrinko

Topo Shrinko imports aerial LiDAR and generates a surface STL and a closed
air-volume STL. When Microsoft or OSM footprints are available, the surface
uses footprint-aligned vertical building walls with heights supported by LiDAR.
The surface and volume stages use metre-based coordinates.

The [example data](examples/README.md) includes the test LAZ, its contour
exports, and the resulting shrink-wrap STL.

![Orthographic view of a small LiDAR surface crop with three raised structures and surrounding terrain](examples/surface-stl-preview.png)

## Generate a footprint-guided surface and volume

Install `requirements.txt`, then run:

```sh
python lidar_pipeline.py /path/to/scan.laz --ms-cache ./building-cache \
  --output-dir ./model --render --difference-map
```

By default the pipeline fetches Microsoft Global ML Building Footprints and
OSM data for the scan location, builds the surface and an air volume with 10 m
clearance, and omits classification images. The Microsoft tile can be hundreds
of megabytes; `--ms-cache` reuses downloads, and `--osm-xml` reuses an OSM
snapshot. If Microsoft download fails, the pipeline warns and uses OSM as a
backup. If live OSM access fails but Microsoft succeeds, the pipeline continues
with Microsoft data and warns that OSM fallback was unavailable. `--classification-previews` opts in to classification images and the
building overlay; `--render` produces the 3D STL preview and automatically crops
large meshes to keep rendering practical. Use `--render-bounds XMIN YMIN XMAX
YMAX` to select a crop in STL-local metres. The main outputs are
`model/surface/surface.stl` and `model/volume/volume.stl`. The [3D example
preview](examples/footprint-guided-surface.png) shows a crop of the earlier
LiDAR scan using Microsoft footprints; OSM © OpenStreetMap contributors.

The scan must contain classified ground points for the footprint path. It uses
Microsoft footprint edges first and only disjoint OSM building footprints as
fallback. It estimates ground from LiDAR ground points; a building needs at
least four non-ground, non-noise, non-vegetation LiDAR returns at least 2 m
above that ground, spanning at least 5% of the footprint bounding box. A flat
roof is set to the maximum qualifying return, and its footprint edges become
vertical walls. Polygons touching the scan boundary, overlapping selected
footprints or lacking enough LiDAR support are skipped and recorded in surface
metadata. Outside supported footprints, non-noise LiDAR returns, including
vegetation and unlisted features, constrain an adaptive terrain triangulation.
Local high returns seed vertices and the mesh is refined or raised to cover the
remaining returns while preserving the building boundaries. The ground seed uses
the lowest classified-ground return in each coarse cell to reduce filling of
depressions; all non-noise returns remain constraints on the final surface.
These steps alter geometry, not the source LiDAR classification. This can require
many more triangles and still interpolates between observations. To prevent STL
float32 rounding from moving a wall across a nearby return, each footprint may
be expanded by at most 1 mm; the code chooses an offset with as few nearby
returns as possible and reports the offsets and any remaining boundary conflicts
in surface metadata. The air volume is checked for closed, consistently wound
edges. The surface metadata also reports generated roof, wall, and
terrain/other-feature triangle counts; those counts are not point classifications.

`--difference-map` compares every input return with the actual exported STL at
the same XY coordinate and writes a map, a gridded summary, per-point signed
differences and statistics in `model/difference/`. The left map panel highlights
returns above the STL, which can indicate lost features; the right panel shows
returns below the top surface. Returns below a roof, wall hits, and vegetation
under a canopy can legitimately fall below the top surface, so neither panel is
a 3D nearest-distance or completeness measurement. Classified noise is omitted
from the map and summary but remains in the per-point file, aligned by input
point index. White map cells have no matched non-noise returns, and color scales
are clipped to the 99th percentile of populated cells. You can also run
`python lidar_difference.py points.npz surface.stl surface_metadata.json
--output-dir comparison` using matching inputs from an existing run.

The [uploaded ground-only scan difference map](examples/lidar-difference-uploaded.png)
and [building-rich example difference map](examples/lidar-difference-building.png)
show both sides of the comparison. On the ground-only scan 40,163 of 669,010
non-noise returns were more than 1 m below the top surface, despite no returns
more than 10 cm above it. A second uploaded scan produced 16 Microsoft-guided
buildings; its [difference map](examples/lidar-difference-new-scan.png) and
[3D surface](examples/lidar-new-scan-surface.png) show the surrounding features.
In the earlier building-rich example, many returns below the
top surface include ground beneath roofs; other gaps can be overwrap. The
[building-rich 3D crop](examples/lidar-retained-surface.png) shows that retaining
nearby returns can still produce irregular triangles next to building walls.

This remains a simplified top surface: its flat roofs and interpolation can
overwrap lower returns, and it cannot reconstruct overhangs, undersides or
individual features hidden by another surface at the same XY. Unclassified
returns may include objects other than roofs. Microsoft/OSM footprints can be
offset or outdated; the result is not an independently verified reconstruction.
Review the difference map and unmatched-point count. The scan's XY projection
and vertical units/datum must be suitable before interpreting sizes or air
volumes.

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
| `points.npz` | Float64 array `points` of shape `(N, 3)` in X, Y, Z order, in metres. LAS/LAZ also saves aligned `classification`, `classification_group`, `noise_mask`, `return_number`, and `number_of_returns` arrays. |
| `metadata.json` | Point count, metric bounds, input and output CRS, classification counts, Z conversion factors and assumptions, parsed XML, and contour settings. |
| `contour.geojson` | Elevation isolines with an `elevation_unit` property. Georeferenced XY coordinates use WGS84 longitude and latitude. Unknown-CRS scans export local XY and need a CRS before GIS use. |
| `contour.png` | Elevation and isoline preview with unit labels for the map axes and elevation legend. |
| `classification_contour.png` | Highest-point classifications and contours when `--classification-previews` is requested. |
| `classification.png` | Highest-point classification map when `--classification-previews` is requested. |

The preview retains the highest point per grid cell and interpolates linearly
inside the retained points' convex hull. It can bridge gaps and include canopy
and roofs. Flat scans produce a color preview with no isolines. The point array
preserves the full resolution of the usable input.

For LAS and LAZ, `classification` retains each original LAS classification
code. `classification_group` provides aligned, stable categories for future
structure-aware processing. The group IDs are 0 for unclassified, 1 for ground,
2 for water, 3 for bridge deck, 4 for vegetation, 5 for building, 6 for noise,
and 7 for other codes. LAS 1.4 codes 17 and 18 are bridge deck and high noise.
In older LAS versions those codes are user-defined and belong to the other
group. Low, medium, and high vegetation are grouped together. Original codes
remain available when finer distinctions are needed.

The boolean `noise_mask` identifies low noise (code 7) and, in LAS 1.4 or
later, high noise (code 18). `metadata.json` reports counts by original code
and group. Noise points remain in the saved points and elevation previews,
so callers can examine or filter them in a separate validation step without
changing the existing extraction and wrapping behavior. For example:

```python
with numpy.load("aerial_preview/points.npz") as scan:
    bridge_points = scan["points"][scan["classification_group"] == 3]
    noise_points = scan["points"][scan["noise_mask"]]
```

Each colored preview cell uses the category of the highest return assigned to
that cell. Empty cells stay blank, and categories are not interpolated. A
feature can be hidden by a higher return in the same cell, so the previews do
not replace the full point data. ZIP inputs and LAS/LAZ containing only codes 0
and 1 use the elevation-only preview. The existing surface generator can filter
original LAS codes with `--classes`; the grouped categories prepare the data
for other wrapping procedures.

Python callers can import `load_scan` and access the array directly, or reload a
saved array with `numpy.load("aerial_preview/points.npz")["points"]`.

## Overlay contours on a terrain GeoTIFF

The separate terrain preview accepts a LiDAR scan and a georeferenced elevation
raster. Install the optional raster dependency, then run:

```sh
python -m pip install -r requirements-terrain.txt
python lidar_terrain.py /path/to/aerial.laz /path/to/terrain.tif --output-dir ./terrain_preview
```

The command reprojects the raster to the LiDAR preview grid and uses bilinear
resampling. Both inputs need a horizontal CRS. Use `--source-crs` to assign
one to a LiDAR scan without a CRS. The raster must contain valid data within
the LiDAR footprint. Missing raster cells remain missing instead of being
filled with elevation values.

For a multiband raster the command selects a band named `idw`, then `mean`.
Use `--band N` to select a different one-based band index. A single-band raster
is selected automatically. Other multiband rasters require `--band`. The
selected band should represent terrain elevations. Scale and offset metadata
are applied to the raster values. Raster vertical units are recorded when
provided and otherwise remain unspecified.

| File | Contents |
| --- | --- |
| `terrain_contour.png` | LiDAR elevation heatmap and contours over a grayscale view of the terrain raster. |
| `terrain.npz` | One-dimensional `x` and `y` axes and aligned `lidar_z` and `terrain` grids. X, Y, and LiDAR Z use metres; terrain values use the raster band's units. Missing grid values are NaN. |
| `terrain_metadata.json` | Raster CRS, bounds, dimensions, band descriptions, units, nodata, scales and offsets, selected band, and preview coverage. |

The TIFF and LiDAR may have different horizontal coordinate systems. The plot
compares their locations, and does not convert between vertical datums. The
terrain preview is optional and the existing preprocessing command remains
available independently.

## Generate the shrink-wrap surface

```sh
python lidar_surface.py ./aerial_preview/points.npz --output-dir ./aerial_surface
```

Without footprint data, the first pass drapes a sheet from above. The second pass adds grid nodes
across steep edges and pulls the raised shoulders toward nearby lower returns.
Each move is limited by the exact heights of the triangles at every input
point. The program checks all returns again against the saved grid and against
the STL's rounded vertices before exporting. When a class filter is used, only
the top drape follows the filter. Side suction still respects all returns.

When preprocessed Microsoft or OSM footprint files are present, the default
surface uses LiDAR-supported footprint geometry as described above. The
legacy drape is used when no footprints are present, when `--classes` is
specified, or with `--osm-refine`. It is a single-height field that cannot
represent vertical walls, overhangs or undercuts. The footprint surface has an
open outer perimeter and explicit vertical walls but still cannot model
undercuts or multiple building levels.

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
surface below, vertical perimeter walls, and the flat lid. Both the legacy grid
and footprint-constrained surface archives are supported. The volume uses the
projected distances in the input surface.

| File | Contents |
| --- | --- |
| `volume.stl` | Closed, outward-facing binary STL. Coordinates are in metres relative to `mesh_origin`. |
| `volume_metadata.json` | Lid elevation, clearance, geometry origin, triangle count, and air volume in cubic metres. `volume_m3` uses the full-precision grid. `stl_volume_m3` accounts for the STL's coordinate rounding. |

Run the regression tests with:

```sh
python -m unittest discover -s tests -v
```

December 5, 2026

## Infrastructure classification and colored STL preview

OSM support is optional in the main preprocessing step. For a small scan,
fetch the map once, then generate the normal surface from the same points:

```sh
python lidar_preprocess.py /path/to/scan.laz --osm --classification-previews --output-dir ./scan_preprocessed
python lidar_surface.py ./scan_preprocessed/points.npz --output-dir ./scan_surface
python lidar_classified_render.py ./scan_surface/surface.stl \
  ./scan_surface/surface_metadata.json ./scan_preprocessed/points.npz \
  --output ./classified-surface.png --bounds 390 225 565 440
```

Remove `--bounds` for an STL with at most 100,000 triangles; bounds are local
STL coordinates. For a crop of the supplied original example scan, see the
[classified 3D STL render](examples/classified-surface.png). A second
[render](examples/classified-ground-surface.png) shows the collocated
LiDAR/TIF sample, which contains ground and noise classes but no building or
vegetation classes. These are rendered STL triangles, with colors assigned for
the image; STL does not store these classifications as materials. The nearest
3D LiDAR return within 10 m supplies a triangle color; more distant triangles
are unknown. Change this limit with `--max-distance` and optionally set
`--vertical-exaggeration` (the example uses 1.5×). Render colors are an
approximation, especially on steep or interpolated faces.

Preprocessing uses one OSM map API request for the entire scan extent. The
server's small-area limit applies; large scans need a suitable local extract.
It saves `osm_raw.xml`, and `--osm-xml /path/to/osm_raw.xml` reuses that data
without a network request. Reuse a covering extract for multiple runs; data
are a snapshot and do not update automatically. A bounds element, when present,
is checked against the scan. Both the LAS/LAZ and its CRS are required. Set
`--osm-line-buffer` and `--osm-point-buffer` in metres (defaults 2 and 1) to
control proximity matching. Polygons use containment.

`points.npz` contains the original `classification` and `classification_group`
plus `infrastructure_class`, with stable values 0 unknown, 1 ground, 2
vegetation, 3 building, 4 road/path, 5 water, 6 bridge, 7 railway, 8 other
structure, and 9 noise. Strong LAS classes retain precedence. Ground can be
refined to road/path or railway, while ground under a building footprint stays
ground; unclassified points can use OSM building, bridge, water, vegetation or
other structure categories. An OSM footprint is an XY association and does not
by itself establish an object's height or vertical layer. Sidewalks are grouped
with roads/paths. Full OSM tags and IDs are retained in `osm_features.geojson`;
for point `i`, indices into that file's feature list are in
`osm_feature_indices[osm_offsets[i]:osm_offsets[i+1]]`. `metadata.json`
records class counts, source, association distances and skipped relations.
Incomplete and unsupported relations remain in the raw XML. The original LAS
classes and all overlapping feature matches remain available.

To inspect a collocated GeoTIFF alongside the same OSM data, the separate
`lidar_osm_align.py` command remains available; use `--osm-xml` to reuse the
saved response. It writes raster-aligned masks and a contour. The TIF must
contain elevation data for its contours to represent elevation.

OSM data © OpenStreetMap contributors, available under the ODbL:
https://www.openstreetmap.org/copyright.

## Optional OSM 3D roof refinement

After preprocessing with `--osm` or `--osm-xml`, the surface command can use
[OSM Simple 3D Buildings tags](https://wiki.openstreetmap.org/wiki/3D_tagging):

```sh
python lidar_surface.py ./scan_preprocessed/points.npz --osm-refine \
  --resolution 128 --side-suction 0 --output-dir ./refined_surface
```

The preprocessed `osm_features.geojson` and `metadata.json` must remain beside
`points.npz`. The optional step looks for `building` or `building:part` with
`roof:shape=flat`. It fits a shallow plane to upper LiDAR returns, verifies
support and checks a parseable OSM `height` against local LiDAR ground when
available. It rejects raised `min_height` parts, unsupported, small, noisy or
conflicting features. It only lowers interior grid vertices when the exact
triangle heights remain above all contact returns, and keeps a change only if
its roof plane residual variation decreases. It verifies both full-precision
and rounded STL clearance; results and skipped reasons are in
`surface_metadata.json`. Numeric OSM heights never replace scan elevations.
If `--classes` is used, side suction must remain enabled so all returns constrain
refinement. For classification, parseable `height` and `min_height` can bound
unclassified points when enough LiDAR ground returns provide a local base;
strong LAS classes remain unchanged. Other 3D tags are preserved, not converted
into invented heights or roof geometry.

A lower `--resolution` yields fewer triangles but can smooth away real detail;
this is grid simplification, not adaptive mesh decimation. The shrink-wrap is a
single-valued heightfield and cannot represent walls, overhangs or underpasses.
It envelopes the returns and is not a guarantee of accurate surface geometry.
The included original scan has one explicit flat roof: at 128 nodes per axis its
footprint was too narrow to refine safely; at 256 nodes, LiDAR did not meet the
flat-plane threshold. Thus the example does **not** establish an OSM smoothing
gain. The 128-node run generated 32,258 triangles versus 130,050 at 256 nodes
(with side suction off); its [colored STL preview](examples/osm-3d-simplified.png)
is an illustration of resolution reduction, not an accuracy benchmark. Validate
with independent surfaces or held-out LiDAR. Elevation unit, datum, temporal and
horizontal alignment must be checked before relying on height comparisons.

See [open 3D data options](docs/open-3d-data.md) for candidate complementary
sources and their limitations.

## Microsoft building footprints in the top-down view

Preprocessing can automatically locate Microsoft Global ML Building Footprints
using the scan's coordinates and the dataset's level-9 quadkey index:

```sh
python lidar_preprocess.py scan.laz --osm --microsoft-buildings --classification-previews \
  --ms-cache ./building-cache --output-dir ./scan_preprocessed
```

`--osm` is optional; use `--osm-xml` to reuse an OSM snapshot. The Microsoft
step downloads the catalog and **all indexed partitions** for intersecting
quadkeys, then filters polygons to the scan bounds. A 100 m search margin can
include an adjacent tile when a scan is near a tile edge. Downloads are cached
by URL when `--ms-cache` is supplied; partitions may be hundreds of megabytes.
Omitting the cache uses temporary files. Excessively large areas, unknown CRSs,
wrapping geographic bounds or unsupported polar latitudes are rejected.
`--ms-index` accepts a local `dataset-links.csv` or HTTPS catalog URL; the
default is pinned to Microsoft's 2026-11-12 release for reproducibility. Update
the index to use a newer release. Download errors fail the requested step rather
than silently presenting incomplete results.

With `--classification-previews`, the additional outputs are:

| File | Contents |
| --- | --- |
| `building_topdown.png` | Microsoft footprints in blue, OSM building polygons in orange where Microsoft has no overlapping polygon, over LiDAR contours. |
| `building_source.npz` | `x`, `y`, and `building_source[y,x]`: 0 neither source, 1 OSM, 2 Microsoft. |
| `microsoft_buildings.geojson` | WGS84 footprint polygons intersecting the scan bounds, with original attributes, source URL and geometry-derived IDs. |
| `points.npz` | Adds `topdown_class` and `topdown_building_source` aligned with points; source IDs use the same 0/1/2 convention. Microsoft wins where polygons overlap, OSM supplies fallback elsewhere. |
| `metadata.json` | Microsoft catalog, queried and missing quadkeys, partition URLs, footprint count, and point-source counts. |

These are top-down map associations: a footprint can label the XY location of a
ground, vegetation or noise return as a building in `topdown_class`. Original
LAS `classification`, `classification_group`, and 3D `infrastructure_class`
remain unchanged. A missing Microsoft polygon is not proof that there is no
building, even in an indexed tile. The search margin reduces edge misses but
cannot guarantee coverage of unusually large footprints across tile boundaries.
The derived IDs identify exact geometry, not a stable Microsoft building ID.

Microsoft GlobalMLBuildingFootprints is image-derived and may contain outdated
or erroneous footprints and height estimates. See the [dataset repository](https://github.com/microsoft/GlobalMLBuildingFootprints)
and [CDLA-Permissive-2.0 license](https://cdla.dev/permissive-2-0/); OSM data
is © OpenStreetMap contributors. Neither footprint source supplies measured
building-side geometry for the STL.
