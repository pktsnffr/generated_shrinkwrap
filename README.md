# Topo Shrinko

The first stage imports aerial LiDAR and produces a topographic contour preview.
It also saves the full point cloud in metres for the surface generation stage.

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

## Coordinate units for USGS scans

Topo Shrinko reads the embedded LAS/LAZ coordinate reference system (CRS).
Projected data retains its horizontal projection, with X and Y converted to
metres as needed. Geographic data is projected to a local metric CRS, typically
UTM. The preview axes show projected grid distances in metres.

Z is converted independently using the vertical CRS or legacy GeoTIFF
vertical units. This preserves the source vertical datum. If the file omits
the Z unit, the importer reports that it assumes metres. Check the survey
metadata for the actual unit and use `--z-unit ft` for international feet or
`--z-unit us-ft` for US survey feet. Use `--source-crs` if the scan omits its
horizontal CRS. Without a CRS, XY is treated as local metres with a warning.

```sh
python lidar_preprocess.py /path/to/survey.laz --z-unit us-ft --output-dir ./survey_preview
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
to all layers in the ZIP.

## Output files

| File | Contents |
| --- | --- |
| `points.npz` | Float64 array `points` of shape `(N, 3)` in X, Y, Z order, in metres. LAS/LAZ also saves aligned `classification`, `return_number`, and `number_of_returns` arrays. |
| `metadata.json` | Point count, metric bounds, input and output CRS when available, Z conversion factors and assumptions, parsed XML, and contour settings. |
| `contour.geojson` | Elevation isolines with Z values in metres. XY coordinates are WGS84 longitude and latitude for GIS interoperability. Unknown-CRS scans export local XY with a warning and need a CRS before GIS use. |
| `contour.png` | Elevation and isoline preview with metre units on both map axes and the elevation legend. |

The preview retains the highest point per grid cell and interpolates linearly
inside the retained points' convex hull. It can bridge gaps and include canopy
and roofs. Flat scans produce a color preview with no isolines. The point array
preserves the full resolution of the usable input.

Python callers can import `load_scan` and access the array directly, or reload a
saved array with `numpy.load("aerial_preview/points.npz")["points"]`. Surface
generation and STL export are future stages.

Run the preprocessing regression tests with:

```sh
python -m unittest discover -s tests -v
```
