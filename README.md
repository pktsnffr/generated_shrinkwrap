# Topo Shrinko

The first stage imports aerial LiDAR and produces a coarse topographic preview.
It also saves the full point cloud for the surface generation stage.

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

The preview defaults to 64 grid samples per axis and 8 elevation levels. Set
`--grid-size` (8–512) and `--levels` (1–50) to adjust it.

## ZIP archives

Shapefile sidecars (`.shx`, `.dbf`, `.prj`, and optional `.cpg`) are matched
to their `.shp` by name and directory. XML files are recorded as metadata.
GeoJSON uses WGS84 longitude and latitude unless it declares a named legacy CRS.

The importer uses geometry Z values or a numeric elevation attribute. Line and
polygon layers contribute their vertices when they carry elevations. Use
`--elevation-field FIELD` to choose a specific DBF or GeoJSON attribute. For
example:

```sh
python lidar_preprocess.py /path/to/survey.zip --elevation-field ELEV_FT
```

Layers without elevations are skipped with a warning. An archive needs at least
one elevation-bearing layer. If layers declare different horizontal coordinate
systems, XY is converted to a common CRS. Supply projections consistently and
use the same elevation datum and units across layers. Z values stay in their
input units.

## Output files

| File | Contents |
| --- | --- |
| `points.npz` | Float64 array `points` of shape `(N, 3)` in X, Y, Z order. LAS/LAZ also saves aligned `classification`, `return_number`, and `number_of_returns` arrays. |
| `metadata.json` | Point count, bounds, CRS when available, per-source metadata, parsed XML, and contour settings and warnings. |
| `contour.geojson` | Elevation isolines. Coordinates are WGS84 when the input CRS is known. Unknown-CRS scans export native XY with a warning and need a CRS before GIS use. |
| `contour.png` | Elevation and isoline preview rendered in the point array's XY coordinates. |

The preview retains the highest point per coarse cell and interpolates linearly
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
