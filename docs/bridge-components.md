# Bridge components and building regression

The previous upper height field joined cable stays into membranes and filled
the space beneath the bridge. The new path builds separate 3D bridge solids
while keeping the existing building mesher. The exported surface includes
undersides and repeated heights at one XY position. The air-volume boundary
is the bounding domain minus the union of terrain, buildings and bridge solids.

## Reconstruction and protection

- Require at least 100 classified bridge-deck returns and an elongated spatial
  component. Cluster in XYZ so overlapping decks at different elevations remain
  separate. Unsupported scans and `--no-bridge-components` use the legacy path.
- Fit deck elevations from local classified returns on a strip grid, preserving
  grade and crossfall. Fit narrow pylons from their measured high clusters and
  piers from repeated vertical returns beneath the deck.
- Seed cable fits with local PCA linearity, then robustly fit independent 3D
  lines that approach a measured pylon. Export each stay as a closed tube; no
  triangles join neighboring stays. This example fits 75 lines and two pylons.
- Keep unmatched elevated and lower bridge returns as local occupied 0.75 m
  cells. A 1 cm overlap avoids edge-only contacts between adjacent cells. This
  example retains 8,000 detail cells and fits six support piers. These cells can
  look coarse; they preserve measured detail instead of recreating a height sheet.
- Remove only assigned bridge returns from the local terrain field, including
  a 12 m fringe beyond measured deck edges for cycleways/girders. Preserve
  classified ground/water/vegetation/building/other returns. Microsoft and OSM
  building regions are excluded from extraction; fitted building roof/wall
  vertices and their 2 m fringe are excluded from terrain lowering.
- Union solids in local float64 coordinates with Manifold. Simplification is
  bounded to 1 mm. On STL conversion remove zero-area facets and split collinear
  T junctions at existing vertices; this conforming pass moves no vertices.
  Check the closed volume for paired edges and opposite winding after float32
  conversion. Exact topological pairing does not certify all inferred geometry.

The default deck thickness (1 m), cable radius (0.20 m), and hidden support
connections are explicit modeling assumptions. Tops/centerlines are measured;
airborne returns do not establish every underside or cable diameter. These
assumptions are recorded in `surface_metadata.json` and can be changed with
`--bridge-deck-thickness` and `--bridge-cable-radius`.

Curved/branching decks, unusual support shapes, and poor classification can
require additional segmentation. The bounded fitting is not a universal bridge
model. Original points and LAS classes remain intact. The TIF is still used for
an aligned contour overlay, not as evidence of hidden surfaces.

## Full-resolution bridge run

Inputs: `aab51b6a-4461-498d-85e4-6d597260d940.laz` (2,315,103 returns) and
`ba4d57e1-76bd-470f-a9ce-cc54b73c08f0.tif` (843×419, six bands, 1 m pixels).
Source bounds: SW 33.76287545°, −118.22370212°; NE 33.76600191°, −118.21613678°.
The saved OSM response and Microsoft cache were reused, avoiding new map/tile
requests. The source and exported STL renders share camera and height limits;
faces are gray and only vertices use height colors. The supplied screenshot is
a qualitative reference with an uncalibrated camera/capture date.

| Exact nearest-triangle check | Before median / p95 | Components median / p95 |
|---|---:|---:|
| Scene | 0.398 / 11.398 m | 0.179 / 2.066 m |
| Classified bridge deck | 2.533 / 10.294 m | 0.008 / 0.055 m |
| High structure, elevation >80 | 1.165 / 5.970 m | 0.092 / 0.346 m |
| Classified ground | 0.316 / 10.409 m | 0.236 / 2.162 m |
| Classified water | 0.178 / 5.345 m | 0.122 / 2.365 m |

Each cohort uses the same 512 source points on both sides, seed 42. Distances
are Euclidean in EPSG:3857 XY (with its scale distortion) and assumed metre Z;
the LAS does not declare vertical units. These are numerical fit diagnostics,
not independently surveyed accuracy or evidence that hidden dimensions are exact.

The surface increases from 101,190 to 242,381 triangles. The closed air volume
has 183,184 triangles and passes STL edge/winding validation. The difference in
counts arises because volume construction simplifies coplanar face history
differently. Detail cells are a substantial part of the increased geometry.

All nine cross-channel rays are clear: three longitudinal positions between
pylons (35%, 50%, 65%), each at elevations 10, 20 and 40 m. The midspan section
shows the deck top and underside above the water/ground surface rather than a
solid curtain. These tests establish the sampled passage openings, not every
possible path beneath the bridge. Metrics and ray definitions are in
[metrics.json](../examples/bridge-components/metrics.json).

![Source, previous STL, component STL](../examples/bridge-components/comparison.png)

![Midspan clearance section](../examples/bridge-components/clearance-section.png)

## Building/structure regression

The earlier building scan `64a30d2b-d17e-40ee-9622-79d02d3e53ce.laz` produces
**byte-identical** default surface and closed-volume STLs before and after this
change. Fingerprints are saved in
[building-regression.json](../examples/bridge-components/building-regression.json).
It has no classified bridge-deck region, so no component fitting or Boolean
operations alter its geometry.

The bridge scene retains all 36 accepted buildings (11 Microsoft, 25 OSM).
Across 92,619 returns inside the saved fitted roof regions, the maximum change
in exported top height is **0.0003384 m (0.34 mm)**; p95 is numerical zero.
That maximum is below the input's 1 cm coordinate scale. Automated comparison
fails if a protected building roof changes by more than 0.011 m. These are
specific regression results; unusual structures and other surveys still require
their own validation.

Geometric tests cover separate deck layers at the same XY, an open below-deck
ray, disconnected cable tubes without membranes, protected building vertices,
preserved strong LAS classes, closed-volume subtraction and rounding-created
T-junction repair. The full suite passed 87 tests; a subsequent 14-test focused
check also passed after adding a strong-class preservation test.

## Minimal pass on every local upload

All **8 unique files / 11 uploaded copies** passed: five LAZ and three TIF.
The pass reads each complete cloud and every raster band, checks finite values,
CRSs and overlapping extents, then generates a 25k-return/32-grid offline
surface and volume for the three legacy scans. It reuses the full-resolution
bridge and building runs for the two current scans. All tested volume exports
pass their paired-edge checks. No new OSM/Microsoft requests or parameter sweep
was performed. This is functional smoke validation; the decimated legacy scans
are not full-resolution geometry regressions. Details and hashes are saved in
[upload-smoke.json](../examples/bridge-components/upload-smoke.json).

## Reproduction

Use fresh output folders. With dependencies installed:

```sh
python lidar_pipeline.py bridge.laz --terrain bridge.tif \
  --ms-cache building-cache --output-dir baseline --no-bridge-components \
  --render --difference-map
python lidar_pipeline.py bridge.laz --terrain bridge.tif \
  --osm-xml baseline/preprocessed/osm_raw.xml --ms-cache building-cache \
  --output-dir components --render --difference-map
python lidar_bridge_compare.py baseline components --output-dir comparison
python lidar_upload_smoke.py --attachments /workspace/attachments \
  --bridge-run components --building-run building-regression --output-dir smoke
```

The source datasets remain outside the repository. README embeds all selected
bridge, contour, difference, building-regression and legacy smoke images.
