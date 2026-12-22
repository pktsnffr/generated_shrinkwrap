# Topo Shrinko

Generate a simplified infrastructure surface and closed air-volume STL from
LiDAR, with Microsoft building outlines, OSM fallback, and an optional elevation
GeoTIFF overlay. LiDAR supplies the geometry; footprints guide supported walls.

## DOWNLOAD
[ZIP file](https://github.com/pktsnffr/generated_shrinkwrap/archive/refs/tags/0.0.2.zip)

## Run

Install Python 3.10+ and `pip install -r requirements.txt`, then use a fresh output directory:

```sh
python lidar_pipeline.py scan.laz --terrain terrain.tif --ms-cache building-cache \
  --output-dir model --render --difference-map
```

Defaults: **resolution 100, tightness 0.85, refinement 2**
(a 200×200 base grid),
with 10 m of air above the highest surface. Override `--resolution`, `--tightness`,
`--refinement`, or `--clearance` as needed. `--render-bounds XMIN YMIN XMAX YMAX`
selects a preview crop in local STL metres; large previews crop automatically.
`--osm-xml snapshot.xml` reuses an OSM download, and `--ms-cache` reuses Microsoft
tiles. Classification images are optional with `--classification-previews`.

## Geometry and outputs

1. Preserve original returns and classifications in `preprocessed/points.npz`.
2. Require elevated LiDAR coverage and lower ground-return density inside a
   building outline than in its surrounding ring before generating walls.
3. Fit walls to connected, height-consistent LiDAR evidence near each outline.
   Preserve coherent unattached features, adaptively refine roof breaks, and
   suppress spikes while smoothing other features on a bounded grid.
   Compact residuals may become ellipsoids; known LAS bridge, water and building
   regions are protected from that primitive substitution.
4. For supported LAS bridge-deck regions, fit separate decks, cable tubes,
   pylons and piers. Preserve unmatched bridge detail in local 3D cells and keep
   terrain/water below the deck. Building outlines remain protected.
5. Export the surface and air volume; check paired edges and winding after STL
   rounding. Optional maps compare each return to the exported top surface; regional reports
   also sample exact 3D nearest-triangle distances.

| Output | Purpose |
|---|---|
| `surface/surface.stl` | Infrastructure surface, including independent bridge components |
| `volume/volume.stl` | Closed air-volume boundary |
| `surface/surface-3d.png` | Gray faces with height-colored vertices (`--render`) |
| `difference/` | Signed differences, map and statistics (`--difference-map`) |
| `terrain/terrain_contour.png` | Aligned LiDAR/TIF contour with WGS84 corner coordinates (`--terrain`) |

Roads, terrain, vegetation and other objects follow the regularized scan surface.
Classified bridges use a separate component path; hidden deck thickness and cable
diameter remain modeling assumptions. Other unmeasured overhangs are not recovered.
Smoothing sacrifices small
features and exact point contact. The selected validation setting has 115,049
returns more than 1 m above the surface; lower returns can indicate occlusion or
overwrap. The floor-shadow test is a ground-density proxy, not an optical shadow.
Paired edges alone do not prove absence of self-intersection. Check source units
and datums: the supplied scan has no declared elevation unit, so metre values
are assumed. Detailed formats and legacy commands are in [the reference](docs/reference.md);
[the wall-fit assessment](docs/wall-fit-validation.md) records current geometry checks.
The [optimization review](docs/optimization.md) preserves an earlier benchmark.

The current high-fidelity pass raises the effective grid from 160×160 to
200×200 while keeping wall evidence in fixed physical neighborhoods. On the
current validation pair, sampled exact 3D scene error improves from 0.543 m to
0.355 m median and 5.257 m to 4.543 m p95. The STL grows from 202,394 to
230,564 triangles; returns more than 1 m above the top envelope increase from
115,049 to 117,789, while returns more than 1 m below it decrease from
1,799,129 to 1,604,109. See the [optimization details](docs/wall-fit-validation.md#high-fidelity-optimization-pass).

![Optimized 3D surface](examples/optimization-pass/surface-3d.png)

<details>
<summary>Optimization detail and difference map</summary>

![Optimized detail](examples/optimization-pass/detail.png)

![Optimized point-versus-STL map](examples/optimization-pass/difference-map.png)

</details>

## Bridge components

LAS bridge-deck classification activates independent bridge reconstruction.
Deck and terrain can occupy the same XY position, cable stays remain separate,
and the air volume is computed by subtracting assembled solids from its domain.
Scans without supported classified decks retain the existing meshing path.
The previous building scan produces **byte-identical surface and volume STLs**.

`--bridge-deck-thickness 1` and `--bridge-cable-radius 0.20` control assumed hidden
dimensions in metres. `--no-bridge-components` reproduces the legacy upper surface.
Residual bridge detail uses 0.75 m cells with 1 cm overlap to avoid edge-only
contacts. Full bridge previews support up to 400,000 facets. The TIF remains an
aligned validation overlay, not an independent underside measurement.

The [bridge validation report](docs/bridge-components.md) records clearance,
building preservation, geometry accuracy, assumptions and reproduction commands.

![Source, previous STL and component STL](examples/bridge-components/comparison.png)

<details>
<summary>All bridge validation images</summary>

![Full component bridge](examples/bridge-components/bridge-3d.png)

![Pipeline STL preview](examples/bridge-components/pipeline-3d.png)

![Open midspan section](examples/bridge-components/clearance-section.png)

![Bridge surface top view](examples/bridge-components/top-view.png)

![Before difference map](examples/bridge-components/before-difference.png)

![After difference map](examples/bridge-components/after-difference.png)

![LiDAR contour](examples/bridge-components/lidar-contour.png)

![LiDAR and TIF contour with geographic coordinates](examples/bridge-components/terrain-contour.png)

![Unchanged building scan](examples/bridge-components/building-regression.png)

![Original upload smoke surface](examples/bridge-components/smoke-original.png)

![Second upload smoke surface](examples/bridge-components/smoke-second.png)

![Legacy upload smoke surface](examples/bridge-components/smoke-legacy.png)

</details>

## USGS data access

[National Map streaming and alignment](docs/usgs-streaming.md) documents tested
EPT access and the `lidar_usgs.py` discovery/crop planner. The tested USGS window
duplicates all 14,747 existing XYZ/classification records, so re-downloading it
adds no measured detail. New surveys require reference-system and epoch checks
before fusion; the planner deliberately creates a source crop only.

## Reproduce validation

Use the current LAZ/TIF pair identified by hashes in [inputs.json](examples/roof-validation/inputs.json).
The supplied angled image is a qualitative reference without a calibrated camera pose.
After the pipeline run above, compare two tightness and two refinement settings:

```sh
python lidar_compare.py model/preprocessed --output-dir comparison \
  --terrain-output model/terrain --readme README.md
```

This refreshes the results and all generated test PNGs below. Original input data
remain outside the repository; use the recorded files for future comparisons.

<!-- roof-validation:start -->
## Current roof and wall validation

Validation inputs: `64a30d2b-d17e-40ee-9622-79d02d3e53ce.laz` and `991f5e00-a305-43f6-9ea3-8e3af7bb5578.tif`. Use this pair for future visual comparisons. Gray faces carry height-colored vertices. The angled reference supplied with the request is qualitative only.

![Setting comparison](examples/roof-validation/comparison.png)


<summary>All validation images</summary>

### Tightness 0.35, refinement 1

![t0.35-r1 vertices](examples/roof-validation/t0.35-r1-vertices.png)

![t0.35-r1 detail](examples/roof-validation/t0.35-r1-detail.png)

![t0.35-r1 top-view](examples/roof-validation/t0.35-r1-top-view.png)

![t0.35-r1 difference](examples/roof-validation/t0.35-r1-difference.png)

### Tightness 0.35, refinement 2

![t0.35-r2 vertices](examples/roof-validation/t0.35-r2-vertices.png)

![t0.35-r2 detail](examples/roof-validation/t0.35-r2-detail.png)

![t0.35-r2 top-view](examples/roof-validation/t0.35-r2-top-view.png)

![t0.35-r2 difference](examples/roof-validation/t0.35-r2-difference.png)

### Tightness 0.85, refinement 1

![t0.85-r1 vertices](examples/roof-validation/t0.85-r1-vertices.png)

![t0.85-r1 detail](examples/roof-validation/t0.85-r1-detail.png)

![t0.85-r1 top-view](examples/roof-validation/t0.85-r1-top-view.png)

![t0.85-r1 difference](examples/roof-validation/t0.85-r1-difference.png)

### Tightness 0.85, refinement 2

![t0.85-r2 vertices](examples/roof-validation/t0.85-r2-vertices.png)

![t0.85-r2 detail](examples/roof-validation/t0.85-r2-detail.png)

![t0.85-r2 top-view](examples/roof-validation/t0.85-r2-top-view.png)

![t0.85-r2 difference](examples/roof-validation/t0.85-r2-difference.png)

### LiDAR contour

![LiDAR contour](examples/roof-validation/lidar-contour.png)

### LiDAR and TIF contour with WGS84 corner coordinates

![Terrain contour](examples/roof-validation/terrain-contour.png)



| Tightness | Refinement | Triangles | Buildings | Returns >1 m above | Returns >1 m below | Roof-core p95 3D (m) | Exterior-band p95 3D (m) |
|---|---|---|---|---|---|---|---|
| 0.35 | 1 | 164638 | 132 | 122203 | 2380562 | 1.63 | 2.25 |
| 0.35 | 2 | 202394 | 133 | 160819 | 2002017 | 1.26 | 2.47 |
| 0.85 | 1 | 164638 | 132 | 92454 | 2298552 | 1.61 | 2.19 |
| 0.85 | 2 | 202394 | 133 | 115049 | 1799129 | 1.25 | 2.38 |

Smoothing intentionally relaxes point contact. Below-surface returns include occlusion and overwrap; above-surface returns indicate geometry simplified below measurements. Neither is a 3D completeness metric. The 3D columns use up to 128 deterministic samples per region; accepted-outline changes can change the sampled cohort. Elevation units are assumed metres because the LAS does not declare them. Floor-shadow support means a deficit of classified-ground density, not an optical shadow.
<!-- roof-validation:end -->
