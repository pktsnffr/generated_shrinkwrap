# National Map streaming and alignment investigation

**Streaming is possible. In the tested overlap, the public source duplicates the
existing scan and therefore adds no measured geometry.** Streaming is useful for
adjacent coverage, automated acquisition and genuinely different surveys; it
cannot increase the resolution of identical upstream returns.

## Live checks for the current test area

The [National Map Downloader](https://apps.nationalmap.gov/downloader/) is the
selection UI. Its [TNM Access API](https://tnmaccess.nationalmap.gov/api/v1/docs)
provides product discovery. The query for this scan's WGS84 extent returned 11
Lidar Point Cloud products, including Los Angeles 2016 and `CA_LosAngeles_B23`
products. The B23 items were published in June 2025; publication, project name and
STAC packaging timestamps do not establish acquisition dates.

The [USGS EPT/STAC item](https://s3-us-west-2.amazonaws.com/usgs-lidar-stac/ept/CA_LosAngeles_1_B23.json)
links a reachable [EPT descriptor](https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_LosAngeles_1_B23/ept.json).
It declares EPSG:3857 horizontally, about 216.9 billion project points and XYZ
coordinate scales of 0.01. Scale is storage precision, not survey accuracy. A
vertical reference is not established by that descriptor.

A bounded native EPT test retrieved **all hierarchy/data nodes intersecting a
40×40 projected-metre window**, with the source's full conforming Z range:

| Observation | Result |
|---|---|
| Hierarchy/data nodes | 2 hierarchy documents and 12 LAZ data nodes |
| Payload | Approximately 2.87 MB across 14 distinct requests, excluding discovery metadata |
| Returns cropped to the window | 14,747 |
| Existing scan returns in that window | 14,747 |
| XYZ/classification comparison | Identical at the source 0.01 scale, including multiplicity |
| Ground-height check | 4,951 nearest ground pairs within 0.5 projected m; numerical-roundoff Z differences |

The initial single-node preview contained only 6,458 returns and a lower Z range;
that partial sample was **not** the full-resolution crop. Reading ancestor and
all relevant descendant nodes recovered the complete local overlap. Evidence and
request URLs are in [full-crop-probe.json](../examples/usgs-investigation/full-crop-probe.json).
The initial hierarchy/leaf reads are in [stream-probe.json](../examples/usgs-investigation/stream-probe.json); the full-crop record lists the additional requests.
The tested window strongly indicates a shared upstream source. It does not prove
that every tile or the entire project duplicates the input.

## Access routes

| Route | Streaming and fidelity |
|---|---|
| TNM Access products API | One geographic product listing supplies tile URLs and metadata links; it does not itself stream arbitrary point subsets. |
| EPT | Spatially select hierarchy nodes, read their LAZ payloads and crop precisely. Use all relevant levels for final reconstruction. EPT is a point hierarchy, not a volumetric voxel surface. |
| COPC, when an asset is published | Spatial/level selection through HTTP byte ranges in one cloud-optimized LAZ. A conventional `.laz` link must not be assumed to be COPC. No COPC asset was verified for this specific B23 item. |
| Original LAZ tiles | Reliable full-source fallback when a cloud asset is absent. Download intersecting tiles, crop in bounded-memory chunks, then remove duplicate coverage by provenance. The two listed B23 tiles are roughly 33 MB each. |
| COG/DEM elevation rasters | Useful for ground reference/coverage and terrain. Raster streaming cannot supply missing facade returns, roof undersides or overhangs. |

[PDAL readers.ept](https://pdal.io/en/latest/stages/readers.ept.html) and
[readers.copc](https://pdal.io/en/latest/stages/readers.copc.html) support streaming.
For final geometry, avoid point-count caps and display-level decimation. The EPT
plan requests `resolution: 0` (no resolution limit). Stream buffered spatial
chunks, keeping overlap for local normals/roof breaks and retaining their full
density near structures. Select a coarser representation only for display or
well-supported smooth terrain. More source points do not guarantee more facade
coverage: airborne scan angles and occlusion constrain the available evidence.

## Reproducible discovery and source-crop plan

```sh
python lidar_usgs.py model/preprocessed/metadata.json \
  --ept-url https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_LosAngeles_1_B23/ept.json \
  --output-dir usgs-plan
cd usgs-plan
pdal pipeline crop-pipeline.json --stream
```

The code derives the AOI from the scan CRS and bounds, queries TNM once (up to
100 results, explicitly flagging an incomplete listing), and caches metadata for
24 hours across plans. An EPT URL must come from a verified project asset; the
code does not invent one from a product title. The crop is in the source CRS,
with no Z restriction and no fusion. It preserves explicit source coordinate
scales/offsets, sets LAS 1.4 point format 6, and requests extra dimensions. EPT
cannot forward a unique original LAS header: the PDAL documentation explicitly
warns that `forward=all` does not work for mixed EPT content, so the plan sets
writer options explicitly. Retain the descriptor and provenance manifest with
any output.

PDAL is not installed in this task's runtime, so the generated full-AOI PDAL
pipeline was not executed. The small full-density EPT crop above was actually
fetched and decoded with laspy. The investigation does not claim that the full
4.3-million-point AOI has been streamed or merged. The mesher still loads a
bounded AOI into memory: streaming acquisition does not make reconstruction
out-of-core. Large-area use needs tiled processing with context halos and seam
validation, which this source-crop planner does not implement.

## Alignment and geometry refinement

1. Resolve acquisition dates, classification conventions, withheld/overlap flags,
   horizontal realization/epoch, elevation units, vertical datum and geoid model
   from original project metadata. The vendor XML endpoint returned HTTP 403
   during this investigation; its vertical reference remains unverified. The
   supplied LAS also lacks declared elevation units. Matching numbers in a
   duplicate source does not resolve either datum.
2. Transform both sources into one suitable local metric horizontal and vertical
   reference. EPSG:3857 distorts local distances and is a display CRS. Check that
   the required datum grids are available; do not silently accept a fallback
   transform or relabel Z with a datum that has not been verified.
3. Detect shared surveys/tiles before merging. Preserve source IDs, dates, GPS
   time and raw attributes; do not increase confidence by inserting the same
   returns twice. Keep different epochs separate when buildings have changed.
4. Check overlap on stable ground and persistent structures: horizontal offsets,
   robust vertical residuals, tails and spatial trends. Only perform a constrained
   residual registration after reference systems are resolved. Free ICP or a
   fitted Z shift can hide a datum mismatch or absorb real changes.
5. Refine the model where new returns add evidence: wall positions and eaves,
   supported roof breaks and nearby unmasked features. Use sampled 3D triangle
   distances alongside regional top-envelope maps. More uniform triangulation
   cannot recover geometry missing from the scan.

`discovery.json` deliberately records `approved_for_fusion: false`. A useful next
source would be a genuinely different or denser acquisition, overlapping flight
strips with better facade angles, or suitable mobile/terrestrial LiDAR. For this
matched B23 overlap, improving reconstruction of the existing returns is the
immediate fidelity gain; simply downloading the same data again provides none.
