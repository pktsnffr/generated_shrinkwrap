# LiDAR evidence at walls and roof breaks

The screenshot assessment found that the previous unconditional ground collar
removed genuine elevated geometry outside a building prior. A vertical-top
comparison detected the loss, but overstated the 3D distance for some nearly
vertical facade returns. This change addresses both reconstruction and validation.

## Geometry changes

- Treat a footprint as a prior. Within a bounded neighborhood (up to approximately
  5 projected metres), look for connected cells with multiple elevated returns
  compatible with the local or supported upper roof cluster. Ground-dominated
  cells and known vegetation cannot vote for an extension. Preserve gaps from
  neighboring outlines, source identity and rejected/attached evidence counts.
- Move supported outlines to include agreeing evidence. Exterior geometry is no
  longer unconditionally lowered to ground. Coherent but unattached elevated
  features receive separate local constraints rather than being deleted or
  automatically classified as buildings.
- Insert local roof samples where height variation exceeds 1 m, densify wall
  edges and retain supported sample elevations at these adaptive vertices.
  This concentrates triangles near roof breaks and walls rather than uniformly
  increasing density everywhere. It does not establish measured facade detail.
- Use 1 cm polygon precision and 1 mm local graph coordinates to suppress overlay
  slivers below the input coordinate scale before STL export. This is numerical
  conditioning, not a survey-accuracy claim. Export fitted outlines with their
  CRS in the surface metadata for auditing.

## Default-setting comparison on the current LAZ/TIF pair

| Measure | Previous | LiDAR-evidence wall fit |
|---|---|---|
| Returns >1 m above exported top | 402,795 | 115,049 |
| Returns >5 m above exported top | 227,913 | 37,771 |
| Original 4 m exterior-band unclassified returns >1 m above | 267,557 | 10,480 |
| Roof-core upper returns >1 m above | 1,325 | 352 |
| Roof-core upper returns >1 m below | 34,036 | 14,760 |
| All returns >1 m below | 1,577,807 | 1,799,129 |
| Surface triangles | 74,820 | 202,394 |

The fixed original footprint regions and input point order are used on both
sides. Roof-core upper returns are within 0.15 m of the maximum in each 2 m XY
cell and more than 4 m inside an original footprint. Numerical metre values
assume metre Z units, which the supplied LAS does not declare. Horizontal
neighborhoods are in EPSG:3857 projected metres. All non-noise returns remain
inside the STL XY extent. The air volume passed paired-edge/winding checks.

The larger below-surface count is a real tradeoff: it combines lower facade and
ground returns now covered by extended roofs with additional overwrap. It is not
proof that all those points are erroneous, nor proof that the fit is complete.

## Three-dimensional check

On a deterministic sample of 1,000 non-noise points that were previously more
than 1 m above the top surface, exact nearest-triangle distances changed from:

| Sample metric | Previous | Revised |
|---|---|---|
| Median | 1.45 m | 0.66 m |
| 95th percentile | 6.81 m | 4.90 m |
| Samples farther than 1 m | 685 | 399 |

Distances are Euclidean in the mesh coordinate system (EPSG:3857 XY and
assumed metre Z), rather than independently verified physical distances. This
intentionally selected cohort is not a whole-scene accuracy estimate. A
separate uniform 256-point check has median 0.66 → 0.57 m and 95th percentile
6.68 → 6.28 m. The sampled roof-core upper-return 95th percentile improves from
2.28 to 0.76 m; the exterior-band sample improves from 3.25 to 2.64 m.
The classified-ground sample has a worse median (0.37 → 0.48 m), a slightly
better 95th percentile (6.07 → 5.83 m), and 95 rather than 89 samples farther
than 1 m. Improvements are therefore not uniform across surface types.

The assessment's 130.77-elevation return had a 118.90 m **vertical** discrepancy
but a 6.90 m nearest-surface distance. Both are now approximately numerical
zero. Another return still has a roughly 100 m vertical-top discrepancy but is
only 0.265 m from a vertical face in 3D. The maximum vertical discrepancy must
therefore not be interpreted as a maximum 3D geometry error.

Nearest-triangle search uses the nearest vertex as a conservative distance bound,
queries every triangle bounding box that can beat it, and evaluates plane/edge
distances, including vertical triangles. It does not approximate the surface by
triangle centroids. Regional reports validate baseline point identity and order
before comparisons and use deterministic sampling for 3D checks.

[Regional metrics](../examples/wall-fit-validation/regions.json) and the
[1,000-point selected cohort](../examples/wall-fit-validation/nearest-distance.json)
record definitions and raw results. The README gallery contains current full
views, wall-area crops, top views and signed differences for all four settings.

## High-fidelity optimization pass

The selected optimization increases the effective regular grid from 160×160 to
200×200. Wall acceptance no longer changes as a side effect of that setting:
the ground-density support ring is fixed at 5 m, the bounded wall search at
4 m, and wall evidence cells at 1 m. The earlier repaired boundary return stays
at numerical-zero nearest-triangle distance.

Validation cohorts now use every disjoint source footprint rather than only the
buildings accepted by a candidate run. This keeps point identities fixed when a
setting changes building acceptance. Results below use 1,024 deterministic
samples per exact-distance cohort.

| Measure | Previous default | Optimized default |
|---|---:|---:|
| Surface triangles | 202,394 | 230,564 |
| Scene median exact 3D distance | 0.543 m | 0.355 m |
| Scene p95 exact 3D distance | 5.257 m | 4.543 m |
| Exterior-wall median exact 3D distance | 0.554 m | 0.487 m |
| Exterior-wall p95 exact 3D distance | 2.335 m | 2.299 m |
| Roof-core p95 exact 3D distance | 0.603 m | 0.577 m |
| Classified-ground median exact 3D distance | 0.578 m | 0.362 m |
| Classified-ground p95 exact 3D distance | 5.269 m | 4.702 m |
| Returns >1 m above top envelope | 115,049 | 117,789 |
| Returns >1 m below top envelope | 1,799,129 | 1,604,109 |

The higher triangle count and small increase in vertical above-envelope returns
are explicit tradeoffs. The exact 3D checks improve across scene, wall, roof and
ground cohorts; a large vertical discrepancy can still be close to a vertical
wall in 3D. Point-anchor and peak-dilation experiments were rejected because
their renders introduced spikes or excess overwrap. The selected process keeps
the existing spike filter and regular surface topology. Full metrics are in
[regions.json](../examples/optimization-pass/regions.json).

## Remaining limits

Wall adjustment currently supports bounded outward extensions, not a general
bidirectional facade fit; oversized source outlines can remain. Attachments are
bounded heuristics. Unknown vegetation,
roof overhangs, dense ground beneath a structure and closely spaced buildings
can remain ambiguous. Smaller roof details may be filtered as spikes, and the
model still cannot recover unmeasured undersides or arbitrary overhangs. Source
point provenance is retained; no USGS survey has been silently fused into this
validation. More triangles and paired edges alone do not establish fidelity or
absence of self-intersections.
