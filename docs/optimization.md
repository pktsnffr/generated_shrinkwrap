# Historical pipeline optimization review

This benchmark predates the LiDAR-evidence wall-fitting rewrite. It describes
the optimization of the earlier model, not the runtime or geometry of the current
wall fitter. The tested model used resolution 80, tightness 0.85, and refinement 2. These
controls have one definition in `lidar_roof_surface.py`, shared by the API, CLI,
and comparison runner. Invalid controls and clearance fail before preprocessing.

## Changes

- Build a spatial index once and query each footprint/ring locally rather than
  scanning all non-noise returns for every building. Exact rectangle predicates
  and input-order sorting preserve the original support decisions and roof samples.
- Reuse projected vertex geometries and ground interpolations across buildings.
- Replace per-triangle `numpy.roll` calls with direct edge iteration.
- Count residual components before considering primitive replacements, and skip
  nearest-neighbor filling when the surface grid is already complete.
- Protect components containing known LAS water, bridge or building returns from
  ellipsoidal substitution. This does not disable their existing regularization.
- Share volume, preview and difference-map exports between the main pipeline and
  the comparison runner. Keep the conservative legacy surface as a distinct model.

## Evidence

The current 4,306,047-return LAZ was tested in three alternating before/after
pairs after warming both implementations. Mesh-construction medians were
**11.23 s before and 5.92 s after**, a local reduction of approximately 47%.
These timings exclude downloads, scan loading, previews and volume export;
they are not an end-to-end speed claim. Building the index and interpolating
the ground remain significant costs. The spatial index adds memory proportional
to the number of returns. Preprocessing already shares one set of
Microsoft/OSM downloads across a comparison sweep; the end-to-end test reused
cached tiles and an OSM snapshot.

Every measured pair produced identical vertex arrays, faces and perimeter order
on this scan. The default end-to-end run produced 133 supported buildings and
74,820 triangles; its STL and validation PNGs matched the selected baseline
byte-for-byte. Volume paired-edge/winding checks and signed-difference statistics
also matched. The new primitive protection is covered by a synthetic known-
infrastructure case because this scan has only ground, unclassified and noise
returns.

Raw timings, the STL fingerprint and output checks are in
[optimization.json](../examples/roof-validation/historical-optimization.json). The full
66-test suite passed, followed by focused pipeline checks after the final input
validation change. Geometry limitations and the complete image gallery remain
in [the README](../README.md).
