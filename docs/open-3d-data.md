# Open data options for 3D reconstruction

These are candidate data sources, not integrations or validation of availability
for the sample site. Source dates, coverage, resolution, coordinate and vertical
reference systems, licensing and attribution need checking for each tile. Avoid
treating two datasets as independent when they have the same upstream source.

| Source | Data and relevance | Limits and access |
| --- | --- | --- |
| [USGS 3DEP point clouds](https://registry.opendata.aws/usgs-lidar/) | US airborne LiDAR, with Alaska coverage acquired with interferometric SAR in parts of the program. Additional returns and ground classes can strengthen terrain and roof measurements. | Public-domain US government data per the registry. Survey date, point density and classification vary; use original project metadata. Public S3 and USGS distribution. |
| [Overture Maps buildings](https://docs.overturemaps.org/schema/reference/buildings/building/) and [data releases](https://github.com/OvertureMaps/data) | Global building footprints, building parts and optional height/floor information; transportation and other map themes are also available. GeoParquet can be filtered to a footprint. | Heights and parts are not universal. Source provenance and license differ by record; some content can derive from OSM or model-derived footprints. Avoid counting it as independent confirmation without checking sources. |
| [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints) | Global image-derived footprints and, for some locations, estimated heights. Useful as candidate building boundaries where mapping is incomplete. | Heights and confidence are missing in many tiles; inference errors and acquisition dates matter. Repository describes CDLA Permissive 2.0 and indexed download tiles. These are not measured roof surfaces. |
| [3DBAG](https://3dbag.nl/) | Netherlands 3D building models derived from national building registrations and airborne elevation data, available as downloadable 3D building datasets. Useful for comparing roof shapes in covered Dutch areas. | Netherlands only. Check version, model level of detail, license and underlying elevation survey; it may share LiDAR with the input and is not independent evidence. |
| [NOAA Digital Coast data access](https://coast.noaa.gov/dataviewer/) | US coastal elevation, LiDAR and related geographic data, useful for waterfront, bridges and ground. | Regional/project coverage and distribution conditions vary. Inspect each dataset's metadata and vertical datum before joining it to a scan. |

[OSM Simple 3D Buildings tagging](https://wiki.openstreetmap.org/wiki/3D_tagging)
provides `building:part`, `height`, `min_height`, building levels, roof shape,
roof height and other tags. Values and coverage vary. The implemented path uses
explicit flat-roof tags and LiDAR-supported planar roofs, optionally checks OSM
height against nearby LiDAR ground, and does not create buildings solely from
OSM measurements. Gabled, hipped and other roofs, vertical walls, bridges and
multilevel geometries need additional methods and validation.
