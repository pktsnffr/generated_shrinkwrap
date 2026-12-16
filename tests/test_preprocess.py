"""End-to-end checks for the Topo Shrinko preprocessing command."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import laspy
from laspy.vlrs.known import GeoKeyEntryStruct
import numpy as np
import shapefile
from pyproj import CRS, Transformer

from lidar_preprocess import make_preview


COMMAND = Path(__file__).resolve().parents[1] / "lidar_preprocess.py"
METERS_PER_UNIT = {"m": 1.0, "ft": 0.3048, "us-ft": 1200 / 3937, "source": 1.0}


def write_laz(path, header, points):
    header.offsets = points.min(axis=0)
    scan = laspy.LasData(header)
    scan.x, scan.y, scan.z = points.T
    scan.write(path, do_compress=True)


class PreprocessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.output = self.folder / "output"

    def run_preprocess(self, source, *options, grid_size=24):
        grid_option = [] if grid_size is None else ["--grid-size", str(grid_size)]
        return subprocess.run(
            [
                sys.executable, str(COMMAND), str(source), "--output-dir", str(self.output),
                *grid_option, "--levels", "6", *options,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def load_outputs(self, result, expected_points, *, source_xy_crs=None, grid_size=24,
                     units="native", axis_units=None):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((self.output / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["point_count"], len(expected_points))
        self.assertEqual(metadata["units"], {"x": "m", "y": "m", "z": "m"})
        contour = metadata["contour"]
        self.assertEqual(contour["grid_size"], grid_size)
        self.assertEqual(contour["units"], units)
        if axis_units is not None:
            self.assertEqual(contour["axis_units"], dict(zip("xyz", axis_units)))
        elevation_unit = contour["elevation_unit"]
        self.assertEqual(elevation_unit, contour["axis_units"]["z"])

        if source_xy_crs is not None:
            metric_crs = CRS.from_user_input(metadata["crs"])
            self.assertTrue(metric_crs.is_projected)
            self.assertEqual([axis.unit_conversion_factor for axis in metric_crs.axis_info[:2]], [1, 1])
            transform = Transformer.from_crs(source_xy_crs, metric_crs, always_xy=True)
            x, y = transform.transform(expected_points[:, 0], expected_points[:, 1], errcheck=True)
            expected_points = np.column_stack((x, y, expected_points[:, 2]))

        with np.load(self.output / "points.npz", allow_pickle=False) as output:
            points = output["points"]
        self.assertEqual(points.dtype, np.dtype("float64"))
        self.assertEqual(points.shape, expected_points.shape)

        np.testing.assert_allclose(points, expected_points, rtol=0, atol=1e-8)

        contours = json.loads((self.output / "contour.geojson").read_text(encoding="utf-8"))
        self.assertEqual(contours["type"], "FeatureCollection")
        self.assertEqual(contour["feature_count"], len(contours["features"]))
        vertices, elevations = [], []
        for feature in contours["features"]:
            properties = feature["properties"]
            self.assertEqual(properties["elevation_unit"], elevation_unit)
            geometry = feature["geometry"]
            self.assertIn(geometry["type"], ("LineString", "MultiLineString"))
            lines = geometry["coordinates"]
            if geometry["type"] == "LineString":
                lines = [lines]
            for line in lines:
                self.assertGreaterEqual(len(line), 2)
                vertices.extend(vertex[:2] for vertex in line)
                elevations.extend([properties["elevation"]] * len(line))
        self.assertGreaterEqual(len(set(elevations)), 3)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue(np.isfinite(elevations).all())
        factor = METERS_PER_UNIT[elevation_unit]
        self.assertGreaterEqual(min(elevations) * factor, expected_points[:, 2].min())
        self.assertLessEqual(max(elevations) * factor, expected_points[:, 2].max())
        self.assertEqual(sorted(set(elevations)), contour["levels"])

        preview = (self.output / "contour.png").read_bytes()
        self.assertEqual(preview[:8], b"\x89PNG\r\n\x1a\n")
        self.assertGreater(len(preview), 500)
        return np.asarray(vertices), np.asarray(elevations), metadata

    def assert_within_scan(self, xy, points, *, tolerance=1e-8):
        self.assertTrue(np.all(xy.min(axis=0) >= points[:, :2].min(axis=0) - tolerance))
        self.assertTrue(np.all(xy.max(axis=0) <= points[:, :2].max(axis=0) + tolerance))

    def test_compressed_laz_preserves_scaled_coordinates_and_produces_contours(self):
        columns, rows = np.meshgrid(np.arange(17), np.arange(17))
        columns, rows = columns.ravel(), rows.ravel()
        x = 500_000.25 + 1.25 * columns
        y = 4_100_000.50 + 2.50 * rows
        z = 123.125 + 1.25 * columns + 2.50 * rows
        expected_points = np.column_stack((x, y, z))

        header = laspy.LasHeader(point_format=3, version="1.2")
        header.scales = np.array([0.01, 0.01, 0.001])
        header.offsets = np.array([500_000.0, 4_100_000.0, 100.0])
        scan = laspy.LasData(header)
        scan.x, scan.y, scan.z = x, y, z
        scan.classification = np.where(columns % 2 == 0, 2, 5)
        scan.return_number = np.where(rows % 2 == 0, 1, 2)
        scan.number_of_returns = np.full(len(rows), 2)
        source = self.folder / "aerial.LAZ"
        scan.write(source, do_compress=True)
        with laspy.open(source) as reader:
            self.assertTrue(reader.header.are_points_compressed)

        xy, elevations, metadata = self.load_outputs(
            self.run_preprocess(source), expected_points, axis_units=("source", "source", "source"),
        )
        self.assertIsNone(metadata["crs"])
        warnings = " ".join(metadata["warnings"]).lower()
        self.assertIn("assum", warnings)
        self.assertIn("met", warnings)
        self.assert_within_scan(xy, expected_points)
        expected_elevations = 123.125 + (xy[:, 0] - x.min()) + (xy[:, 1] - y.min())
        np.testing.assert_allclose(elevations, expected_elevations, atol=3.0, rtol=0)
        with np.load(self.output / "points.npz", allow_pickle=False) as output:
            np.testing.assert_array_equal(output["classification"], scan.classification)
            np.testing.assert_array_equal(output["return_number"], scan.return_number)
            np.testing.assert_array_equal(output["number_of_returns"], scan.number_of_returns)

        self.output = self.folder / "international_feet_contours"
        feet_xy, feet_elevations, _ = self.load_outputs(
            self.run_preprocess(source, "--units", "ft"), expected_points,
            units="ft", axis_units=("ft", "ft", "ft"),
        )
        np.testing.assert_allclose(feet_xy * METERS_PER_UNIT["ft"], xy, atol=1e-8, rtol=0)
        np.testing.assert_allclose(feet_elevations * METERS_PER_UNIT["ft"], elevations, atol=1e-9, rtol=0)

    def test_las_and_laz_classifications_prepare_aligned_groups_and_noise(self):
        columns, rows = np.meshgrid(np.arange(12), np.arange(12))
        points = np.column_stack((columns.ravel(), rows.ravel(), columns.ravel() + rows.ravel())).astype(float)
        codes = np.resize(np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 17, 18, 20], dtype=np.uint8), len(points))
        expected_groups = np.resize(np.array([0, 0, 1, 4, 4, 4, 5, 6, 2, 3, 6, 7], dtype=np.uint8), len(points))
        for suffix in ("las", "laz"):
            with self.subTest(suffix=suffix):
                scan = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
                scan.x, scan.y, scan.z = points.T
                scan.classification = codes
                source = self.folder / f"classified.{suffix}"
                scan.write(source, do_compress=(suffix == "laz"))
                self.output = self.folder / f"output_{suffix}"
                result = self.run_preprocess(source, "--classification-previews")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with np.load(self.output / "points.npz", allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["points"], points)
                    np.testing.assert_array_equal(data["classification"], codes)
                    np.testing.assert_array_equal(data["classification_group"], expected_groups)
                    np.testing.assert_array_equal(data["noise_mask"], np.isin(codes, (7, 18)))
                metadata = json.loads((self.output / "metadata.json").read_text())
                self.assertTrue(metadata["classification"]["available"])
                self.assertEqual(metadata["classification"]["codes"]["17"], int(np.sum(codes == 17)))
                self.assertEqual(metadata["classification"]["groups"]["3"]["name"], "bridge deck")
                self.assertEqual(metadata["classification"]["noise_point_count"], int(np.isin(codes, (7, 18)).sum()))
                for name in ("contour.png", "classification_contour.png", "classification.png"):
                    self.assertTrue((self.output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_unclassified_las_and_zip_use_elevation_only_previews(self):
        points = np.array([(x, y, x + y) for y in range(8) for x in range(8)], dtype=float)
        scan = laspy.LasData(laspy.LasHeader(point_format=6, version="1.4"))
        scan.x, scan.y, scan.z = points.T
        scan.classification = np.resize([0, 1], len(points))
        source = self.folder / "unclassified.las"
        scan.write(source)
        result = self.run_preprocess(source)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((self.output / "metadata.json").read_text())
        self.assertFalse(metadata["classification"]["available"])
        with np.load(self.output / "points.npz", allow_pickle=False) as data:
            self.assertFalse(data["noise_mask"].any())
            self.assertFalse(data["classification_group"].any())
        self.assertTrue((self.output / "contour.png").is_file())
        self.assertFalse((self.output / "classification.png").exists())
        self.assertFalse((self.output / "classification_contour.png").exists())

        source = self.folder / "unclassified.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("points.geojson", json.dumps({
                "type": "MultiPoint", "coordinates": [[-105 + x / 10000, 40 + y / 10000, x + y]
                                                        for y in range(8) for x in range(8)],
            }))
        self.output = self.folder / "zip_output"
        result = self.run_preprocess(source)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((self.output / "metadata.json").read_text())
        self.assertEqual(metadata["classification"]["reason"], "no classification field")
        self.assertFalse((self.output / "classification.png").exists())

    def test_older_las_user_defined_codes_do_not_become_bridge_or_high_noise(self):
        points = np.array([(x, y, x + y) for y in range(8) for x in range(8)], dtype=float)
        scan = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
        scan.x, scan.y, scan.z = points.T
        codes = np.resize([2, 7, 17, 18], len(points))
        scan.classification = codes
        source = self.folder / "legacy.las"
        scan.write(source)
        result = self.run_preprocess(source)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.output / "points.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["classification_group"], np.resize([1, 6, 7, 7], len(points)))
            np.testing.assert_array_equal(data["noise_mask"], codes == 7)

    def test_classification_preview_uses_highest_point_and_leaves_empty_cells(self):
        points = np.array([
            (0, 0, 1), (0, 0, 3), (0, 0, 3),
            (10, 0, 1), (0, 10, 2), (10, 10, 4),
        ], dtype=float)
        preview = make_preview(points, grid_size=8)
        self.assertEqual(preview.sample_indices[0, 0], 1)
        self.assertEqual(preview.sample_indices[0, -1], 3)
        self.assertEqual(preview.sample_indices[-1, 0], 4)
        self.assertEqual(preview.sample_indices[-1, -1], 5)
        self.assertEqual(preview.sample_indices[4, 4], len(points))

    def test_laz_converts_survey_foot_xyz_and_uses_larger_default_grid(self):
        source_xy_crs = CRS.from_epsg(2227)
        source_crs = CRS.from_user_input("EPSG:2227+6360")
        columns, rows = np.meshgrid(np.arange(14), np.arange(14))
        x = 6_300_000 + 5 * columns.ravel()
        y = 2_200_000 + 6 * rows.ravel()
        z = 500 + 2 * columns.ravel() + 3 * rows.ravel()

        header = laspy.LasHeader(point_format=6, version="1.4")
        header.add_crs(source_crs)
        source = self.folder / "survey_feet.laz"
        write_laz(source, header, np.column_stack((x, y, z)).astype(float))

        survey_foot_m = METERS_PER_UNIT["us-ft"]
        expected_points = np.column_stack((x, y, z * survey_foot_m))
        xy, elevations, metadata = self.load_outputs(
            self.run_preprocess(source, grid_size=None),
            expected_points, source_xy_crs=source_xy_crs, grid_size=256,
            axis_units=("us-ft", "us-ft", "us-ft"),
        )
        self.assertEqual(CRS.from_user_input(metadata["source_crs"]), source_crs)
        claim = metadata["sources"][0]["metadata"]
        self.assertEqual(claim["source_z_unit"], "us-ft")
        self.assertAlmostEqual(claim["z_to_meters"], survey_foot_m, places=12)
        with np.load(self.output / "points.npz", allow_pickle=False) as output:
            np.testing.assert_allclose(output["points"][:, :2], expected_points[:, :2] * survey_foot_m,
                                       atol=1e-8, rtol=0)
        self.assertGreater(len(xy), 600)
        source_x, source_y = Transformer.from_crs(4326, source_xy_crs, always_xy=True).transform(
            xy[:, 0], xy[:, 1], errcheck=True,
        )
        self.assert_within_scan(np.column_stack((source_x, source_y)), expected_points, tolerance=1e-4)
        source_elevations = 500 + 0.4 * (source_x - x.min()) + 0.5 * (source_y - y.min())
        np.testing.assert_allclose(elevations, source_elevations, atol=0.1, rtol=0)

        self.output = self.folder / "metric_contours"
        metric_xy, metric_elevations, _ = self.load_outputs(
            self.run_preprocess(source, "--units", "m", grid_size=None),
            expected_points, source_xy_crs=source_xy_crs, grid_size=256,
            units="m", axis_units=("m", "m", "m"),
        )
        np.testing.assert_allclose(metric_xy, xy, atol=1e-9, rtol=0)
        np.testing.assert_allclose(metric_elevations, elevations * survey_foot_m, atol=1e-9, rtol=0)

    def test_laz_can_assign_missing_crs_and_convert_international_foot_elevations(self):
        source_crs = CRS.from_epsg(32613)
        points = np.array([
            (500_000 + 5 * col, 4_400_000 + 5 * row, 900 + 2 * col + 3 * row)
            for row in range(10) for col in range(10)
        ], dtype=float)
        header = laspy.LasHeader(point_format=3, version="1.2")
        source = self.folder / "no_crs.laz"
        write_laz(source, header, points)

        result = self.run_preprocess(source, "--source-crs", "EPSG:32613", "--z-unit", "ft")
        points[:, 2] *= 0.3048
        xy, elevations, metadata = self.load_outputs(
            result, points, source_xy_crs=source_crs, axis_units=("m", "m", "ft"),
        )
        self.assertEqual(CRS.from_user_input(metadata["crs"]), source_crs)
        source_metadata = metadata["sources"][0]["metadata"]
        self.assertEqual(source_metadata["source_z_unit"], "ft")
        self.assertAlmostEqual(source_metadata["z_to_meters"], 0.3048, places=12)

        self.output = self.folder / "survey_feet_contours"
        survey_xy, survey_elevations, _ = self.load_outputs(
            self.run_preprocess(source, "--source-crs", "EPSG:32613", "--z-unit", "ft", "--units", "us-ft"),
            points, source_xy_crs=source_crs, units="us-ft", axis_units=("us-ft", "us-ft", "us-ft"),
        )
        np.testing.assert_allclose(survey_xy, xy, atol=1e-9, rtol=0)
        np.testing.assert_allclose(survey_elevations * METERS_PER_UNIT["us-ft"],
                                   elevations * METERS_PER_UNIT["ft"], atol=1e-9, rtol=0)

    def test_local_laz_can_declare_input_xy_units(self):
        points = np.array([
            (1_000 + 5 * col, 2_000 + 5 * row, 100 + 2 * col + 3 * row)
            for row in range(10) for col in range(10)
        ], dtype=float)
        source = self.folder / "local.laz"
        write_laz(source, laspy.LasHeader(point_format=3, version="1.2"), points)

        metric_points = points.copy()
        metric_points[:, :2] *= METERS_PER_UNIT["us-ft"]
        result = self.run_preprocess(source, "--xy-unit", "us-ft", "--z-unit", "m")
        xy, elevations, metadata = self.load_outputs(
            result, metric_points, axis_units=("us-ft", "us-ft", "m"),
        )
        self.assertIsNone(metadata["crs"])
        self.assertEqual(metadata["source_xy_unit"], "us-ft")
        self.assert_within_scan(xy, points)
        expected_elevations = 100 + 0.4 * (xy[:, 0] - 1_000) + 0.6 * (xy[:, 1] - 2_000)
        np.testing.assert_allclose(elevations, expected_elevations, atol=1e-8, rtol=0)

    def test_legacy_laz_converts_geotiff_vertical_units(self):
        source_crs = CRS.from_epsg(32613)
        points = np.array([
            (500_000 + 5 * col, 4_400_000 + 5 * row, 900 + 2 * col + 3 * row)
            for row in range(10) for col in range(10)
        ], dtype=float)
        header = laspy.LasHeader(point_format=3, version="1.2")
        header.add_crs(source_crs)
        geokeys, = header.vlrs.get("GeoKeyDirectoryVlr")
        # GeoTIFF vertical units key (4099), inline EPSG international foot code (9002).
        geokeys.geo_keys.append(GeoKeyEntryStruct(4099, 0, 1, 9002))
        geokeys.geo_keys_header.number_of_keys = len(geokeys.geo_keys)
        source = self.folder / "legacy_vertical_unit.laz"
        write_laz(source, header, points)

        points[:, 2] *= 0.3048
        _, _, metadata = self.load_outputs(
            self.run_preprocess(source), points, source_xy_crs=source_crs, axis_units=("m", "m", "ft"),
        )
        self.assertEqual(CRS.from_user_input(metadata["crs"]), source_crs)
        source_metadata = metadata["sources"][0]["metadata"]
        self.assertEqual(source_metadata["source_z_unit"], "ft")
        self.assertAlmostEqual(source_metadata["z_to_meters"], 0.3048, places=12)

    def test_zip_shapefile_reads_dbf_elevation_and_projection(self):
        stem = self.folder / "scan"
        points = np.array([
            (500_000 + 4 * col, 4_400_000 + 4 * row, 1_000 + 3 * col + 2 * row)
            for row in range(12) for col in range(12)
        ], dtype=float)
        with (
            stem.with_suffix(".shp").open("wb") as shp,
            stem.with_suffix(".shx").open("wb") as shx,
            stem.with_suffix(".dbf").open("wb") as dbf,
            shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POINT) as writer,
        ):
            writer.field("HEIGHT_M", "N", size=10, decimal=2)
            for x, y, z in points:
                writer.point(x, y)
                writer.record(z)

        crs = CRS.from_epsg(32613)
        stem.with_suffix(".prj").write_text(crs.to_wkt(), encoding="utf-8")
        source = self.folder / "shapefile.zip"
        with ZipFile(source, "w") as archive:
            for suffix in (".shp", ".shx", ".dbf", ".prj"):
                archive.write(stem.with_suffix(suffix), arcname=f"nested/scan{suffix}")
            archive.writestr("nested/scan.shp.xml", "<metadata><title>Scan</title></metadata>")
            archive.writestr("nested/index.geojson", json.dumps({
                "type": "Polygon",
                "coordinates": [[[-105, 39], [-105, 40], [-104, 40], [-105, 39]]],
            }))

        result = self.run_preprocess(source, "--elevation-field", "HEIGHT_M")
        xy, elevations, metadata = self.load_outputs(result, points, source_xy_crs=crs)
        self.assertEqual(CRS.from_user_input(metadata["crs"]), crs)
        self.assertEqual(metadata["xml_metadata"]["nested/scan.shp.xml"]["tag"], "metadata")
        self.assertTrue(any("Skipped nested/index.geojson" in msg for msg in metadata["warnings"]))
        back_to_utm = Transformer.from_crs(4326, crs, always_xy=True)
        x, y = back_to_utm.transform(xy[:, 0], xy[:, 1])
        self.assert_within_scan(np.column_stack((x, y)), points)
        expected_elevations = 1_000 + 0.75 * (x - 500_000) + 0.50 * (y - 4_400_000)
        np.testing.assert_allclose(elevations, expected_elevations, atol=3.0, rtol=0)

    def test_zip_geojson_reads_three_dimensional_point_geometry(self):
        points = np.array([
            (-105 + 0.0001 * col, 39.75 + 0.00015 * row, 1_710 + 2 * col + 3 * row)
            for row in range(12) for col in range(12)
        ])
        features = [
            {"type": "Feature", "properties": {},
             "geometry": {"type": "Point", "coordinates": point.tolist()}}
            for point in points
        ]
        source = self.folder / "geojson.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("elevation.geojson", json.dumps({
                "type": "FeatureCollection", "features": features,
            }))

        xy, elevations, _ = self.load_outputs(
            self.run_preprocess(source), points, source_xy_crs=4326,
        )
        self.assert_within_scan(xy, points)
        expected_elevations = 1_710 + 20_000 * (xy[:, 0] + 105) + 20_000 * (xy[:, 1] - 39.75)
        np.testing.assert_allclose(elevations, expected_elevations, atol=3.0, rtol=0)

    def test_flat_scan_produces_preview_without_inventing_isolines(self):
        source = self.folder / "flat.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("flat.geojson", json.dumps({
                "type": "MultiPoint",
                "coordinates": [[x, y, 123] for x in range(5) for y in range(5)],
            }))
        result = self.run_preprocess(source)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        contours = json.loads((self.output / "contour.geojson").read_text(encoding="utf-8"))
        self.assertEqual(contours["features"], [])
        self.assertTrue((self.output / "contour.png").is_file())

    def test_zip_without_elevations_fails(self):
        features = [
            {"type": "Feature", "properties": {},
             "geometry": {"type": "Point", "coordinates": [-105 + i / 1_000, 39.5 + j / 1_000]}}
            for i in range(3) for j in range(3)
        ]
        source = self.folder / "missing_elevations.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("footprints.geojson", json.dumps({
                "type": "FeatureCollection", "features": features,
            }))

        result = self.run_preprocess(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("elevation", result.stderr.lower())
        self.assertFalse((self.output / "contour.geojson").exists())

    def test_zip_with_a_member_outside_its_root_fails(self):
        source = self.folder / "invalid_paths.zip"
        with ZipFile(source, "w") as archive:
            archive.writestr("../escaped.geojson", "{}")

        result = self.run_preprocess(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("escaped.geojson", result.stderr)


if __name__ == "__main__":
    unittest.main()
