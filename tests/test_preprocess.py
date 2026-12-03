"""End-to-end checks for the Topo Shrinko preprocessing command."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import laspy
import numpy as np
import shapefile
from pyproj import CRS, Transformer


COMMAND = Path(__file__).resolve().parents[1] / "lidar_preprocess.py"


class PreprocessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.output = self.folder / "output"

    def run_preprocess(self, source, *options):
        return subprocess.run(
            [
                sys.executable, str(COMMAND), str(source), "--output-dir", str(self.output),
                "--grid-size", "24", "--levels", "6", *options,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def load_outputs(self, result, expected_points):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.output / "points.npz", allow_pickle=False) as output:
            points = output["points"]
        self.assertEqual(points.dtype, np.dtype("float64"))
        self.assertEqual(points.shape, expected_points.shape)

        def sorted_points(xyz):
            return xyz[np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))]

        np.testing.assert_allclose(
            sorted_points(points), sorted_points(expected_points), rtol=0, atol=1e-9,
        )
        metadata = json.loads((self.output / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["point_count"], len(expected_points))
        self.assertEqual(metadata["contour"]["grid_size"], 24)

        contours = json.loads((self.output / "contour.geojson").read_text(encoding="utf-8"))
        self.assertEqual(contours["type"], "FeatureCollection")
        self.assertEqual(metadata["contour"]["feature_count"], len(contours["features"]))
        vertices, elevations = [], []
        for feature in contours["features"]:
            geometry = feature["geometry"]
            self.assertIn(geometry["type"], ("LineString", "MultiLineString"))
            lines = geometry["coordinates"]
            if geometry["type"] == "LineString":
                lines = [lines]
            for line in lines:
                self.assertGreaterEqual(len(line), 2)
                vertices.extend(vertex[:2] for vertex in line)
                elevations.extend([feature["properties"]["elevation"]] * len(line))
        self.assertGreaterEqual(len(set(elevations)), 3)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertTrue(np.isfinite(elevations).all())
        self.assertGreaterEqual(min(elevations), expected_points[:, 2].min())
        self.assertLessEqual(max(elevations), expected_points[:, 2].max())

        preview = (self.output / "contour.png").read_bytes()
        self.assertEqual(preview[:8], b"\x89PNG\r\n\x1a\n")
        self.assertGreater(len(preview), 500)
        return np.asarray(vertices), np.asarray(elevations), metadata

    def assert_within_scan(self, xy, points):
        coordinate_tolerance = 1e-8
        self.assertTrue(np.all(xy.min(axis=0) >= points[:, :2].min(axis=0) - coordinate_tolerance))
        self.assertTrue(np.all(xy.max(axis=0) <= points[:, :2].max(axis=0) + coordinate_tolerance))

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

        xy, elevations, metadata = self.load_outputs(self.run_preprocess(source), expected_points)
        self.assertIsNone(metadata["crs"])
        self.assertTrue(metadata["warnings"])
        self.assert_within_scan(xy, expected_points)
        expected_elevations = 123.125 + (xy[:, 0] - x.min()) + (xy[:, 1] - y.min())
        np.testing.assert_allclose(elevations, expected_elevations, atol=3.0, rtol=0)
        with np.load(self.output / "points.npz", allow_pickle=False) as output:
            np.testing.assert_array_equal(output["classification"], scan.classification)
            np.testing.assert_array_equal(output["return_number"], scan.return_number)
            np.testing.assert_array_equal(output["number_of_returns"], scan.number_of_returns)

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
        xy, elevations, metadata = self.load_outputs(result, points)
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

        xy, elevations, metadata = self.load_outputs(self.run_preprocess(source), points)
        self.assertEqual(CRS.from_user_input(metadata["crs"]), CRS.from_epsg(4326))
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
