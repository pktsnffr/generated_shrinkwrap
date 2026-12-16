"""Checks for the optional terrain-backed LiDAR preview."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import laspy
import numpy as np
from pyproj import CRS, Transformer


HAS_RASTERIO = importlib.util.find_spec("rasterio") is not None
if HAS_RASTERIO:
    import rasterio
    from rasterio.transform import from_bounds, from_origin

COMMAND = Path(__file__).resolve().parents[1] / "lidar_terrain.py"


@unittest.skipUnless(HAS_RASTERIO, "terrain previews require the optional rasterio dependency")
class TerrainTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.scan = self.folder / "scan.las"
        self.raster = self.folder / "terrain.tif"
        self.output = self.folder / "output"
        x, y = np.meshgrid(500_000 + np.arange(8), 4_400_000 + np.arange(8))
        header = laspy.LasHeader(point_format=6, version="1.4")
        header.add_crs(CRS.from_epsg(32610))
        scan = laspy.LasData(header)
        scan.x, scan.y, scan.z = x.ravel(), y.ravel(), (x + y - 4_900_000).ravel()
        scan.write(self.scan)
        values = np.tile(np.arange(7, -1, -1, dtype=np.float32)[:, None], (1, 8))
        values[4, 4] = -9999
        with rasterio.open(self.raster, "w", driver="GTiff", width=8, height=8, count=3,
                           dtype="float32", crs="EPSG:32610", nodata=-9999,
                           transform=from_origin(499_999.5, 4_400_007.5, 1, 1)) as raster:
            raster.write(np.full((8, 8), 50, dtype=np.float32), 1)
            raster.write(np.full((8, 8), 60, dtype=np.float32), 2)
            raster.write(values, 3)
            raster.descriptions = ("min", "mean", "idw")
            raster.scales = (1, 1, 2)
            raster.offsets = (0, 0, 10)

    def run_terrain(self, *options):
        return subprocess.run(
            [sys.executable, str(COMMAND), str(self.scan), str(self.raster),
             "--output-dir", str(self.output), "--grid-size", "8", *options],
            capture_output=True, text=True, timeout=60,
        )

    def test_aligns_idw_band_and_keeps_nodata_and_units(self):
        result = self.run_terrain()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((self.output / "terrain_metadata.json").read_text())
        self.assertEqual(metadata["terrain"]["selected_band"], 3)
        self.assertEqual(metadata["terrain"]["bands"][2]["description"], "idw")
        self.assertEqual(metadata["terrain"]["bands"][2]["nodata"], -9999)
        self.assertEqual(metadata["terrain"]["bands"][2]["scale"], 2)
        self.assertEqual(metadata["terrain"]["overlapping_preview_cells"], 63)
        with np.load(self.output / "terrain.npz", allow_pickle=False) as result_data:
            terrain = result_data["terrain"]
            self.assertEqual(terrain.shape, (8, 8))
            self.assertAlmostEqual(terrain[0, 0], 10)
            self.assertAlmostEqual(terrain[-1, 0], 24)
            self.assertTrue(np.isnan(terrain[3, 4]))
            self.assertTrue(np.isfinite(result_data["lidar_z"]).all())
        self.assertTrue((self.output / "terrain_contour.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_explicit_band_and_output_collision(self):
        result = self.run_terrain("--band", "2")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.output / "terrain.npz", allow_pickle=False) as result_data:
            np.testing.assert_allclose(result_data["terrain"], 60)
        original = (self.output / "terrain_metadata.json").read_bytes()
        result = self.run_terrain("--band", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual((self.output / "terrain_metadata.json").read_bytes(), original)

    def test_reprojects_terrain_to_lidar_grid(self):
        convert = Transformer.from_crs(32610, 4326, always_xy=True)
        west, south = convert.transform(499_999.5, 4_399_999.5)
        east, north = convert.transform(500_007.5, 4_400_007.5)
        with rasterio.open(self.raster, "w", driver="GTiff", width=8, height=8, count=1,
                           dtype="float32", crs="EPSG:4326", nodata=-9999,
                           transform=from_bounds(west, south, east, north, 8, 8)) as raster:
            raster.write(np.tile(np.arange(7, -1, -1, dtype=np.float32)[:, None], (1, 8)), 1)
        result = self.run_terrain()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.output / "terrain.npz", allow_pickle=False) as result_data:
            terrain = result_data["terrain"]
            self.assertGreater(np.isfinite(terrain).sum(), 40)
            self.assertGreater(np.nanmean(terrain[-1]), np.nanmean(terrain[0]))

    def test_rejects_invalid_band_missing_crs_and_nonoverlap(self):
        result = self.run_terrain("--band", "4")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("band", result.stderr.lower())
        self.assertFalse(self.output.exists())

        with rasterio.open(self.raster, "w", driver="GTiff", width=8, height=8, count=1,
                           dtype="float32", transform=from_origin(0, 8, 1, 1)) as raster:
            raster.write(np.ones((8, 8), dtype=np.float32), 1)
        result = self.run_terrain()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("coordinate reference system", result.stderr.lower())
        self.assertFalse(self.output.exists())

        with rasterio.open(self.raster, "w", driver="GTiff", width=8, height=8, count=1,
                           dtype="float32", crs="EPSG:32610",
                           transform=from_origin(400_000, 4_300_000, 1, 1)) as raster:
            raster.write(np.ones((8, 8), dtype=np.float32), 1)
        result = self.run_terrain()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no valid data", result.stderr.lower())
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
