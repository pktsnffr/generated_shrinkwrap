"""End-to-end checks for Topo Shrinko's above-surface volume command."""

from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


COMMAND = Path(__file__).resolve().parents[1] / "lidar_volume.py"
STL_TRIANGLE = np.dtype([
    ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("flags", "<u2"),
])


class VolumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.input = self.folder / "surface.npz"
        self.output = self.folder / "volume"
        self.origin = np.array([500_000.125, 4_400_000.25, 103.5])
        self.x = np.array([0.0, 2.0, 5.5])
        self.y = np.array([0.0, 1.25, 4.0])
        self.z = np.array([[0.0, 4.0, 2.0], [1.0, 6.0, 0.0], [5.0, 3.0, 8.0]])
        np.savez(self.input, x=self.x + self.origin[0], y=self.y + self.origin[1], z=self.z + self.origin[2])

    def run_volume(self, *options):
        return subprocess.run(
            [sys.executable, str(COMMAND), str(self.input), "--output-dir", str(self.output), *options],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def read_outputs(self, result, height):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((self.output / "volume_metadata.json").read_text(encoding="utf-8"))
        np.testing.assert_array_equal(metadata["mesh_origin"], self.origin)
        self.assertAlmostEqual(metadata["top_elevation_m"], self.origin[2] + height, places=10)
        self.assertAlmostEqual(metadata["height_m"], height, places=10)

        # The roof integral in each cell is its area times the six-vertex mean
        # over the two triangles. The lower-left and upper-right are counted twice.
        ground_integral = (2.5 * 17 + 4.375 * 16 + 5.5 * 19 + 9.625 * 31) / 6
        design_volume = 22 * height - ground_integral
        self.assertAlmostEqual(metadata["volume_m3"], design_volume, places=10)

        contents = (self.output / "volume.stl").read_bytes()
        self.assertGreaterEqual(len(contents), 84)
        triangle_count, = struct.unpack_from("<I", contents, 80)
        self.assertEqual(len(contents), 84 + 50 * triangle_count)
        self.assertEqual(metadata["triangle_count"], triangle_count)
        return metadata, np.frombuffer(contents, count=triangle_count, offset=84, dtype=STL_TRIANGLE)

    def test_cuboid_height_produces_watertight_air_volume(self):
        height = 11.1
        metadata, triangles = self.read_outputs(self.run_volume("--height", str(height)), height)
        faces = triangles["vertices"].astype(float)
        self.assertTrue(np.isfinite(faces).all())
        np.testing.assert_array_equal(faces.min(axis=(0, 1)), [0, 0, 0])
        xmax, ymax, top = faces.max(axis=(0, 1))
        self.assertEqual(xmax, self.x[-1])
        self.assertEqual(ymax, self.y[-1])
        self.assertAlmostEqual(top, height, places=5)

        a, b, c = faces.transpose(1, 0, 2)
        area_vectors = np.cross(b - a, c - a) / 2
        areas = np.linalg.norm(area_vectors, axis=1, keepdims=True)
        self.assertTrue(np.all(areas > 0))
        np.testing.assert_allclose(triangles["normal"], area_vectors / areas, rtol=0, atol=3e-6)

        edges = Counter()
        for face in faces:
            points = list(map(tuple, face))
            edges.update(zip(points, points[1:] + points[:1]))
        for (start, end), count in edges.items():
            self.assertEqual(count, 1)
            self.assertEqual(edges[end, start], 1)
        vertex_count = len(np.unique(faces.reshape(-1, 3), axis=0))
        self.assertEqual(vertex_count - len(edges) // 2 + len(faces), 2)

        floor_faces = faces[area_vectors[:, 2] < 0]
        grid = np.stack((*np.meshgrid(self.x, self.y), self.z), axis=-1)
        expected_floor = set()
        for row in range(len(self.y) - 1):
            for col in range(len(self.x) - 1):
                lower_left = tuple(grid[row, col])
                lower_right = tuple(grid[row, col + 1])
                upper_left = tuple(grid[row + 1, col])
                upper_right = tuple(grid[row + 1, col + 1])
                expected_floor.add(frozenset((lower_left, lower_right, upper_right)))
                expected_floor.add(frozenset((lower_left, upper_left, upper_right)))
        self.assertEqual({frozenset(map(tuple, face)) for face in floor_faces}, expected_floor)

        lid = area_vectors[:, 2] > 0
        np.testing.assert_array_equal(faces[lid, :, 2], top)
        self.assertAlmostEqual(area_vectors[lid, 2].sum(), 22)
        for face in faces[area_vectors[:, 2] == 0]:
            lateral_face = any(np.all(face[:, axis] == bound)
                               for axis, bounds in enumerate(((0, xmax), (0, ymax)))
                               for bound in bounds)
            self.assertTrue(lateral_face)

        signed_volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
        self.assertGreater(signed_volume, 0)
        self.assertAlmostEqual(metadata["stl_volume_m3"], signed_volume, places=8)
        self.assertAlmostEqual(signed_volume, metadata["volume_m3"], places=4)
        self.assertGreater(abs(signed_volume - metadata["volume_m3"]), 1e-8)

    def test_clearance_sets_lid_above_the_highest_surface_elevation(self):
        clearance = 2.75
        height = self.z.max() + clearance
        _, triangles = self.read_outputs(self.run_volume("--clearance", str(clearance)), height)
        self.assertAlmostEqual(triangles["vertices"][..., 2].max(), height, places=6)

    def test_height_that_touches_or_intersects_surface_is_rejected(self):
        for height in (8, 7.5):
            with self.subTest(height=height):
                result = self.run_volume("--height", str(height))
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stderr.lower(), r"height|relief|lid|top")
                self.assertFalse((self.output / "volume.stl").exists())
                self.assertFalse((self.output / "volume_metadata.json").exists())

    def test_positive_clearance_that_collapses_at_stl_precision_is_rejected(self):
        small_clearance = 2.0**-27
        # These distinct roof and lid heights round up to the same float32 value.
        roof = np.array([[0.0, 0.0], [0.0, 1.0 + small_clearance]])
        np.savez(self.input, x=self.x[:2], y=self.y[:2], z=roof)
        result = self.run_volume("--clearance", str(small_clearance))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("precision", result.stderr.lower())
        self.assertFalse((self.output / "volume.stl").exists())


if __name__ == "__main__":
    unittest.main()
