"""End-to-end checks for the Topo Shrinko surface command."""

from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


COMMAND = Path(__file__).resolve().parents[1] / "lidar_surface.py"
STL_TRIANGLE = np.dtype([
    ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("flags", "<u2"),
])


def scan_points():
    """Make a terrain tile with isolated high returns and an unsampled interior."""
    ground = [(dx, dy, 100 + 0.02 * dx + 0.06 * dy)
              for dx in (0, 8, 17, 34) for dy in (0, 6, 20, 27)]
    ground.extend([(31.17, 24.63, 125), (31.17, 24.63, 120)])
    canopy = [(15.33, 12.82, 155), (34, 25.7, 127)]
    building = [(40, -5, 600)]
    points = np.array(ground + canopy + building) + [500_000.0, 4_400_000.0, 200.0]
    classes = np.array([2] * len(ground) + [5] * len(canopy) + [6], dtype=np.uint8)
    return points, classes


def steep_feature_points():
    """Make a low ground plane, a steep-walled roof, and an unselected high return."""
    xmax, ymax = 26.0000001, 21.0000001
    roof_x, roof_y = (8.35, 12.2), (6.4, 11.1)
    ground = [(x, y, 0) for x in np.linspace(0, xmax - 0.35, 30) for y in np.linspace(0, ymax - 0.2, 24)
              if not (roof_x[0] <= x <= roof_x[1] and roof_y[0] <= y <= roof_y[1])]
    roof = [(x, y, 12) for x in np.linspace(*roof_x, 11) for y in np.linspace(*roof_y, 12)]
    wall = [(roof_x[0], y, height) for y in np.linspace(*roof_y, 12) for height in (3, 6, 9)]
    points = np.array(ground + roof + wall + [(xmax, ymax, 27)]) + [500_000.03, 4_400_000.07, 120.11]
    classes = np.array([2] * len(ground) + [6] * (len(roof) + len(wall)) + [5], dtype=np.uint8)
    return points, classes


def heights_at(x, y, z, xy):
    """Read the height from the triangle with the matching projected XY."""
    px, py = xy.T
    ix = np.clip(np.searchsorted(x, px, side="right") - 1, 0, len(x) - 2)
    iy = np.clip(np.searchsorted(y, py, side="right") - 1, 0, len(y) - 2)
    tx = (px - x[ix]) / (x[ix + 1] - x[ix])
    ty = (py - y[iy]) / (y[iy + 1] - y[iy])
    lower = (1 - tx) * z[iy, ix] + (tx - ty) * z[iy, ix + 1] + ty * z[iy + 1, ix + 1]
    upper = (1 - ty) * z[iy, ix] + (ty - tx) * z[iy + 1, ix] + tx * z[iy + 1, ix + 1]
    return np.where(tx >= ty, lower, upper)


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.input = self.folder / "points.npz"

    def run_surface(self, output, *options):
        return subprocess.run(
            [sys.executable, str(COMMAND), str(self.input), "--output-dir", str(output), *options],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def assert_completed(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def read_mesh(self, path):
        contents = path.read_bytes()
        self.assertGreaterEqual(len(contents), 84)
        triangle_count, = struct.unpack_from("<I", contents, 80)
        self.assertEqual(len(contents), 84 + 50 * triangle_count)
        return np.frombuffer(contents, count=triangle_count, offset=84, dtype=STL_TRIANGLE)

    def assert_mesh_matches_grid(self, triangles, x, y, z, origin):
        triangle_count = len(triangles)
        self.assertEqual(triangle_count, 2 * (len(x) - 1) * (len(y) - 1))
        vertices = triangles["vertices"]
        self.assertTrue(np.isfinite(vertices).all())

        xy = np.meshgrid(x, y)
        grid = (np.stack((*xy, z), axis=-1) - origin).astype("<f4")
        face_sets = [frozenset(map(tuple, face)) for face in vertices]
        expected_faces = set()
        for row in range(len(y) - 1):
            for col in range(len(x) - 1):
                lower_left = tuple(grid[row, col])
                lower_right = tuple(grid[row, col + 1])
                upper_left = tuple(grid[row + 1, col])
                upper_right = tuple(grid[row + 1, col + 1])
                expected_faces.add(frozenset((lower_left, lower_right, upper_right)))
                expected_faces.add(frozenset((lower_left, upper_right, upper_left)))
        self.assertEqual(set(face_sets), expected_faces)
        self.assertEqual(len(set(face_sets)), triangle_count)

        faces = vertices.astype(float)
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        self.assertTrue(np.all(normals[:, 2] > 0))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        np.testing.assert_allclose(triangles["normal"], normals, rtol=0, atol=3e-6)

        edges = Counter()
        for face in vertices:
            corners = list(map(tuple, face))
            for a, b in zip(corners, corners[1:] + corners[:1]):
                edges[tuple(sorted((a, b)))] += 1
        exposed_edges = [edge for edge, count in edges.items() if count == 1]
        self.assertTrue(all(count in (1, 2) for count in edges.values()))
        self.assertEqual(len(exposed_edges), 2 * (len(x) + len(y) - 2))
        xmin, xmax = grid[0, 0, 0], grid[0, -1, 0]
        ymin, ymax = grid[0, 0, 1], grid[-1, 0, 1]
        for a, b in exposed_edges:
            vertical = a[0] == b[0] and a[0] in (xmin, xmax)
            horizontal = a[1] == b[1] and a[1] in (ymin, ymax)
            self.assertTrue(vertical or horizontal)

    def test_surface_covers_selected_returns_with_a_continuous_open_mesh(self):
        points, classes = scan_points()
        np.savez(self.input, points=points, classification=classes)
        output = self.folder / "surface"
        resolution = 18
        self.assert_completed(self.run_surface(
            output, "--resolution", str(resolution), "--classes", "2,5",
            "--tension", "0.75", "--stiffness", "0.3", "--stretch", "0.1", "--side-suction", "0",
        ))

        with np.load(output / "surface.npz", allow_pickle=False) as surface:
            x, y, z = surface["x"], surface["y"], surface["z"]
        self.assertEqual(x.shape, (resolution,))
        self.assertEqual(y.shape, (resolution,))
        self.assertEqual(z.shape, (resolution, resolution))
        for axis in (x, y, z):
            self.assertEqual(axis.dtype, np.dtype("float64"))
            self.assertTrue(np.isfinite(axis).all())
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertTrue(np.all(np.diff(y) > 0))

        selected = points[classes != 6]
        low, high = selected.min(axis=0), selected.max(axis=0)
        np.testing.assert_allclose([x[0], y[0]], low[:2], rtol=0, atol=1e-8)
        np.testing.assert_allclose([x[-1], y[-1]], high[:2], rtol=0, atol=1e-8)
        margin = heights_at(x, y, z, selected[:, :2]) - selected[:, 2]
        self.assertGreaterEqual(margin.min(), -1e-8)
        self.assertLess(z.max(), points[classes == 6, 2].min())

        metadata = json.loads((output / "surface_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["units"], {"x": "m", "y": "m", "z": "m"})
        origin = np.asarray(metadata["mesh_origin"])
        self.assertEqual(origin.shape, (3,))
        np.testing.assert_allclose(origin[:2], [x[0], y[0]], rtol=0, atol=1e-8)
        self.assert_mesh_matches_grid(self.read_mesh(output / "surface.stl"), x, y, z, origin)
        preview = (output / "surface.png").read_bytes()
        self.assertEqual(preview[:8], b"\x89PNG\r\n\x1a\n")
        self.assertGreater(len(preview), 500)

    def test_stretch_draws_the_sheet_down_and_unclassified_points_work(self):
        points, classes = scan_points()
        points = points[classes != 6]
        np.savez(self.input, points=points)
        flat_output = self.folder / "flat"
        pulled_output = self.folder / "pulled"
        self.assert_completed(self.run_surface(flat_output, "--resolution", "16", "--stretch", "0",
                                              "--side-suction", "0"))
        self.assert_completed(self.run_surface(pulled_output, "--resolution", "16", "--stretch", "1",
                                              "--side-suction", "0"))
        with np.load(flat_output / "surface.npz", allow_pickle=False) as surface:
            np.testing.assert_allclose(surface["z"], points[:, 2].max(), rtol=0, atol=1e-8)
        with np.load(pulled_output / "surface.npz", allow_pickle=False) as surface:
            self.assertLess(surface["z"].min(), points[:, 2].max() - 1)
            heights = heights_at(surface["x"], surface["y"], surface["z"], points[:, :2])
            self.assertGreaterEqual((heights - points[:, 2]).min(), -1e-8)

    def test_class_filter_requires_classification(self):
        points, _ = scan_points()
        np.savez(self.input, points=points)
        output = self.folder / "filtered"
        result = self.run_surface(output, "--resolution", "16", "--classes", "2", "--side-suction", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("classification", result.stderr.lower())
        self.assertFalse((output / "surface.npz").exists())

    def test_tension_and_stiffness_each_change_a_pulled_surface(self):
        points, classes = scan_points()
        np.savez(self.input, points=points[classes != 6])
        surfaces = {}
        for label, tension, stiffness in (("none", 0, 0), ("tension", 1, 0), ("stiffness", 0, 1)):
            output = self.folder / label
            self.assert_completed(self.run_surface(
                output, "--resolution", "16", "--stretch", "0.1",
                "--tension", str(tension), "--stiffness", str(stiffness), "--side-suction", "0",
            ))
            with np.load(output / "surface.npz", allow_pickle=False) as surface:
                surfaces[label] = surface["z"]

        self.assertGreater(np.max(np.abs(surfaces["tension"] - surfaces["none"])), 0.01)
        self.assertGreater(np.max(np.abs(surfaces["stiffness"] - surfaces["none"])), 0.01)
        self.assertGreater(np.max(np.abs(surfaces["stiffness"] - surfaces["tension"])), 0.01)

    def test_side_suction_draws_in_steep_sides_with_all_returns_below_stl(self):
        points, classes = steep_feature_points()
        np.savez(self.input, points=points, classification=classes)
        first_pass = self.folder / "above_only"
        wrapped = self.folder / "side_wrapped"
        options = ["--resolution", "18", "--classes", "2,6", "--stretch", "0.1"]
        self.assert_completed(self.run_surface(first_pass, *options, "--side-suction", "0"))
        self.assert_completed(self.run_surface(wrapped, *options))

        # Sample the strip immediately outside the west facade between ground returns.
        strip_x, strip_y = np.meshgrid(np.linspace(7.15, 8.1, 11), np.linspace(7.1, 10.4, 11))
        strip = np.column_stack((strip_x.ravel(), strip_y.ravel())) + points[:, :2].min(axis=0)
        with np.load(first_pass / "surface.npz", allow_pickle=False) as first:
            first_mean = heights_at(first["x"], first["y"], first["z"], strip).mean()
            self.assertLess(first["x"][-1], points[:, 0].max())
            self.assertLess(first["y"][-1], points[:, 1].max())
            self.assertLess(first["z"].max(), points[:, 2].max())
        with np.load(wrapped / "surface.npz", allow_pickle=False) as surface:
            x, y, z = surface["x"], surface["y"], surface["z"]
        self.assertEqual(z.shape, (len(y), len(x)))
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertTrue(np.all(np.diff(y) > 0))
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose([x[0], y[0]], points[:, :2].min(axis=0), rtol=0, atol=1e-8)
        np.testing.assert_allclose([x[-1], y[-1]], points[:, :2].max(axis=0), rtol=0, atol=1e-8)
        self.assertGreaterEqual((heights_at(x, y, z, points[:, :2]) - points[:, 2]).min(), -1e-8)
        self.assertLess(heights_at(x, y, z, strip).mean(), first_mean - 0.05)

        metadata = json.loads((wrapped / "surface_metadata.json").read_text(encoding="utf-8"))
        wrap = metadata["side_wrap"]
        self.assertEqual(wrap["point_count"], len(points))
        self.assertGreater(wrap["lowered_vertices"], 0)
        self.assertGreaterEqual(wrap["minimum_clearance_m"], -1e-8)
        self.assertGreaterEqual(wrap["stl_minimum_clearance_m"], -1e-8)

        # Use the actual quantized STL vertices to query the output triangles.
        triangles = self.read_mesh(wrapped / "surface.stl")
        vertices = np.unique(triangles["vertices"].reshape(-1, 3), axis=0)
        stl_x, ix = np.unique(vertices[:, 0].astype(float), return_inverse=True)
        stl_y, iy = np.unique(vertices[:, 1].astype(float), return_inverse=True)
        stl_z = np.full((len(stl_y), len(stl_x)), np.nan)
        stl_z[iy, ix] = vertices[:, 2]
        self.assertTrue(np.isfinite(stl_z).all())
        self.assertEqual(stl_z.shape, z.shape)
        self.assert_mesh_matches_grid(triangles, stl_x, stl_y, stl_z, np.zeros(3))

        origin = np.asarray(metadata["mesh_origin"])
        local_points = points - origin
        self.assertLessEqual(stl_x[0], local_points[:, 0].min())
        self.assertLessEqual(stl_y[0], local_points[:, 1].min())
        self.assertGreaterEqual(stl_x[-1], local_points[:, 0].max())
        self.assertGreaterEqual(stl_y[-1], local_points[:, 1].max())
        clearance = heights_at(stl_x, stl_y, stl_z, local_points[:, :2]) - local_points[:, 2]
        self.assertGreaterEqual(clearance.min(), -1e-8)
        stl_strip = heights_at(stl_x, stl_y, stl_z, strip - origin[:2]) + origin[2]
        self.assertLess(stl_strip.mean(), first_mean - 0.05)


if __name__ == "__main__":
    unittest.main()
