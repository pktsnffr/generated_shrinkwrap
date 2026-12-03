"""CLI checks for previewing and cropping binary STL meshes."""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


COMMAND = Path(__file__).resolve().parents[1] / "lidar_surface.py"


def write_stl(path):
    """Write two adjacent quadrilaterals, each made of two triangles."""
    records = []
    for x in (1, 2):
        lower_left = (x, -1, x)
        lower_right = (x + 1, -1, x + 1)
        upper_left = (x, 1, x + 2)
        upper_right = (x + 1, 1, x + 3)
        for face in ((lower_left, lower_right, upper_right), (lower_left, upper_right, upper_left)):
            a, b, c = np.asarray(face)
            normal = np.cross(b - a, c - a)
            normal = normal / np.linalg.norm(normal)
            records.append(struct.pack("<12fH", *normal, *a, *b, *c, 0))
    header = b"Topo Shrinko test mesh".ljust(80, b"\0")
    path.write_bytes(header + struct.pack("<I", len(records)) + b"".join(records))


class STLPreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.output = self.folder / "preview.png"

    def run_preview(self, source, *options):
        return subprocess.run(
            [sys.executable, str(COMMAND), "preview-stl", str(source), "--output", str(self.output), *options],
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_cropped_preview_renders_only_complete_triangles(self):
        source = self.folder / "surface.stl"
        write_stl(source)
        # Both triangles on the right cross xmax, while both on the left fit.
        result = self.run_preview(source, "--bounds", "1", "-1", "2.25", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"\b2(?:\s+of|\s*/)\s*4\s+(?:STL\s+)?triangles\b")
        with Image.open(self.output) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreaterEqual(min(image.size), 100)
            pixels = np.asarray(image.convert("RGB"))
        self.assertGreater(np.ptp(pixels), 16)
        self.assertGreater(np.count_nonzero(np.any(pixels != pixels[0, 0], axis=-1)), 500)

    def test_invalid_or_missing_stl_does_not_create_preview(self):
        truncated = self.folder / "truncated.stl"
        truncated.write_bytes(b"binary header".ljust(80, b"\0") + struct.pack("<I", 4) + b"\0" * 50)
        for source in (self.folder / "missing.stl", truncated):
            with self.subTest(source=source.name):
                result = self.run_preview(source)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("stl", result.stderr.lower())
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
