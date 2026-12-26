"""Synthetic offline checks for the local shell-order CLI."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import tifffile

import order


def tube(radius, shift=0.0, bent=False):
    z, t = np.meshgrid(np.linspace(-80, 80, 5), np.arange(16) * np.pi / 8, indexing="ij")
    x = radius * np.cos(t) + shift
    y = radius * np.sin(t)
    if bent:
        x += 10 * np.cos(z * 0.02)
        y += 6 * np.sin(z * 0.01)
        z += 2 * np.cos(t)
    a = np.stack([x + 200, y + 200, z + 200], -1).astype(np.float32)
    return np.concatenate((a, a[:, :1]), axis=1)


def write(folder, number, q):
    path = folder / f"shell_{number:04d}.tifxyz"
    path.mkdir(parents=True)
    for i, k in enumerate("xyz"):
        tifffile.imwrite(path / (k + ".tif"), q[..., i])


class TestOrder(unittest.TestCase):
    def test_local_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "on" / "catalog", root / "off" / "catalog"
            for folder in (a, b):
                write(folder, 1, tube(100))
                (folder / "interm_shell_0002.tifxyz").mkdir()
            write(a, 2, tube(75))
            write(b, 2, tube(75, 45))
            path = root / "audit.json"
            args = [
                "--barrier",
                str(a),
                "--disabled",
                str(b),
                "--count",
                "2",
                "--seed",
                "275",
                "200",
                "200",
                "--direction",
                "inward",
                "--output",
                str(path),
            ]
            with redirect_stdout(io.StringIO()):
                order.main(args)
            report = json.loads(path.read_bytes())
            self.assertTrue(report["same_start"])
            self.assertEqual(report["barrier"]["wrong_area"], 0.0)
            self.assertGreater(report["disabled"]["wrong_fraction"], 0.2)
            self.assertEqual(report["paired"]["improved"], 1)
            self.assertLess(report["barrier"]["best"]["maximum"], 1.0e-6)
            self.assertGreater(report["barrier"]["first"]["maximum"], 20.0)
            normal = report["barrier"]["shells"][0]
            self.assertFalse(normal["warnings"])
            self.assertAlmostEqual(normal["max_normal_turn_degrees"], 22.5, places=3)
            np.testing.assert_allclose(
                report["barrier"]["side_area"], 16 * 2 * 75 * np.sin(np.pi / 16) * 160, rtol=1.0e-6
            )
            tr = report["disabled"]["transitions"][0]
            self.assertEqual(tr["fine"]["per_triangle"], 64)
            self.assertEqual(tr["coarse"]["per_triangle"], 16)
            original = path.read_bytes()
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                order.main(args)
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "Different starting"):
                order.compare(a, b, "outward", 2, reverse=True)
            with self.assertRaisesRegex(ValueError, "ordinal"):
                order.compare(a, b, "inward", 3)
            with self.assertRaisesRegex(ValueError, "finite"):
                order.compare(a, b, "inward", 2, [[0, np.nan, 1]])

    def test_outward_reversed_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for folder in (a, b):
                write(folder, 2, tube(60))
                write(folder, 1, tube(95))
            result = order.compare(a, b, "outward", 2, reverse=True)
            self.assertEqual(result["ordinals"], [2, 1])
            self.assertEqual(result["barrier"]["wrong_area"], 0)
            self.assertNotIn("best", result["barrier"])
            self.assertEqual(result["paired"]["matched"][0]["wrong_fraction_change"], 0)

    def test_ambiguity_and_folds(self):
        outer = order.mesh(tube(100))
        same = order.order(outer, outer, 1, 4)["side"]
        self.assertEqual(same["contact_fraction"], 1.0)
        self.assertEqual(same["wrong_fraction"], 0.0)
        bent = order.order(order.mesh(tube(100, bent=True)), order.mesh(tube(75, bent=True)), -1, 8)
        self.assertEqual(bent["side"]["wrong_fraction"], 0.0)
        backward = order.mesh(tube(100)[:, ::-1])["checks"]
        self.assertTrue(backward["nonpositive_volume"])
        self.assertGreater(backward["cap_orientation_issues"], 0)
        folded = tube(100)
        folded[2, 1] = folded[2, 4]
        self.assertIn("fold_candidates", order.mesh(folded)["checks"]["warnings"])
        broken = tube(100)
        broken[1, -1, 0] += 5
        with self.assertRaisesRegex(ValueError, "Malformed"):
            order.mesh(broken)


if __name__ == "__main__":
    unittest.main()
