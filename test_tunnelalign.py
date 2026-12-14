# SPDX-License-Identifier: GPL-3.0-only
"""Run with python -m unittest -v. Tests do not require the sample ZIP."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from comparison import pack
from evaluation import DT, calc, disturbance
from portable import unpack
from register_xyzi import cloud, pairs
from solver import resolve


class RigidTransform(unittest.TestCase):
    def test_fixed_perturbation(self):
        Q = disturbance(1843)
        np.testing.assert_array_equal(Q, disturbance(1843))
        R = Q[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1.0)
        self.assertAlmostEqual(np.linalg.norm(Q[:3, 3]), 0.08)
        self.assertAlmostEqual(np.degrees(np.arccos((np.trace(R) - 1) / 2)), 3.0)

    def test_reprojection(self):
        p = np.zeros(10, DT)
        p["z"] = 2.0
        K = np.diag([600.0, 600.0, 1.0])
        A = np.eye(4)
        self.assertEqual(calc(p, K, A), 0.0)
        A[0, 3] = 0.01
        self.assertAlmostEqual(calc(p, K, A), 3.0)
        A[2, 3] = -3.0
        self.assertIsNone(calc(p, K, A))

    def test_missing_support(self):
        T, info = resolve(np.zeros((50, 3)), np.zeros(50), np.zeros((200, 300, 3)), np.eye(3))
        self.assertIsNone(T)
        self.assertEqual(info["reason"], "insufficient_input")


class PortableData(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.z = self.root / "sample.zip"
        self.row = {
            "id": "A",
            "image": "A.jpg",
            "width": 600,
            "height": 400,
            "K": [[500, 0, 300], [0, 500, 200], [0, 0, 1]],
        }
        self.head = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar intensity\nend_header\n"

    def archive(self, rows):
        with zipfile.ZipFile(self.z, "w") as z:
            z.writestr("相机内参.json", json.dumps(rows))
            z.writestr("点云/A.ply", self.head + np.zeros(1, DT).tobytes())
            z.writestr("照片/A.jpg", b"photo")
        return pairs([self.z] * 3 + [self.root / "out"])

    def test_zip_pair(self):
        accepted, skipped = self.archive([self.row])
        self.assertEqual(skipped, 0)
        with unpack(accepted["A"]) as (p, im, _):
            self.assertEqual(cloud(p).dtype.names, ("x", "y", "z", "intensity"))
            self.assertEqual(im.read_bytes(), b"photo")
        self.assertFalse(p.exists())

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.archive([self.row] * 2)

    def test_invalid_metadata(self):
        for patch in [
            dict(id="../bad"),
            dict(image="a/../A.jpg"),
            dict(K=[]),
            dict(id="=bad"),
            dict(K=[[0, 0, 0], [0, 0, 0], [0, 0, 1]]),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.archive([dict(self.row, **patch), self.row])

    def test_extra_channel(self):
        p = self.root / "bad.ply"
        p.write_bytes(
            self.head.replace(b"end_header", b"property uchar red\nend_header") + bytes(14)
        )
        with self.assertRaises(ValueError):
            cloud(p)

    def test_report_payload(self):
        self.assertNotIn("<", pack({"id": "</script>"}))


if __name__ == "__main__":
    unittest.main()
