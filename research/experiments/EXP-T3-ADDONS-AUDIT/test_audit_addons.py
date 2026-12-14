"""审计数学与只读边界的轻量单测。"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit_addons import open_readonly, share_top3, zero_sigma


class AuditHelpersTest(unittest.TestCase):
    def test_missing_zero_sigma_offset(self):
        np.testing.assert_allclose(zero_sigma(np.array([2.0, -1.0]), np.array([2.0, 0.5])), [-1.0, 2.0])

    def test_top3_weight_share_is_normalized(self):
        ranks, shares = share_top3(np.array([[1.0, -2.0, 0.0], [1.0, 0.0, 3.0]]))
        self.assertEqual(len(ranks), 3)
        self.assertAlmostEqual(float(shares.sum()), 1.0)
        self.assertAlmostEqual(float(shares[ranks].sum()), 1.0)

    def test_readonly_sqlite_rejects_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.sqlite3"
            conn = sqlite3.connect(path)
            try:
                conn.execute("CREATE TABLE probe (value INTEGER)")
                conn.execute("INSERT INTO probe VALUES (1)")
                conn.commit()
            finally:
                conn.close()
            conn = open_readonly(path)
            try:
                self.assertEqual(conn.execute("SELECT value FROM probe").fetchone()[0], 1)
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute("UPDATE probe SET value=2")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
