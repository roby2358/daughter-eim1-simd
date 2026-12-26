"""Cross-check pointer diagnostics with the live intertwined distribution."""

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

from audit_axes import audit


class Axes(unittest.TestCase):
    def test_cached_audit(self):
        texts = json.loads(Path("simulations.json").read_text())["shared"]["contexts"][
            96:
        ]
        got = audit(texts)
        expected = json.loads(Path("axes.json").read_text())
        for a, b in zip(got["axes"], expected["axes"]):
            self.assertAlmostEqual(a.pop("mean_pp"), b.pop("mean_pp"), places=8)
        self.assertEqual(got, expected)

    def test_live(self):
        text = "~你唱我也"
        cmd = ["build/daughter"]
        raw = subprocess.check_output(cmd + ["--axis-rows", text], text=True)
        rows = np.array([s.split() for s in raw.splitlines()], float).reshape(-1, 24, 9)
        p = (
            np.frombuffer(
                subprocess.check_output(
                    cmd + ["--mode", "intertwined", "--check", text]
                ),
                "<f8",
            )
            .reshape(-1, 384)
            .copy()
        )
        p[:, 1] = -np.inf
        self.assertTrue((rows[:, :, 4] == p[1:].argmax(1)[:, None]).all())
        self.assertTrue((rows[:, :, 3] <= rows[:, :, 0]).all())
        report = subprocess.check_output(
            cmd + ["--mode", "exact", "--length", "0"],
            input="/axes 你唱我也\n/quit\n",
            text=True,
        )
        self.assertIn("Shares only", report)
        self.assertIn("Mass only", report)
        self.assertEqual(
            sum(
                s.startswith("+ ") and s.split()[1].isdigit()
                for s in report.splitlines()
            ),
            24,
        )
