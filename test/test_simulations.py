"""Regression checks for the paired comparison data and sampling protocol."""

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np


class Simulations(unittest.TestCase):
    def test_cache(self):
        data = json.loads(Path("simulations.json").read_text())
        for key, n in (("shared", 192), ("balanced", 48), ("sampled", 32)):
            table = data[key]
            self.assertEqual(
                set(table),
                {"contexts", "Daughter", "exact", "corrected", "intertwined", "discrete"},
            )
            self.assertEqual(table["exact"], table["Daughter"])
            for col, values in table.items():
                self.assertEqual(len(values), n)
                width = 7 if key == "sampled" and col == "contexts" else 64
                self.assertTrue(all(len(v) == width for v in values))
        self.assertEqual(
            data["sampled"]["contexts"],
            [s[:7] for s in data["shared"]["contexts"][:32]],
        )

    def test_shared_draws(self):
        sampled = json.loads(Path("simulations.json").read_text())["sampled"]
        noise = np.random.default_rng(8143).gumbel(size=(len(sampled["contexts"]), 64, 384))
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "exact", "--rollout", *sampled["contexts"]],
            input=noise.tobytes(),
        )
        vocab = json.loads(Path("build/config.json").read_text())["vocab"]
        text = "".join(vocab[i] for i in np.frombuffer(raw, dtype="<u2"))
        self.assertEqual(text, "".join(sampled["Daughter"]))
