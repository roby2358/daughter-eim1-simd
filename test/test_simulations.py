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
        noise = np.random.default_rng(8143).gumbel(size=(64, 384))
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "exact", "--rollout", sampled["contexts"][0]],
            input=noise.tobytes(),
        )
        vocab = json.loads(Path("build/config.json").read_text())["vocab"]
        text = "".join(vocab[i] for i in np.frombuffer(raw, dtype="<u2"))
        self.assertEqual(text, sampled["Daughter"][0])

    def test_value_comparison(self):
        data = json.loads(Path("ex87.json").read_text())
        for corpus in ("poems", "balanced"):
            scores = data[corpus]["scores"]
            self.assertEqual(scores["Rank 8"]["cost"], 2 * 8 * (384 + 128))
            self.assertEqual(scores["32 exceptions"]["cost"], scores["Rank 8"]["cost"])
            for key in ("all", "miss", "both"):
                n = data[corpus]["counts"][key]
                for row in scores.values():
                    self.assertAlmostEqual(row[key] * n, round(row[key] * n))

    def test_review(self):
        review = json.loads(Path("boundaries.json").read_text())
        for corpus in review.values():
            for subset in corpus["counts"]:
                for name, row in corpus["scores"].items():
                    base = corpus["scores"][name.partition("+")[0]][subset]
                    result = row[subset]
                    self.assertGreater(result["local"]["capture"], 0)
                    self.assertLessEqual(result["local"]["capture"], 1)
                    if "+" in name:
                        self.assertAlmostEqual(result["delta"][0], result["top"] - base["top"])
