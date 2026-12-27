"""Independent checkpoint interventions for the interactive feed-forward reports."""

import json
import re
import statistics
import subprocess
import unittest
from pathlib import Path

import torch
from daughter import Daughter


class FeedForward(unittest.TestCase):
    def test_reports(self):
        torch.set_num_threads(1)
        m = Daughter.load("build")
        prompt = "今夜我愛你，春風吹過我"
        ids = torch.tensor([m.encode("~" + prompt)])
        cache = {}
        original = m.forward(ids, cache)[0, -1].exp()
        rms = json.loads(Path("feedforward.json").read_text())["rms_58_over_123"]
        commands = [
            f"/compare {prompt}",
            "/unit 0 5 今夜我",
            f"/unit 1 58 {prompt}",
            f"/ff {prompt}",
            "/unit 2 999 bad",
            f"/swap {prompt}",
            f"/compare {prompt}",
            "/quit",
        ]
        output = subprocess.check_output(
            ["build/daughter"], text=True, input="\n".join(commands) + "\n"
        )
        line = next(s for s in output.splitlines() if "Exact FF0 evidence" in s)
        direct, local, broad, scale, activation = map(float, re.findall(r"[+-]?\d+\.\d+", line))
        self.assertLess(direct + local, 0)
        self.assertLess(direct + broad, 0)
        self.assertGreater(activation, 0)
        self.assertAlmostEqual((direct + local + broad) / scale, activation, delta=2e-7)
        discrete = next(s for s in output.splitlines() if "Discrete FF0 evidence" in s)
        word, near, far, _, response = map(float, re.findall(r"[+-]?\d+\.\d+", discrete))
        self.assertEqual(direct, word)
        self.assertLess(word + near + far, 0)
        self.assertEqual(response, 0)
        self.assertIn("Usage /unit", output)
        self.assertIn("31 levels", output)
        units = re.findall(r"L1\.(\d+) +[+-]\d\.\d+ +(\d+\.\d+)", output)
        self.assertEqual([int(u) for u, _ in units], [58, 123, 10, 81, 87, 21, 43])
        for u, a in units:
            self.assertAlmostEqual(
                float(a), cache["layers.1.mlp"][0, -1, int(u)].item(), places=5
            )
        rows = [r.removeprefix("> ") for r in output.splitlines() if " TV " in r and "%" in r]
        self.assertEqual(rows[:4], rows[-4:])
        self.assertEqual(len(rows), 17)
        interventions = iter(rows[5:-4])
        for u, v, scale in [(58, 123, rms), (123, 58, 1 / rms)]:
            for kind in ("silence", "expression", "recognition", "both"):
                weights = m.W.copy()
                a = weights["layers.1.first"] = weights["layers.1.first"].clone()
                b = weights["layers.1.second"] = weights["layers.1.second"].clone()
                if kind == "silence":
                    b[:, u] = 0
                if kind in ("recognition", "both"):
                    a[u] = a[v] * scale
                if kind in ("expression", "both"):
                    b[:, u] = b[:, v] * b[:, u].norm() / b[:, v].norm()
                other = Daughter(weights, {"config": m.c, "vocab": m.vocab})
                p = other.forward(ids)[0, -1].exp()
                tv = (original - p).abs().sum() / 2
                row = next(interventions)
                self.assertEqual(row.split()[1], kind)
                self.assertAlmostEqual(float(row.split()[-1]), tv.item(), places=4)
                self.assertIn(f"{100*p.max():.2f}%", row)

    def test_discrete_cache(self):
        data = json.loads(Path("simulations.json").read_text())
        table = data["sampled"]
        differences = [
            next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), None)
            for a, b in zip(table["Daughter"], table["discrete"])
        ]
        self.assertEqual(statistics.median(x for x in differences if x), 5.0)
        shared = data["shared"]
        indices = [0, 17, 96, 191]
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "discrete", "--check", *(shared["contexts"][i] for i in indices)]
        )
        vocab = json.loads(Path("build/config.json").read_text())["vocab"]
        choices = (
            torch.frombuffer(bytearray(raw), dtype=torch.float64)
            .reshape(len(indices), 64, 384)
            .argmax(2)
        )
        for i, tokens in zip(indices, choices):
            self.assertEqual("".join(vocab[t] for t in tokens), shared["discrete"][i])
