"""Check the discrete score ledger and shared-history predictions."""
import json
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np


def distributions(executable, prompts):
    raw = subprocess.check_output([executable, "--mode", "discrete", "--check", *prompts])
    return np.exp(np.frombuffer(raw, "<f8").reshape(-1, 384))


class Procedure(unittest.TestCase):
    def test_columns(self):
        text = subprocess.check_output(
            ["build/daughter", "--mode", "exact", "--length", "0"],
            input="/ledger 我愛你，你愛\n/ledger 月月月\n/ledger 月月月夜\n/quit\n",
            text=True,
        )
        self.assertEqual(text.count("25 copy rules"), 2)
        self.assertEqual(text.count("learned copy fallback"), 1)
        lines = [" ".join(line.split()) for line in text.splitlines()]
        self.assertIn("+ 我 25.373% 43.768% 43.774% 37.726%", lines)
        self.assertIn("+ 你 39.757% 33.413% 33.860% 42.545%", lines)
        self.assertIn("+ 月 1.599% 2.486% 2.292% 19.365%", lines)

    def test_shared_prefixes(self):
        cache = json.loads(Path("simulations.json").read_text())
        vocab = json.loads(Path("build/config.json").read_text())["vocab"]
        prompts, winners = [], []
        for panel in ["shared", "balanced"]:
            prompts.extend(cache[panel]["contexts"])
            winners.extend(cache[panel]["discrete"])
        prompts.extend(["~月月月月夜", "春" * 128, "秋雨" * 99])
        p = distributions("build/daughter", prompts)
        np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-12)
        expected = "".join(winners)
        self.assertEqual("".join(vocab[i] for i in p[:len(expected)].argmax(1)), expected)
        if "DAUGHTER_REFERENCE" in os.environ:
            old = distributions(os.environ["DAUGHTER_REFERENCE"], prompts)
            tv = abs(p - old).sum(1) / 2
            print(f"Discrete comparison over {len(tv)} positions, maximum TV {tv.max():.3g}")
            self.assertLess(tv.max(), 1e-10)
            np.testing.assert_array_equal(p.argmax(1), old.argmax(1))

    @unittest.skipUnless("DAUGHTER_COMPARE" in os.environ, "optional previous build comparison")
    def test_fresh_poems(self):
        import torch
        from benchmark import Daughter, draw, texts

        torch.set_num_threads(2)
        model = Daughter.load("build")
        ids = draw(model, 9173)
        prompts = texts(model, ids)
        target = torch.cat([model.forward(b).exp() for b in ids.split(16)]).numpy()
        target = target.reshape(-1, 384)
        for exe in (os.environ["DAUGHTER_COMPARE"], "build/daughter"):
            p = distributions(exe, prompts)
            hits = np.count_nonzero(p.argmax(1) == target.argmax(1))
            distance = abs(target - p).sum(1).mean() / 2
            print(f"{exe}: {hits}/{len(p)}, mean TV {distance:.6f}", flush=True)
            np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-12)
