"""Compare every visible position with the original PyTorch forward pass."""

import json
from pathlib import Path
import subprocess
import unittest

import torch
from daughter import Daughter


class Equivalence(unittest.TestCase):
    def test_log_probabilities(self):
        torch.set_num_threads(1)
        m = Daughter.load("build")
        alphabet = "".join(m.vocab)
        cases = [
            "~",
            "~今夜的月",
            "~我愛你，你愛我。我愛",
            "~春風來，秋雨來。秋",
            "ABC🙂\n月",
            "月" * 128,
            alphabet[:128],
            alphabet[128:256],
            alphabet[256:],
            alphabet[:129],
            alphabet[:193],
            alphabet,
        ]
        worst = 0
        positions = 0
        for text in cases:
            with self.subTest(length=len(text)):
                ids = []
                for token in m.encode(text):
                    ids = m._push(ids, token)
                reference = m.forward(torch.tensor([ids]))[0]
                data = subprocess.check_output(
                    ["build/daughter", "--mode", "exact", "--check", text]
                )
                actual = torch.frombuffer(bytearray(data), dtype=torch.float64).reshape(
                    -1, 384
                )
                torch.testing.assert_close(actual, reference, rtol=0, atol=1e-12)
                self.assertTrue(torch.equal(actual.argmax(-1), reference.argmax(-1)))
                worst = max(worst, (actual - reference).abs().max().item())
                positions += len(ids)
        print(
            f"{positions} positions, maximum absolute log probability error {worst:.3g}"
        )

    def test_shared_prefixes(self):
        torch.set_num_threads(2)
        m = Daughter.load("build")
        data = json.loads(Path("simulations.json").read_text())
        for name in ("shared", "balanced"):
            prompts = data[name]["contexts"]
            ids = torch.tensor([m.encode(text) for text in prompts])
            ref = torch.cat([m.forward(batch) for batch in ids.split(16)])
            raw = subprocess.check_output(
                ["build/daughter", "--mode", "exact", "--check", *prompts]
            )
            actual = torch.frombuffer(bytearray(raw), dtype=torch.float64).reshape_as(
                ref
            )
            mismatch = (actual.argmax(-1) != ref.argmax(-1)).sum().item()
            worst = (actual - ref).abs().max().item()
            print(
                f"{name}: {mismatch}/{ids.numel()} differences, max log error {worst:.3g}"
            )
            self.assertEqual(mismatch, 0)
            self.assertLess(worst, 1e-12)


if __name__ == "__main__":
    unittest.main()
