"""Compare every visible position with the original PyTorch forward pass."""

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
                torch.testing.assert_close(actual, reference, rtol=0, atol=1e-10)
                worst = max(worst, (actual - reference).abs().max().item())
                positions += len(ids)
        print(
            f"{positions} positions, maximum absolute log probability error {worst:.3g}"
        )


if __name__ == "__main__":
    unittest.main()
