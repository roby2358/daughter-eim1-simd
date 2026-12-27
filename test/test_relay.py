"""Reconstruct each intervention with the checkpoint's dense matrices."""

import subprocess
import unittest

import torch
from daughter import Daughter, rms_norm


def reference(m, prompt):
    ids = torch.tensor([m.encode("~" + prompt)])
    cache = {}
    baseline = m.forward(ids, cache)[0, -1].exp()
    w = m.W

    def feed(x, layer):
        active = (rms_norm(x) @ w[f"layers.{layer}.first"].T).relu()
        return x + active @ w[f"layers.{layer}.second"].T

    def messages(x, layer, head):
        key = f"layers.{layer}.heads.{head}"
        values = rms_norm(x) @ w[key + ".v"].T @ w[key + ".o"].T
        return cache[key][0] @ values

    x = m.embed[ids][0]
    pre = x + messages(x, 0, 0) + messages(x, 0, 1)
    middle = feed(pre, 0)
    for first in range(2):
        key = f"layers.0.heads.{first}"
        a = cache[key][0, -2, -3]
        removed = rms_norm(x[-3]) @ w[key + ".v"].T @ w[key + ".o"].T
        patched = middle.clone()
        patched[-2] = feed(pre[-2] - a * removed, 0)
        for second in range(2):
            weight = cache[f"layers.1.heads.{second}"][0, -1, -2]
            y = middle.clone()
            for head in range(2):
                y += messages(patched if head == second else middle, 1, head)
            # Only C receives a changed value. Earlier pointer keys remain intact.
            intact = middle + messages(middle, 1, 0) + messages(middle, 1, 1)
            intact[-1] = y[-1]
            h = rms_norm(feed(intact, 1))[None]
            logits = h[0, -1] @ m.unembed.T + w["bias"][0]
            pointer = m._scores(h, "pointer", 2)[0, -1]
            p = torch.cat((logits, pointer)).softmax(0)
            size = len(m.vocab)
            delta = p[:size].scatter_add(0, ids[0], p[size:]) - baseline
            best = int(delta.abs().argmax())
            yield a, weight, delta.abs().sum() / 2, m.vocab[best], delta[best]


class Relay(unittest.TestCase):
    def test_routes(self):
        torch.set_num_threads(1)
        m = Daughter.load("build")
        for prompt in ("今夜我", "春風夜。月", "你愛你"):
            output = subprocess.check_output(
                ["build/daughter", "--mode", "discrete", "--length", "0"],
                input=f"/compare {prompt}\n/relay 我\n/relay {prompt}\n/compare {prompt}\n/quit\n",
                text=True,
            )
            self.assertIn("at least three", output)
            lines = output.splitlines()
            rows = [s.split() for s in lines if s.startswith(("+ local ", "+ broad "))]
            self.assertEqual(len(rows), 4)
            for row, expected in zip(rows, reference(m, prompt)):
                self.assertEqual(row[6], {" ": "<space>", "\n": "<newline>"}.get(expected[3], expected[3]))
                for i in (0, 1, 2, 4):
                    self.assertAlmostEqual(float(row[i + 3]), float(expected[i]), delta=6e-11)
            checks = [s for s in lines if " TV " in s and "Largest" not in s]
            self.assertEqual(len(checks), 8)
            self.assertEqual(checks[:4], checks[4:])
