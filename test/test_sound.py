"""Independently remove the last 32 descriptors from the vocabulary readout."""

import subprocess
import unittest

import torch
from daughter import Daughter


class Sound(unittest.TestCase):
    def test_readout_only(self):
        torch.set_num_threads(1)
        m = Daughter.load("build")
        w = m.W
        prompt = "今夜的月"
        ids = torch.tensor([m.encode("~" + prompt)])
        full = m.forward(ids)[0, -1].exp()
        m.unembed = (
            w["output.word"] + w["output.meaning"][:, :96] @ w["descriptors"][:96]
        ).T
        removed = m.forward(ids)[0, -1].exp()
        output = subprocess.check_output(
            ["build/daughter", "--mode", "discrete", "--length", "0"],
            input=f"/compare {prompt}\n/sound {prompt}\n/compare {prompt}\n/quit\n",
            text=True,
        )
        seen = set()
        for line in output.splitlines():
            fields = line.split()
            if len(fields) != 8 or not line.startswith("+ ") or not line.endswith("%"):
                continue
            idx = m.id[fields[1]]
            seen.add(idx)
            for printed, target in zip(fields[-2:], (full, removed)):
                self.assertAlmostEqual(
                    float(printed[:-1]), float(target[idx]) * 100, delta=0.000006
                )
        self.assertEqual(
            seen, set(full.topk(5).indices.tolist() + removed.topk(5).indices.tolist())
        )
        rows = [line for line in output.splitlines() if " TV " in line]
        self.assertEqual(rows[:4], rows[4:])
