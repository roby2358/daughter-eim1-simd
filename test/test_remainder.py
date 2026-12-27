"""Check the C write decomposition against dense PyTorch operations."""

import json
from pathlib import Path
import subprocess
import unittest

import torch
from daughter import Daughter, rms_norm
from fit_projection import attention
from test_modes import reduced


def feed(m, x, layer):
    prefix = f"layers.{layer}."
    act = (rms_norm(x) @ m.W[prefix + "first"].T).relu()
    return x + act @ m.W[prefix + "second"].T


def predict(m, ids, x, w):
    h = rms_norm(feed(m, x + w, 1))
    logits = h @ m.unembed.T + m.W["bias"][: ids.size(1)]
    p = torch.cat((logits, m._scores(h, "pointer", 2)), 2)[0, -1].softmax(0)
    return p[:384].scatter_add(0, ids[0], p[384:])


class Remainder(unittest.TestCase):
    def test_intervention(self):
        torch.set_num_threads(1)
        m = Daughter.load("build")
        data = json.loads(Path("projection.json").read_text())
        prompt = "今夜我愛你，春風吹過我"
        ids = torch.tensor([m.encode("~" + prompt)])
        x = m.embed[ids]
        x = feed(m, x + attention(m, x, 0), 0)
        u = x.new_tensor(data["basis"])
        omitted = x.new_tensor(data["discarded"])
        basis = torch.cat([u, omitted])
        torch.testing.assert_close(basis @ basis.T, torch.eye(128, dtype=x.dtype))
        p = u.T @ u
        clean = attention(m, x, 1)
        floating = attention(
            m, x @ p + x.new_tensor(data["offset"]), 1
        ) @ p + x.new_tensor(data["restore"])
        rounded = reduced(m, x)
        gap = (clean - floating)[0, -1]
        norms = [
            (gap - gap @ p).norm(),
            (gap @ p).norm(),
            (floating - rounded)[0, -1].norm(),
        ]
        ref = m.forward(ids)[0, -1].exp()
        for n in (0, 8, 64):
            command = f"/restore {n} " if n else "/remainder "
            out = subprocess.check_output(
                ["build/daughter"], text=True, input=command + prompt + "\n/quit\n"
            )
            for value in norms:
                self.assertIn(f"{value:.6f}", out)
            patched = clean.clone()
            axes = omitted[:n]
            patched[0, -1] = rounded[0, -1] + (clean - rounded)[0, -1] @ axes.T @ axes
            expected = predict(m, ids, x, patched)
            tv = (ref - expected).abs().sum() / 2
            label = "Restored" if n else "Reduced"
            line = next(
                row
                for row in out.splitlines()
                if row.startswith("+ " + label + " ") and "   top " in row
            )
            self.assertIn(f"TV {tv:.6f}", line)
            self.assertIn(f"{100*expected.max():.3f}%", line)

    def test_mode_and_limits(self):
        def generate(commands):
            return subprocess.check_output(
                [
                    "build/daughter",
                    "--mode",
                    "discrete",
                    "--seed",
                    "42",
                    "--length",
                    "8",
                ],
                text=True,
                input=commands + "今夜\n/quit\n",
            )

        out = generate("/restore 0 ~\n/restore 65 ~\n/restore 8 ~\n/remainder ~\n")
        self.assertEqual(out.count("Usage /restore"), 2)
        self.assertEqual(out.split("> ")[-2], generate("").split("> ")[-2])

    def test_cache(self):
        from benchmark import write_audit
        cache = json.loads(Path("simulations.json").read_text())
        measured = write_audit(cache["shared"]["contexts"])
        cached = cache["write_audit"]
        for a, b in zip(measured.pop("gain"), cached.pop("gain")):
            self.assertAlmostEqual(a, b, places=10)
        self.assertEqual(measured, cached)
