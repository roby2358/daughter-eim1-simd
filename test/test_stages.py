"""Check the procedural residuals and both families of logits against PyTorch."""

import shutil
import subprocess
import unittest

import numpy as np
import torch
from daughter import Daughter, rms_norm


def reference(m, ids):
    cache = {}
    m.forward(ids, cache)
    x = m.embed[ids]
    rows = []
    for layer in range(2):
        name = f"layers.{layer}"
        h = rms_norm(x)
        if layer == 0:
            tests = m.W["layers.0.first"].T
            parts = [x @ tests]
        for i in range(2):
            key = f"{name}.heads.{i}"
            message = cache[key] @ (h @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
            x = x + message
            if layer == 0:
                parts.append(message @ tests)
        rows.append(x)
        if layer == 0:
            rows.extend(parts + [cache["layers.0.mlp"]])
        x = x + cache[name + ".mlp"] @ m.W[name + ".second"].T
        rows.append(x)
    h = rms_norm(x)
    vocab = h @ m.unembed.T + m.W["bias"][: ids.size(1)]
    copy = m._scores(h, "pointer", 2)
    for t in range(ids.size(1)):
        yield [row[0, t] for row in rows] + [
            vocab[0, t],
            copy[0, t, : t + 1],
            cache["copy"][0, t].sum().reshape(1),
        ]


class Stages(unittest.TestCase):
    def test_residuals_and_votes(self):
        cc = (
            ["cc"]
            if shutil.which("cc")
            else [
                "uv",
                "tool",
                "run",
                "--from",
                "ziglang==0.14.1",
                "python",
                "-m",
                "ziglang",
                "cc",
            ]
        )
        subprocess.run(
            cc
            + [
                "-O2",
                "-mavx2",
                "-ffp-contract=off",
                "-Ibuild",
                "test/stages.c",
                "-lm",
                "-o",
                "build/stages",
            ],
            check=True,
        )
        torch.set_num_threads(1)
        m = Daughter.load("build")
        raw = subprocess.check_output(["build/stages"])
        lags = np.frombuffer(raw, "<f8").reshape(3, 128)
        t, j = np.tril_indices(128)
        for i, values in enumerate(lags):
            expected = m.W[f"position.{i}"].numpy()[t, j]
            np.testing.assert_array_equal(values[t - j], expected)
        prompts = ["~春風吹過山，秋雨", "月" * 128]
        prompts.extend("".join(m.vocab[i : i + 128]) for i in range(0, 384, 128))
        data = np.frombuffer(subprocess.check_output(["build/stages", *prompts]), "<f8")
        errors = np.zeros(11)
        offset = 0
        for prompt in prompts:
            for row in reference(m, torch.tensor([m.encode(prompt)])):
                for i, target in enumerate(row):
                    actual = data[offset : offset + len(target)]
                    offset += len(target)
                    errors[i] = np.maximum(
                        errors[i], np.abs(actual - target.numpy()).max()
                    )
        self.assertEqual(offset, len(data))
        print("Max error A0 character local broad activation FF0 A1 FF1 vocabulary pointer copy_mass", errors)
        self.assertLess(errors.max(), 1e-12)
