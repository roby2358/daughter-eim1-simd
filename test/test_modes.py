"""Check compact ex80 programs against the standalone C modes."""

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np
import torch
from daughter import Daughter, rms_norm


def reference(m, ids, group, correct):
    labels = torch.tensor(group["labels"])
    class_of = torch.nn.functional.one_hot(labels).double()
    averages = class_of / class_of.sum(0)
    equal = torch.eye(384, dtype=torch.bool)
    pair = torch.zeros(384 * 384, dtype=torch.bool)
    token = torch.zeros(384, dtype=torch.bool)
    if correct:
        pair[group["pairs"]] = True
        token[group["characters"]] = True
    h = rms_norm(m.embed)
    x = m.embed[ids]

    def scores(q, k):
        s = q @ k.T / 128**0.5
        weight = class_of.T @ (~equal).double() @ class_of
        means = (class_of.T @ s.masked_fill(equal, 0) @ class_of) / weight.clamp_min(1)
        gathered = means[labels[:, None], labels[None, :]]
        gathered.diagonal().copy_((averages.T @ s.diagonal())[labels])
        return torch.where(pair.reshape(384, 384), s, gathered)

    for i in range(2):
        name = f"layers.0.heads.{i}."
        q, k, v, o = [m.W[name + c].T for c in "qkvo"]
        left, right = [
            scores((h @ q)[:, sl], (h @ k)[:, sl])
            for sl in (slice(64), slice(64, None))
        ]
        logits = right[ids[:, :, None], ids[:, None, :]]
        logits[:, :, 1:] += left[ids[:, :, None], ids[:, None, :-1]]
        logits += m.W[f"position.{i}"][: ids.size(1), : ids.size(1)]
        a = logits.masked_fill(
            torch.ones_like(logits, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(2)
        v = h @ v @ o
        x = x + a @ torch.where(token[:, None], v, (averages.T @ v)[labels])[ids]
    # The pinned model accepts its input embeddings as a lookup. Replay the
    # remainder explicitly to retain duplicate characters and their contexts.
    for layer in range(2):
        if layer:
            norm = rms_norm(x)
            for i in range(2):
                key = f"layers.1.heads.{i}"
                att = m._scores(norm, key, i).softmax(2)
                x = x + att @ (norm @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
        x = (
            x
            + (rms_norm(x) @ m.W[f"layers.{layer}.first"].T).relu()
            @ m.W[f"layers.{layer}.second"].T
        )
    x = rms_norm(x)
    both = torch.cat(
        (x @ m.unembed.T + m.W["bias"][: ids.size(1)], m._scores(x, "pointer", 2)), 2
    ).softmax(2)
    return (
        both[:, :, :384]
        .clone()
        .scatter_add_(2, ids[:, None, :].expand(-1, ids.size(1), -1), both[:, :, 384:])
        .log()
    )


class Rules(unittest.TestCase):
    def test_modes(self):
        torch.set_num_threads(1)
        model = Daughter.load("build")
        groups = json.loads(Path("groups.json").read_text())
        samples = [
            "~我愛你，你愛我。我愛",
            "".join(model.vocab[:128]),
            "".join(model.vocab[128:256]),
            "".join(model.vocab[256:]),
        ]
        for mode in ("rules", "corrected", "uniform"):
            group = groups["uniform" if mode == "uniform" else "frequency"]
            for text in samples:
                ids = torch.tensor([model.encode(text)])
                expected = reference(model, ids, group, mode != "rules")
                raw = subprocess.check_output(
                    ["build/daughter", "--mode", mode, "--check", text]
                )
                actual = torch.tensor(
                    np.frombuffer(raw, dtype="<f8").copy()
                ).reshape_as(expected)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)

    def test_interactive(self):
        output = subprocess.check_output(
            ["build/daughter"],
            text=True,
            input="/mode uniform\n/groups\n/compare 今夜的月\n/groups\n/quit\n",
        )
        self.assertEqual(output.count("我你妳她們他"), 2)
        self.assertEqual(output.count("TV "), 4)
        self.assertIn("TV 0.0000", output)
