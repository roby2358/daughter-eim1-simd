"""Check compact reference calculations against the standalone C modes."""

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np
import torch
from daughter import Daughter, rms_norm


def rounded(w):
    scale = w.abs().amax(0) / 15
    return (w / scale.masked_fill(scale == 0, 1)).round() * scale


def reduced(m, x):
    # Independent dense calculation with rounded coefficients.
    data = json.loads(Path("projection.json").read_text())
    b = x.new_tensor(data["basis"] + [data["offset"]])
    u = b[:-1].T
    z = torch.cat((x @ u, torch.ones_like(x[:, :, :1])), 2)
    h = z / ((z @ b).square().mean(2, keepdim=True) + 1e-6).sqrt()
    n = x.size(1)
    total = 0
    for i in range(2):
        q, k, v, o = [m.W[f"layers.1.heads.{i}.{name}"].T for name in "qkvo"]
        prev, curr = [
            rounded((b @ q)[:, s] @ (b @ k)[:, s].T / 128**0.5)
            for s in (slice(64), slice(64, None))
        ]
        scores = h @ curr @ h.transpose(1, 2)
        scores[:, :, 1:] += h @ prev @ h[:, :-1].transpose(1, 2)
        scores += m.W[f"position.{i}"][:n, :n]
        a = scores.masked_fill(
            torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(-1)
        total += a @ (h @ rounded(b @ v @ o @ u))
    return total @ u.T + x.new_tensor(data["restore"])


def reference(m, ids, group, intertwined):
    labels = torch.tensor(group["labels"])
    class_of = torch.nn.functional.one_hot(labels).double()
    averages = class_of / class_of.sum(0)
    equal = torch.eye(384, dtype=torch.bool)
    index = torch.arange(ids.size(1))
    length = index[:, None] + 1
    lag = index[:, None] - index
    slots = (2 * length - 1) // 4
    h = rms_norm(m.embed)
    x = m.embed[ids]

    def scores(q, k):
        s = q @ k.T / 128**0.5
        weight = class_of.T @ (~equal).double() @ class_of
        means = (class_of.T @ s.masked_fill(equal, 0) @ class_of) / weight.clamp_min(1)
        gathered = means[labels[:, None], labels[None, :]]
        gathered.diagonal().copy_((averages.T @ s.diagonal())[labels])
        pair = ids[:, :, None], ids[:, None, :]
        return s[pair], gathered[pair]

    for i in range(2):
        name = f"layers.0.heads.{i}."
        q, k, v, o = [m.W[name + c].T for c in "qkvo"]
        left, right = [
            scores((h @ q)[:, sl], (h @ k)[:, sl])
            for sl in (slice(64), slice(64, None))
        ]
        logits = torch.where(2 * lag < slots, *right)
        previous = torch.where(2 * lag + 1 < slots, *[x.roll(1, 2) for x in left])
        logits[:, :, 1:] += previous[:, :, 1:]
        logits += m.W[f"position.{i}"][: ids.size(1), : ids.size(1)]
        a = logits.masked_fill(
            torch.ones_like(logits, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(2)
        v = h @ v @ o
        means = (averages.T @ v)[labels]
        # Refit independently. C projects onto a frozen basis, averages
        # codes, then expands. Here reconstruct each source before mixing.
        u, s, vh = torch.linalg.svd(v - means, full_matrices=False)
        values = means + (u[:, :8] * s[:8]) @ vh[:8]
        near = a * (lag < length // 4)
        x = x + near @ v[ids] + (a - near) @ values[ids]
    # The pinned model accepts its input embeddings as a lookup. Replay the
    # remainder explicitly to retain duplicate characters and their contexts.
    for layer in range(2):
        if layer and intertwined:
            x = x + reduced(m, x)
        elif layer:
            norm = rms_norm(x)
            for i in range(2):
                key = f"layers.1.heads.{i}"
                att = m._scores(norm, key, i).softmax(2)
                x = x + att @ (norm @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
        first, second = [
            m.W[f"layers.{layer}.{name}"].T for name in ("first", "second")
        ]
        if intertwined:
            first = rounded(first)
            if layer:
                second = rounded(second)
            else:
                paths = torch.tensor(
                    json.loads(Path("feedforward.json").read_text())["paths"]
                )
                second = sum(rounded(second * (paths == i)[:, None]) for i in range(3))
        x = x + (rms_norm(x) @ first).relu() @ second
    x = rms_norm(x)
    if intertwined:
        query, previous, current = x.new_tensor(json.loads(Path("pointer_basis.json").read_text()))
        key = x @ current.T
        key[:, 1:] += x[:, :-1] @ previous.T
        pointer = (x @ query.T) @ key.transpose(1, 2) / 128**0.5
        pointer += m.W["position.2"][:x.size(1), :x.size(1)]
        pointer.masked_fill_(torch.ones_like(pointer, dtype=torch.bool).triu(1), -torch.inf)
    else:
        pointer = m._scores(x, "pointer", 2)
    both = torch.cat(
        (x @ m.unembed.T + m.W["bias"][: ids.size(1)], pointer), 2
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
        for text in samples:
            ids = torch.tensor([model.encode(text)])
            expected = reference(model, ids, groups["frequency"], False)
            raw = subprocess.check_output(
                ["build/daughter", "--mode", "corrected", "--check", text]
            )
            actual = torch.tensor(np.frombuffer(raw, dtype="<f8").copy()).reshape_as(
                expected
            )
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)

    def test_intertwined(self):
        torch.set_num_threads(1)
        model = Daughter.load("build")
        group = json.loads(Path("groups.json").read_text())["frequency"]
        text = "".join(model.vocab)
        prompts = [text[:128], text[128:256], text[256:], text[:129]]
        windows = []
        for prompt in prompts:
            ids = []
            for c in model.encode(prompt):
                ids = model._push(ids, c)
            windows.append(ids)
        expected = reference(model, torch.tensor(windows[:3]), group, True)
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "intertwined", "--check", *prompts]
        )
        actual = torch.frombuffer(bytearray(raw), dtype=torch.float64).reshape(-1, 384)
        torch.testing.assert_close(
            actual[:384], expected.reshape(-1, 384), atol=1e-10, rtol=0
        )
        tail = reference(model, torch.tensor([windows[-1]]), group, True)
        torch.testing.assert_close(actual[384:], tail[0], atol=1e-10, rtol=0)

    def test_intertwined_default(self):
        prompt = ("~春風吹過山，秋雨落在江。" * 12)[:128]
        args = ["--check", prompt, prompt[:64]]
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "intertwined", *args]
        )
        lp = np.frombuffer(raw, dtype="<f8").reshape(-1, 384)
        np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(lp[:64], lp[128:], atol=1e-10, rtol=0)
        self.assertEqual(raw, subprocess.check_output(["build/daughter", *args]))

    def test_interactive(self):
        output = subprocess.check_output(
            ["build/daughter"],
            text=True,
            input="/mode corrected\n/groups uniform\n/inspect 春風吹過山，秋雨\n/inspect 春風吹過山，秋雨落在\n/compare 今夜的月\n/groups uniform\n/quit\n",
        )
        self.assertIn("predicting slot 3", output)
        self.assertIn("predicting slot 5", output)
        self.assertRegex(output, r"吹[^\n]+match")
        self.assertRegex(output, r"春[^\n]+opening")
        self.assertEqual(output.count("我你妳她們他"), 2)
        self.assertEqual(output.count("+ 16  "), 2)
        self.assertEqual(output.count("TV "), 4)
        self.assertIn("TV 0.0000", output)
