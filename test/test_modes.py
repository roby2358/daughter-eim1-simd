"""Check compact ex80 programs against the standalone C modes."""

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np
import torch
from daughter import Daughter, rms_norm


def recent(ids, d):
    return torch.nn.functional.pad(ids, (d, 0), value=384)[:, : ids.size(1)]


def mean_by(index, x, n, shrink):
    sums = torch.zeros((n, 128), dtype=x.dtype)
    sums.index_add_(0, index.flatten(), x.reshape(-1, 128))
    counts = index.flatten().bincount(minlength=n)
    return sums / (counts + shrink).clamp_min(1)[:, None]


def contextual_inputs(m, ids):
    # Independently reconstruct short histories in hidden space, then
    # let PyTorch do the original projections instead of table lookups.
    fit = torch.tensor(np.loadtxt("calibration.txt", dtype=np.int64))
    x = m.embed[fit]
    norm = rms_norm(x)
    for i in range(2):
        key = f"layers.0.heads.{i}"
        a = m._scores(norm, key, i).softmax(-1)
        x = x + a @ (norm @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
    h = rms_norm(
        x + (rms_norm(x) @ m.W["layers.0.first"].T).relu() @ m.W["layers.0.second"].T
    )
    base = mean_by(fit, h, 385, 0)
    residual = h - base[fit]
    prior = mean_by(recent(fit, 1), residual, 385, 0)
    older = mean_by(recent(fit, 2), residual - prior[recent(fit, 1)], 385, 0)
    delta = mean_by(fit * 385 + recent(fit, 1), residual, 384 * 385, 3)
    common = base[ids] + older[recent(ids, 2)]
    return common + prior[recent(ids, 1)], common + delta[ids * 385 + recent(ids, 1)]


def reference(m, ids, group, correct, combined):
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
            norm, values = (
                contextual_inputs(m, ids) if combined else (rms_norm(x), rms_norm(x))
            )
            for i in range(2):
                key = f"layers.1.heads.{i}"
                att = m._scores(norm, key, i).softmax(2)
                x = x + att @ (values @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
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
                expected = reference(model, ids, group, mode != "rules", False)
                raw = subprocess.check_output(
                    ["build/daughter", "--mode", mode, "--check", text]
                )
                actual = torch.tensor(
                    np.frombuffer(raw, dtype="<f8").copy()
                ).reshape_as(expected)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)

    def test_combined(self):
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
        expected = reference(model, torch.tensor(windows[:3]), group, True, True)
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "combined", "--check", *prompts]
        )
        actual = torch.frombuffer(bytearray(raw), dtype=torch.float64).reshape(-1, 384)
        torch.testing.assert_close(
            actual[:384], expected.reshape(-1, 384), atol=1e-10, rtol=0
        )
        tail = reference(model, torch.tensor([windows[-1]]), group, True, True)
        torch.testing.assert_close(actual[384:], tail[0], atol=1e-10, rtol=0)

    def test_base_pointer(self):
        # Log probabilities from ex80's independent Python extended rules.
        prompt = ("~我愛你，你愛我。我愛" * 12)[:128]
        raw = subprocess.check_output(
            ["build/daughter", "--mode", "base", "--check", prompt, prompt[:64]]
        )
        lp = np.frombuffer(raw, dtype="<f8").reshape(-1, 384)
        np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(lp[:64], lp[128:], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            lp[[0, 10, 63], 3:5],
            [
                [-2.8267636086937236, -3.5657495184367827],
                [-2.250553333100509, -0.2336188089085002],
                [-0.8311742303382801, -1.8930148092343093],
            ],
            atol=1e-10,
            rtol=0,
        )

    def test_stages(self):
        prompt = ("~春風吹過山，秋雨落在江。" * 12)[:128]
        previous = None
        args = ["--check", prompt, prompt[:64]]
        for mode in ("base", "roles", "aligned", "theme", "discrete"):
            raw = subprocess.check_output(["build/daughter", "--mode", mode, *args])
            lp = np.frombuffer(raw, dtype="<f8").reshape(-1, 384)
            np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(lp[:64], lp[128:], atol=1e-10, rtol=0)
            if previous is not None:
                self.assertGreater(np.max(np.abs(lp - previous)), 1e-7)
            previous = lp
        self.assertEqual(raw, subprocess.check_output(["build/daughter", *args]))

    def test_interactive(self):
        output = subprocess.check_output(
            ["build/daughter"],
            text=True,
            input="/mode uniform\n/groups\n/inspect 春風吹過山，秋雨\n/inspect 春風吹過山，秋雨落在\n/compare 今夜的月\n/groups\n/quit\n",
        )
        self.assertIn("predicting slot 3", output)
        self.assertIn("predicting slot 5", output)
        self.assertRegex(output, r"吹[^\n]+match")
        self.assertRegex(output, r"春[^\n]+opening")
        self.assertEqual(output.count("我你妳她們他"), 2)
        self.assertEqual(output.count("+ 16  "), 2)
        self.assertEqual(output.count("TV "), 10)
        self.assertIn("TV 0.0000", output)
