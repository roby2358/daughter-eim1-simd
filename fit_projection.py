"""Reproduce the frozen ex84 state basis and two calibration offsets."""

import json
from pathlib import Path
import torch
from daughter import Daughter, rms_norm


def attention(m, x, layer):
    h = rms_norm(x)
    a = 0
    for i in range(2):
        key = f"layers.{layer}.heads.{i}"
        weights = m._scores(h, key, i).softmax(-1)
        a = a + weights @ (h @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
    return a


def fit(m, ids):
    x = m.embed[ids]
    base = x + attention(m, x, 0)
    x = (
        base
        + (rms_norm(base) @ m.W["layers.0.first"].T).relu() @ m.W["layers.0.second"].T
    )
    mean = attention(m, x, 1).mean((0, 1))
    rows = x.flatten(0, 1)
    mu = rows.mean(0)
    cov = (rows - mu).T @ (rows - mu) / len(rows)
    u = torch.linalg.eigh(cov)[1].flip(1)[:, :64]
    return dict(
        basis=u.T.tolist(),
        offset=(mu - mu @ u @ u.T).tolist(),
        restore=(mean - mean @ u @ u.T).tolist(),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    rows = Path("calibration.txt").read_text().splitlines()[:192]
    ids = torch.tensor([list(map(int, row.split())) for row in rows])
    projection = fit(Daughter.load("build"), ids)
    Path("projection.json").write_text(json.dumps(projection) + "\n")
