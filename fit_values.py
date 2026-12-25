"""Fit ex87's two output bases from the pinned first-layer writes."""
import json
from pathlib import Path

import torch
from fetch import HASHES, fetch


def fit(model, labels):
    from daughter import rms_norm

    h = rms_norm(model.embed)
    bases = []
    for i in range(2):
        key = f"layers.0.heads.{i}"
        values = h @ model.W[key + ".v"].T @ model.W[key + ".o"].T
        means = torch.stack([values[labels == g].mean(0) for g in range(16)])
        residual = values - means[labels]
        _, _, vh = torch.linalg.svd(residual, full_matrices=False)
        bases.append(vh[:8].tolist())
    return bases


if __name__ == "__main__":
    for name in HASHES:
        fetch(name)
    from daughter import Daughter

    torch.set_num_threads(2)
    groups = json.loads(Path("groups.json").read_text())
    bases = fit(Daughter.load("build"), torch.tensor(groups["frequency"]["labels"]))
    Path("value_basis.json").write_text(json.dumps(bases) + "\n")
