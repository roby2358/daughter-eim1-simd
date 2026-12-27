"""Inspect the pinned weights without estimating equality from sample prompts."""

import json

import numpy as np
from fetch import fetch
from transpile import tensors


def classes(x):
    return len(np.unique(x, axis=0))


def audit(w):
    desc = w["descriptors"]
    print(
        "Descriptor columns",
        classes(desc.T),
        "rows",
        classes(desc),
        "row cardinalities",
        np.unique([len(np.unique(row)) for row in desc], return_counts=True),
        "nonzero",
        np.count_nonzero(desc),
    )
    default = []
    for row in desc:
        levels, n = np.unique(row, return_counts=True)
        default.append(levels[n.argmax()])
    print(
        "Exceptions after splitting and grouping",
        sum(
            np.count_nonzero(np.unique(desc[s].T, axis=0) - default[s])
            for s in (slice(96), slice(96, 128))
        ),
    )
    print("Bias rows", classes(w["bias"]), "bias columns", classes(w["bias"].T))
    vocab = json.loads(fetch("config.json"))["vocab"]
    _, codes, counts = np.unique(
        desc.T, axis=0, return_inverse=True, return_counts=True
    )
    for i in np.where(counts > 1)[0]:
        print("Shared descriptors", [vocab[j] for j in np.flatnonzero(codes == i)])
    print(
        "Nonmodal entries",
        sum(len(row) - np.unique(row, return_counts=True)[1].max() for row in desc),
    )
    embed = (w["input.word"] + w["input.meaning"] @ desc).T
    h = embed / np.sqrt(np.mean(embed**2, axis=1, keepdims=True) + 1e-6)
    values = []
    for i in range(2):
        key = f"layers.0.heads.{i}"
        v = h @ w[key + ".v"].T @ w[key + ".o"].T
        values.append(v)
        q, k = [h @ w[key + "." + name].T for name in "qk"]
        print(key, "value classes", classes(v))
        for a, b in zip(np.hsplit(q, 2), np.hsplit(k, 2)):
            scores = a @ b.T
            print("query/key classes", classes(scores), classes(scores.T))
    # A normalized weighted average cannot exceed its largest scalar projection.
    conditions = w["layers.0.first"].T
    upper = embed @ conditions + sum((v @ conditions).max(0) for v in values)
    print("FF0 provably inactive character/unit pairs", (upper < -1e-9).sum())
    # With no preceding token, each head has exactly one possible source.
    opening = (embed + sum(values)) @ conditions
    print(
        "Opening FF0 units below the safety margin",
        (opening < -1e-9).sum(),
        "out of",
        opening.size,
    )
    for key in ("layers.1.heads.0", "layers.1.heads.1", "pointer"):
        q = np.vsplit(w[key + ".q"], 2)
        k = np.vsplit(w[key + ".k"], 2)
        print(
            key,
            "split ranks",
            [int(np.linalg.matrix_rank(b.T @ a)) for a, b in zip(q, k)],
        )
    for name, a in w.items():
        rank = np.linalg.matrix_rank(a)
        if rank < min(a.shape) or not np.all(a):
            print(name, "rank", rank, "shape", a.shape, "zeros", (a == 0).sum())


if __name__ == "__main__":
    audit(tensors(fetch("model.safetensors")))
