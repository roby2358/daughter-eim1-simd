"""Replay ex80's paired combined-mode evaluation with the standalone binary."""

import subprocess

import numpy as np
import torch
from daughter import Daughter


def draw(m, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros((96, 1), dtype=torch.long)
    for _ in range(63):
        logits = m.forward(ids)[:, -1]
        logits[:, 1] = -torch.inf
        token = torch.multinomial((logits / 0.85).softmax(1), 1, generator=g)
        ids = torch.cat((ids, token), 1)
    return ids


def main():
    torch.set_num_threads(3)
    m = Daughter.load("build")
    noise = (
        np.random.default_rng(8142)
        .permutation(np.tile(np.arange(384), 8))
        .reshape(48, 64)
    )
    ids = torch.cat([draw(m, 8140), draw(m, 8141), torch.tensor(noise)])
    prompts = [m.decode(row) for row in ids.tolist()]
    ref = m.forward(ids).exp()
    for mode in (
        "rules",
        "uniform",
        "corrected",
        "combined",
        "base",
        "roles",
        "aligned",
        "theme",
        "discrete",
    ):
        args = ["build/daughter"]
        if mode != "discrete":
            args.extend(["--mode", mode])
        raw = subprocess.check_output([*args, "--check", *prompts])
        p = torch.frombuffer(bytearray(raw), dtype=torch.float64).reshape_as(ref).exp()
        for label, i in [("poems", slice(192)), ("balanced", slice(192, None))]:
            hits = (ref[i].argmax(-1) == p[i].argmax(-1)).sum().item()
            n = len(ids[i]) * 64
            tv = (p[i] - ref[i]).abs().sum(-1).mean().item() / 2
            print(
                f"{mode} {label}: {hits}/{n} ({hits / n:.2%}), TV {tv:.12f}", flush=True
            )


if __name__ == "__main__":
    main()
