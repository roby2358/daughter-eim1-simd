"""Measure all four programs against PyTorch Daughter and cache notebook data."""

import json
import subprocess
from pathlib import Path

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


MODES = ("exact", "corrected", "intertwined", "discrete")


def texts(model, rows):
    return [model.decode(row) for row in rows.tolist()]


def sample(model, prompts):
    # One continuous draw per candidate, shared across all five programs.
    noise = np.random.default_rng(8143).gumbel(size=(len(prompts), 64, 384))
    histories = prompts.clone()
    for step in range(64):
        z = model.forward(histories)[:, -1] / 0.85
        z[:, 1] = -torch.inf
        choice = (z + torch.from_numpy(noise[:, step])).argmax(1, keepdim=True)
        histories = torch.cat([histories, choice], 1)
    ref = histories[:, prompts.size(1) :]
    inputs = texts(model, prompts)
    result = {"contexts": inputs, "Daughter": texts(model, ref)}
    for mode in MODES:
        raw = subprocess.check_output(
            ["build/daughter", "--mode", mode, "--rollout", *inputs],
            input=noise.tobytes(),
        )
        ids = np.frombuffer(raw, dtype="<u2").reshape(len(inputs), 64)
        result[mode] = texts(model, ids)
        print(
            mode, "sample", int((ids != ref.numpy()).sum()), "differences", flush=True
        )
    assert result["exact"] == result["Daughter"]
    return result


def write_audit(prompts):
    """Restore one discarded direction at the final position of each prefix."""
    raw = subprocess.check_output(["build/daughter", "--write-rows", *prompts], text=True)
    gains = np.array([[float(x) for x in line.split()] for line in raw.splitlines()])
    assert gains.shape == (len(prompts), 64)
    projection = json.loads(Path("projection.json").read_text())
    return dict(
        prefixes=len(prompts),
        axis=projection["joint_axis"],
        state=projection["state_variance"],
        energy=projection["write_energy"],
        gain=gains.mean(axis=0).tolist(),
        helped=(gains > 0).mean(axis=0).tolist(),
    )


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
    ref = torch.cat([m.forward(batch).exp() for batch in ids.split(24)])
    shared = {"contexts": prompts, "Daughter": texts(m, ref.argmax(-1))}
    for mode in MODES:
        args = ["build/daughter", "--mode", mode]
        raw = subprocess.check_output([*args, "--check", *prompts])
        p = torch.frombuffer(bytearray(raw), dtype=torch.float64).reshape_as(ref).exp()
        shared[mode] = texts(m, p.argmax(-1))
        if mode == "exact":
            torch.testing.assert_close(p, ref, rtol=0, atol=1e-10)
        for label, i in [("poems", slice(192)), ("balanced", slice(192, None))]:
            hits = (ref[i].argmax(-1) == p[i].argmax(-1)).sum().item()
            n = len(ids[i]) * 64
            tv = (p[i] - ref[i]).abs().sum(-1).mean().item() / 2
            print(
                f"{mode} {label}: {hits}/{n} ({hits / n:.2%}), TV {tv:.12f}", flush=True
            )

    # Use equal-length openings so each reference batch has no padding.
    data = {
        "shared": {k: v[:192] for k, v in shared.items()},
        "balanced": {k: v[192:] for k, v in shared.items()},
        "sampled": sample(m, ids[:32, :7]),
        "write_audit": write_audit(prompts[:192]),
    }
    Path("simulations.json").write_text(json.dumps(data, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
