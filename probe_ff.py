"""Identify associated ReLU units and intervene on their residual writes."""

import json
from pathlib import Path

import torch
from daughter import Daughter


def features(model, ids):
    boundary = torch.isin(ids, torch.tensor(model.encode("~，。！？\n")))
    eligible = ~boundary & (ids != 1) & (ids != model.id[" "])
    opening = torch.zeros_like(boundary)
    opening[:, 1:] = boundary[:, :-1]
    repeats = (ids[:, :, None] == ids[:, None, :]).tril(-1).any(-1)
    groups = torch.tensor(json.loads(Path("groups.json").read_text())["uniform"]["labels"])
    pronoun = groups[ids] == groups[model.id["我"]]
    return eligible, {"opening": opening, "repeat": repeats, "pronoun": pronoun}


def correlations(activation, mask):
    centered = activation - activation.mean(0)
    target = mask.double() - mask.double().mean()
    scale = centered.norm(dim=0) * target.norm()
    return (target @ centered) / scale.clamp_min(1e-12)


def within_character(values, tokens):
    """Center each observation relative to occurrences of the same character."""
    sums = values.new_zeros(384)
    sums.index_add_(0, tokens, values)
    counts = tokens.bincount(minlength=384)
    return values - (sums / counts.clamp_min(1))[tokens]


def intervene(model, ids, reference, matrix, unit):
    # Removing a column cancels this neuron's write at every position.
    column = matrix[:, unit].clone()
    try:
        matrix[:, unit].zero_()
        changed = model.forward(ids).exp()
    finally:
        matrix[:, unit].copy_(column)
    return (reference - changed).abs().sum(-1) / 2


@torch.no_grad()
def probe(model, ids):
    eligible, masks = features(model, ids)
    train, test = eligible[:512], eligible[512:]
    cache = {}
    reference = model.forward(ids, cache)[512:].exp()
    for layer in range(2):
        acts = cache[f"layers.{layer}.mlp"]
        matrix = model.W[f"layers.{layer}.second"]
        fit, held = acts[:512][train], acts[512:][test]
        strength = fit.square().mean(0).sqrt() * matrix.norm(dim=0)
        for name, mask in masks.items():
            assoc = correlations(fit, mask[:512][train])
            unit = int(assoc.abs().argmax())
            # Match typical residual write size among the less associated half.
            distance = (strength - strength[unit]).abs()
            distance[assoc.abs() > assoc.abs().median()] = torch.inf
            distance[unit] = torch.inf
            control = int(distance.argmin())
            target = mask[512:][test]
            held_r = correlations(held, target)
            for kind, index in (("selected", unit), ("control", control)):
                tv = intervene(model, ids[512:], reference, matrix, index)[test]
                tokens = ids[512:][test]
                centered = within_character(held[:, index], tokens)
                indicator = within_character(target.double(), tokens)
                within = "   n/a"
                if indicator.norm() > 0:
                    within = f"{correlations(centered[:, None], indicator)[0]:+.3f}"
                print(f"{layer} {name:8} {kind:8} {index:3} {assoc[index]:+.3f} "
                      f"{held_r[index]:+.3f} {within} {tv[target].mean():.5f} {tv[~target].mean():.5f}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    rows = Path("calibration.txt").read_text().splitlines()
    print("L feature  kind     unit fit_r held_r within TV_yes TV_no")
    probe(Daughter.load("build"), torch.tensor([list(map(int, row.split())) for row in rows]))
