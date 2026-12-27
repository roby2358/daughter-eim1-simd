"""Test descriptor collisions against dictionary readings and intervene at readout."""

import copy
import json
from pathlib import Path

import numpy as np
from pypinyin import Style, pinyin

from fetch import fetch
from transpile import tensors


def readings(c, style):
    return pinyin(c, style=style, heteronym=True, neutral_tone_with_five=True)[0]


def compare(vocab, desc):
    chars = [c for c in vocab if c.isalpha()]
    alphabet = [vocab.index(c) for c in chars]
    left, right = np.triu_indices(len(chars), 1)
    names = [readings(c, Style.TONE3) for c in chars]
    shared = np.array(
        [bool(set(names[i]).intersection(names[j])) for i, j in zip(left, right)]
    )
    primary = np.array([row[0] for row in names])
    same = primary[left] == primary[right]
    print(
        "Pairs, matching primary, matching any reading",
        len(left),
        same.sum(),
        shared.sum(),
    )
    for lo, hi in [(0, 96), (96, 128)]:
        x = desc[lo:hi, alphabet].T
        _, groups = np.unique(x, axis=0, return_inverse=True)
        groups = groups.ravel()
        equal = groups[left] == groups[right]
        print(
            lo,
            hi,
            "equal, primary, any",
            equal.sum(),
            (equal & same).sum(),
            (equal & shared).sum(),
        )
        print(
            "No shared reading",
            [
                chars[i] + chars[j]
                for i, j in zip(left[equal & ~shared], right[equal & ~shared])
            ],
        )
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        sim = (x @ x.T)[left, right]
        # Distinct base syllables prevent a homophone from matching all three tests.
        base = np.array([name[:-1] for name in primary])
        distinct = base[left] != base[right]
        print(
            "Same syllable, different tone",
            (~distinct & ~same).sum(),
            sim[~distinct & ~same].mean(),
        )
        for label, values in [
            ("initial", [readings(c, Style.INITIALS)[0] for c in chars]),
            ("final", [readings(c, Style.FINALS)[0] for c in chars]),
            ("tone", [name[-1] for name in primary]),
        ]:
            values = np.array(values)
            match = values[left] == values[right]
            print(
                label,
                "match / other cosine",
                sim[distinct & match].mean(),
                sim[distinct & ~match].mean(),
            )


def without(model, block):
    # Leave the input descriptors, hidden states and pointer fully intact.
    result = copy.copy(model)
    w = model.W
    result.unembed = (
        model.unembed - (w["output.meaning"][:, block] @ w["descriptors"][block]).T
    )
    return result


def intervene():
    import torch
    from daughter import Daughter

    torch.set_num_threads(2)
    m = Daughter.load("build")
    contexts = json.loads(Path("simulations.json").read_text())["shared"]["contexts"]
    ids = torch.tensor([m.encode(c) for c in contexts])
    controls = [without(m, slice(96)), without(m, slice(96, 128))]
    counts = [0, 0]
    examples = {}
    for batch in ids.split(12):
        ref = m.forward(batch).argmax(-1)
        for j, model in enumerate(controls):
            alternative = model.forward(batch).argmax(-1)
            changed = alternative != ref
            counts[j] += int(changed.sum())
            for i, t in changed.nonzero().tolist():
                a, b = m.vocab[ref[i, t]], m.vocab[alternative[i, t]]
                if a.isalpha() and b.isalpha() and 5 <= t <= 15:
                    examples.setdefault(j, (m.decode(batch[i, : t + 1].tolist()), a, b))
                    break
    print("Changed winners removing 0-95, 96-127 at output", counts, "of", ids.numel())
    print("First short alphabetic flips (prompt, full, removed)", examples)


if __name__ == "__main__":
    compare(
        json.loads(fetch("config.json"))["vocab"],
        tensors(fetch("model.safetensors"))["descriptors"],
    )
    intervene()
