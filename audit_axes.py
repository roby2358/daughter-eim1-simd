"""Replay the second shared sample on the simulator's own pointer basis."""

import io
import json
from pathlib import Path
import subprocess
import numpy as np


def audit(texts):
    raw = subprocess.check_output(["build/daughter", "--axis-rows", *texts])
    rows = np.loadtxt(io.BytesIO(raw)).reshape(len(texts), 63, 24, 9)
    t, axis, src, new, best, cut, shares, mass, delta = rows.transpose(3, 0, 1, 2)
    assert (t == np.arange(1, 64)[None, :, None]).all()
    assert (axis == np.arange(1, 25)).all()
    is_mark = np.array([[c in "。，？！" for c in text] for text in texts])
    opener = np.zeros_like(is_mark)
    opener[:, 1:] = is_mark[:, :-1] & ~is_mark[:, 1:]
    eligible = (is_mark & np.maximum.accumulate(opener, axis=1))[:, 1:, None]

    def hits(mask, winners):
        return (
            eligible & mask[np.arange(len(texts))[:, None, None], winners.astype(int)]
        ).sum((0, 1))

    openings, marks = hits(opener, new), hits(is_mark, new)
    results = []
    for i in range(24):
        results.append(
            dict(
                axis=i + 1,
                positions=int((src != new)[:, :, i].sum()),
                characters=int((best != cut)[:, :, i].sum()),
                shares=int((best != shares)[:, :, i].sum()),
                mass=int((best != mass)[:, :, i].sum()),
                mean_pp=float(delta[:, :, i].mean() * 100),
                openers=int(openings[i]),
                marks=int(marks[i]),
            )
        )
    return dict(
        n=len(texts) * 63,
        boundaries=int(eligible.sum()),
        openers=int(hits(opener, src)[0]),
        marks=int(hits(is_mark, src)[0]),
        axes=results,
    )


if __name__ == "__main__":
    texts = json.loads(Path("simulations.json").read_text())["shared"]["contexts"][96:]
    Path("axes.json").write_text(json.dumps(audit(texts), indent=2) + "\n")
