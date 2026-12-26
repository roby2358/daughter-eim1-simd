"""Compile a paired rank-24 pointer on the simulator calibration histories."""

import json
from pathlib import Path

import torch
from fetch import HASHES, fetch


def fit(model, ids, rank=24):
    q = model.W["pointer.q"].T
    prev, curr = model.W["pointer.k"].T.split(64, dim=1)
    h = torch.cat([model.final_states(chunk) for chunk in ids.split(24)])
    queries = h @ q
    keys = torch.cat(
        (torch.nn.functional.pad(h[:, :-1] @ prev, (0, 0, 1, 0)), h @ curr), dim=-1
    )
    # Factor Q K.T without constructing the all-pairs matrix.
    a, b = [torch.linalg.qr(x.flatten(0, 1), mode="r").R for x in (queries, keys)]
    u, s, vh = torch.linalg.svd(a @ b.T)
    left = torch.linalg.solve(a, u[:, :rank] * s[:rank].sqrt())
    right = torch.linalg.solve(b, vh.T[:, :rank] * s[:rank].sqrt())
    return [(q @ left).T, (prev @ right[:64]).T, (curr @ right[64:]).T]


if __name__ == "__main__":
    for name in HASHES:
        fetch(name)
    from daughter import Daughter

    class Capture(Daughter):
        def _scores(self, x, name, index):
            if name == "pointer":
                self.final = x
            return super()._scores(x, name, index)

        def final_states(self, ids):
            self.forward(ids)
            return self.final

    torch.set_num_threads(3)
    ids = torch.tensor(
        [
            list(map(int, line.split()))
            for line in Path("calibration.txt").read_text().splitlines()
        ]
    )
    maps = fit(Capture.load("build"), ids)
    Path("pointer_basis.json").write_text(json.dumps([m.tolist() for m in maps]) + "\n")
