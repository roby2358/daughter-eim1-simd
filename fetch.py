"""Download and verify the pinned inputs to the Daughter transpiler."""

import hashlib
import subprocess
import sys
from pathlib import Path

BASE = "https://huggingface.co/Sauers/daughter-eim1/resolve/1b49d8f5743cfd0d6be303f63105ca12a6844371/"
HASHES = {
    "config.json": "36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092",
    "model.safetensors": "7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90",
    "daughter.py": "f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb",
}


def fetch(name):
    digest = HASHES[name]
    path = Path("build") / name
    path.parent.mkdir(exist_ok=True)
    data = (
        path.read_bytes()
        if path.exists()
        else subprocess.check_output(["curl", "-fsSL", "--retry", "2", BASE + name])
    )
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit(f"Checksum mismatch for {name}. Delete {path} and retry.")
    if not path.exists():
        path.write_bytes(data)
    return data
