---
name: daughter
description: Reproduce the Daughter feed-forward intervention study.
---

Use `just cc-features` from the repository root with PyTorch and safetensors installed.
The recipe reads the pinned upstream model, calibration sequences and uniform
groups. It prints neuron selections and held-out effects without changing the checkpoint.
