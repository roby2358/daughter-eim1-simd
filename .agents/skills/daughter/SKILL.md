---
name: daughter
description: Reproduce Daughter feed-forward interventions and first-layer value bases.
---

Use `just cc-features` from the repository root with PyTorch and safetensors installed.
The recipe reads the pinned upstream model, calibration sequences and uniform
groups. It prints neuron selections and held-out effects without changing the checkpoint.

Use `just cc-values` with PyTorch and safetensors installed to refit value_basis.json.
The recipe fetches and verifies the pinned model. Run `just build` afterwards to embed the bases.
Use `just cc-pointer` to refit the paired copy maps, then `just build` to embed them.
