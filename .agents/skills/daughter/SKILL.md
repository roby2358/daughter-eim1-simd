---
name: daughter
description: Reproduce Daughter attention maps, feed-forward interventions and pointer diagnostics.
---

Use `just cc-features` from the repository root with PyTorch and safetensors installed.
The recipe reads the pinned upstream model, calibration sequences and uniform
groups. It prints neuron selections and held-out effects without changing the checkpoint.

Use `just cc-values` with PyTorch and safetensors installed to refit value_basis.json.
The recipe fetches and verifies the pinned model. Run `just build` afterwards to embed the bases.

Use `just cc-projection` to refit the joint state/write basis and discarded directions.
After a refit run `just benchmark` to refresh the four-mode notebook data and
single-direction interventions, then `just cc-axes` to refresh the pointer audit.
Use `just cc-pointer` to refit the paired copy maps, then `just build` to embed them.

Use `just cc-axes` to replay single-direction deletions on the second shared sample and refresh axes.json.

Use `just cc-structure` with NumPy to audit exact character equivalence, matrix
ranks and feed-forward bounds. After each procedural change run `just cc-verify`
with the test dependencies to check checkpoint agreement and layer states.

Use `just cc-phonetics` with test dependencies and pypinyin 0.55.0 to compare
descriptor groups against dictionary readings and remove each output term.
