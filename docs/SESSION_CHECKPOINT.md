# Session checkpoint

Updated December 8, 2026. Owner: Liam Mora.
Branch: feature/neural-network; based on merged classifier milestone c80480a.

## Current state

- Added a custom single-hidden-layer binary neural network and registry entry.
- Mathematical tests cover all parameter gradients, simultaneous updates,
  nonlinear learning, numerical stability and API contracts.
- NEURAL_NETWORK.md documents the model, source references and limitations.
- No FORCE model fitting or reserved-well scoring in this milestone.
- Existing local data, notebooks and v1 artifacts remain preserved.
- Required algorithms and applied notebook coverage are still incomplete.

## Verification

Full suite: 187 tests passed. Ruff checks passed. The two existing Starlette and Windows ZMQ warnings remain; no failures. Focused network and registry checks passed 24 tests before the full run.

## Next

Save this milestone through commit/push and merge after CI passes. Next create
the joint classification comparison notebook and a reproducible experiment
runner. Compare logistic regression, tree, KNN and neural network on identical,
bounded development rows, with whole-well partitions and training-only scaling.
Record sampling and fixed settings; do not score the reserved wells. Continue
ensemble and unsupervised requirements in FINAL_RUBRIC_ALIGNMENT.md afterward.
Preserve v1 artifacts and commit the expanded protocol before final evaluation.
