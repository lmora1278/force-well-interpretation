# Session checkpoint

Updated December 12, 2026. Owner: Liam Mora.
Branch: feature/ensemble-comparison; based on ensemble merge 4ed5981.

## Current state

- Added shared-sample regression experiment and applied notebook 07.
- Five candidates use 5,800 training and 2,000 validation rows, capped at 100/well.
- Forest MAE 8.371; boosting 8.540; single tree 9.536; linear 10.098; baseline
  19.134 microseconds/ft. Small forest/boosting gap is descriptive, not decisive.
- ENSEMBLE_COMPARISON.md records settings, limitations and sample fingerprints.
- Local predictions, stage curves, identities and executed notebook are under
  ignored artifacts/force_ensembles/. Source notebook outputs are cleared.
- No reserved-well scoring. Existing v1 artifacts and local data preserved.

## Verification

Full suite: 213 tests passed, including clean-kernel notebook execution. Ruff checks passed. Two existing Starlette/Windows ZMQ warnings remain. The rendered metrics/stage chart was inspected. No reserved-well scoring.

## Next

Commit/push this milestone and merge after CI passes. Then implement custom PCA,
k-means and DBSCAN with correctness tests and their applied evidence. Inspect
available course references first. Update notebook 04 to use custom PCA and
build notebook 08 for bounded development clustering. Follow FINAL_RUBRIC_ALIGNMENT.md.
After remaining method coverage, freeze expanded final protocol, create new
versioned artifacts and perform final evaluation. Finish README, fresh-clone
reproduction, rubric audit and submission; no oral defense is required by guide.
