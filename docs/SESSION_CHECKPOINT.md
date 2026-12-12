# Session checkpoint

Updated December 8, 2026. Owner: Liam Mora.
Branch: feature/regression-ensembles; based on comparison merge 5f6385b.

## Current state

- Added custom regression forest and residual boosting plus registry entries.
- Extended the existing tree with seeded per-node feature subsets. All-feature
  defaults retain earlier deterministic behavior; earlier tree tests still pass.
- See REGRESSION_ENSEMBLES.md for mathematics, API, references and limitations.
- No new FORCE ensemble fitting or reserved-well scoring in this milestone.
- Existing local data, source notebooks and v1 artifacts remain preserved.
- Applied ensemble notebook and unsupervised methods remain outstanding.

## Verification

Full suite: 209 tests passed; Ruff checks passed. The two existing Starlette and Windows ZMQ warnings remain. Focused ensemble, registry and earlier single-tree checks: 35 passed. No reserved-well scoring was performed.

## Next

Commit/push this milestone and merge after CI passes. Then build notebook 07
and its shared-sample regression experiment. Use fixed development settings,
MAE/RMSE, per-well diagnostics and training curves. Continue the custom PCA,
k-means and DBSCAN requirements afterward. Audit remaining rubric coverage.
Freeze the expanded evaluation protocol before reserved scoring; create new
versioned final artifacts and do not weaken source checks to reuse v1.
