# Session checkpoint

Updated December 8, 2026. Owner: Liam Mora.
Branch: feature/classification-comparison; based on neural-network merge d08c8ea.

## Current state

- Added a shared-sample development classifier experiment and notebook 06.
- Compared logistic regression, Gini tree, KNN and neural network with the prior
  baseline on 5,800 training and 2,000 validation observations, capped at 100/well.
- KNN led sampled balanced accuracy (.758) but had poor log loss (.714).
  Neural precision was higher (.646), with lower recall (.536) and no tolerance
  convergence within 2,000 updates. No settings changed after this comparison.
- Full interpretation and reproducibility details: CLASSIFICATION_COMPARISON.md.
- Local outputs, sample identities, predictions and an executed notebook copy
  are under ignored artifacts/force_classification. Source outputs are cleared.
- Reserved test wells were not scored. Existing data and v1 artifacts preserved.

## Verification

Full suite: 192 tests passed, including the clean-kernel comparison notebook. Ruff checks passed. The two existing Starlette/Windows ZMQ warnings remain. Reviewed the rendered comparison chart; no final-test scoring occurred.

## Next

Commit and push this milestone, then merge after CI passes. Next implement the
required random forest and additional ensemble using custom regression trees,
followed by notebook 07. Continue custom PCA, k-means and DBSCAN as mapped in
FINAL_RUBRIC_ALIGNMENT.md. Required algorithm coverage remains incomplete.
Revise and commit the expanded evaluation protocol before reserved scoring;
preserve v1 and use new versioned artifacts for the expanded final candidates.
