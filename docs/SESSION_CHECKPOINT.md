# Session checkpoint

Updated December 12, 2026. Owner: Liam Mora.
Branch: feature/unsupervised-analysis; based on merge 0c65b71.

## Current state

Notebook04 now uses custom CenteredPCA while retaining its original regression
population and diagnostic dimensionalities. Notebook08 applies custom k-means
and DBSCAN to 1,160 complete-predictor rows from 58 training wells. Validation
and reserved wells are excluded from clustering. Clusters have weak rock-label
agreement; DBSCAN is sensitive to radius and often returns one group plus noise.
See PCA_ANALYSIS.md and CLUSTERING_ANALYSIS.md. No final-test scoring performed.
Local artifacts and source data preserved; source notebook outputs cleared.

## Verification

Full suite: 237 tests passed in 176 seconds, including clean-kernel PCA and clustering notebook execution. Ruff checks passed. Two existing Starlette/Windows ZMQ warnings remain. The clustering projection was visually inspected.

## Next

Commit/push, merge after CI passes. All required algorithms now have applied
notebook coverage, subject to final audit. Audit APIs, docstrings, requirement
mapping and remaining evidence. Freeze expanded final evaluation protocol before
creating a new artifact version and scoring reserved wells. Preserve v1.
Finish README/data access, clean-clone reproduction and submission checks.
Prioritize the user's Monday-midnight deadline; avoid optional infrastructure.
