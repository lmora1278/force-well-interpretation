# Session checkpoint

Updated December 12, 2026. Owner: Liam Mora.
Branch: feature/final-results. Frozen training/evaluation revision: f7f0b22.

## Current state

The reserved evaluation completed once. V2 bundle and original outputs remain
unchanged. Verified report/metrics aggregate copies are committed-ready under
reports/final_v2 with checksums. Notebook 09 reads only those aggregates; it does
not fit or rescore. The model card is complete and README leads with final results.
Tree MAE 8.136, median 25.425, forest 7.670, boosting 7.427 on 172,672 regression rows.
Classification is a fixed 2,000-row sample: KNN BA 0.715 but poor log loss and many
missed positives. No model reselection or post-test tuning. All failures retained.

## Verification

Three final-report checks passed: aggregate integrity/accounting, notebook structure and execution. Ruff passed. Figures visually reviewed. Prior full implementation suite: 256 passed; full final-revision verification remains for the fresh-clone milestone.

## Next

Commit/push this reporting milestone and merge after CI passes. Then verify a
fresh clone at committed revision (locked installation, tests and notebook 09),
review final README/rubric claims and submission cleanliness. Do not rerun final
scoring just to regenerate the report; notebook 09 requires only committed files.
Original artifacts/force_final/v2 and artifacts/force_evaluation/v2 remain ignored
local evidence; retain them. Finish submission link by the user's deadline.
