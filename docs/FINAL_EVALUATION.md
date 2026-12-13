# Completed v2 evaluation — December 12, 2026

The frozen evaluation completed at revision f7f0b22. All original output hashes
passed verification. No retraining, tuning or selection followed score access.
See MODEL_CARD.md for model/data identities and all main results, notebook 09
for the reproducible final narrative and reports/final_v2 for byte-identical
aggregate copies of the original report and metrics. Original row predictions
remain local under artifacts/force_evaluation/v2 and are not overwritten.

Regression evaluated 172,672 eligible rows in 20 reserved wells. The fixed primary
tree MAE was 8.136 µs/ft versus 25.425 for median; boosting 7.427 and forest 7.670
were fixed secondary comparisons. Classification used 2,000 rows, 100 per well,
for all five candidates. KNN balanced accuracy 0.715 does not eliminate missed
positives or poor log loss. Full limitations and subgroup failures remain visible.

The following material is historical pre-score implementation evidence, not the
current final result. Its narrower v1 settings do not override EVALUATION_PLAN.md.

---

> December 12 amendment: the following v1 record is historical. Current code
> implements schema 2 / expanded-v2 as specified in EVALUATION_PLAN.md: seven
> regressors, five classifiers, 100 training rows per well, all eligible regression
> test rows and up to 100 classification test rows per well. Use a new artifact
> directory after the freeze is committed. No reserved scoring occurred in this
> preparation milestone; do not interpret old convergence facts as v2 evidence.

> December 8 update: see FINAL_RUBRIC_ALIGNMENT.md and FINAL_PROJECT_GUIDE.txt.
> The new explicit algorithm list supersedes the earlier bounded method scope.
> Do not open reserved-test scores until the expanded evaluation protocol is recorded.

# Final evaluation implementation and pre-score checkpoint

Owner: Liam Mora. November 26, 2026.
The real reserved wells remain unscored at this checkpoint.

## Verified training artifact

Local trusted bundle: artifacts/force_final/v1.
Source revision: 1234a2ddeaf7f4712838c55cd5e0a1472981313f.
Integrity checks and disjoint 78-development/20-reserved well identities passed.
Each task has 19,500 sampled training observations. Eligible development counts
were 548,686 for regression and 576,652 for classification. Linear converged in
510 updates, PCA2-linear in 204, and logistic in 3,243. These are training facts,
not final-performance results. The bundle retains all seven fixed candidates.

## Evaluator behavior

force_evaluate.score_reserved selects manifest wells before task eligibility,
calls predict/predict_proba only, and never fits, tunes or reselects models.
It verifies well identities, candidate sets and fixed selection/threshold.
It records every eligible observation's prediction, including unsupported inputs.
Pooled, support-specific, well and lithology metrics retain row/well counts;
empty support slices have zero rows and undefined metrics. Missing lithology is
an explicit regression slice. Single-class classification quantities follow the
existing explicit-null conventions.

Regression includes MAE, RMSE, signed bias, nonpositive-output counts,
equal-weight well MAE and paired well differences. Classification includes
confusion counts, prevalence, accuracy, balanced accuracy, precision, recall,
average precision, log loss, Brier score and positive flag rates. Rock-type
positive flag rate is recall for sandstone and false-positive rate otherwise.
The report tests the predeclared tree-versus-median MAE criterion without
changing the selected model. Results do not confer operational approval.

The command requires committed clean evaluator code and checks that prior
training source/configuration/protocol bytes still match the saved artifact.
It records evaluation revision, training revision, evaluator and artifact hashes.
A new destination is reserved with STARTED.json before scoring; COMPLETE.json
is written only after all reports/predictions are saved. Existing destinations
are never overwritten. Preserve incomplete runs and diagnose failures; do not
silently erase evidence or repeat selection after seeing scores.

## Next step after this code is merged

From a clean checkout, the following command opens the actual reserved scores:

```powershell
uv run --locked python -m dsm_project.experiments.force_evaluate --artifact artifacts/force_final/v1 --output artifacts/force_evaluation/v1
```

Do not run it before this implementation milestone is committed and merged.
No actual held-out scoring was used to develop these tests. All new evaluator
tests use hand-checkable synthetic data. The saved fitting artifact remains
unchanged; final evaluation is a separate, traceable record.

After scoring, inspect all results, write a final interpretation and model card,
and preserve losing candidates and failures. A reproducibility rerun is not a
fresh holdout. Follow EVALUATION_PLAN.md for any defect correction or amendment.
The reports and row predictions stay in ignored artifacts/; selected aggregate
evidence and final scientific interpretation will be committed separately.
