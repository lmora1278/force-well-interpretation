# Model card: FORCE final candidates v2

Owner: Liam Mora. Final score access: December 12, 2026, America/Chicago.
UTC run: 2026-12-13T03:24:22.159386+00:00 to 2026-12-13T03:24:29.386539+00:00.

## Identity and intended use

- Protocol: expanded-v2; artifact schema 2.
- Training and evaluation revision: `f7f0b22d7e6b6290a56be220c22acfd880edfcb4`.
- Models SHA256: `b58fa853ca434c9349647d6bb4ac371aa5b7e47d91503d8f4869aa5e6a191764`.
- Metadata SHA256: `fc347fc4e501993d5f265c02035972fa9b30ac0ad6e6823ba70272c43ebe562a`.
- Archive SHA256: `e996c8466f2d0dc7116daa71485cc90c31fcfac6345a5bb33165026478b642e9`.
- Package version: 0.1.0; locked environment in that revision.
- Local bundle: artifacts/force_final/v2; never overwrite or load untrusted joblib.

Educational sonic-log reconstruction and exploratory sandstone screening from
GR (API), RHOB (g/cm³) and NPHI (fraction). No forecasting horizon: the target is
the same logged interval. No hydrocarbon, reserve, drilling, safety or autonomous
geological decision is supported. There is no deployed FORCE service claim.

## Training and selection

78 development wells; 7,800 eligible sampled rows per task, cap 100/well, seed 577.
All models within each task share rows. Complete predictors and observed task
targets required; no target imputation or test-driven clipping. Scaling/PCA fit
development data only. The selected sonic model remains the depth 4/leaf 50 tree.
Seven regressors and five classifiers are fixed by EVALUATION_PLAN.md.

Linear converged in 500 updates, PCA-linear in 204 and logistic in 3,418. The neural
network reached 2,000 updates without meeting tolerance, permitted beforehand as
a fixed-budget comparison and retained as a limitation. No test-based extension.
Mean/median/prior baselines come only from development samples.

## Evaluation populations and findings

20 reserved wells, 223,552 source rows. Regression: 172,672 eligible/scored rows;
50,880 excluded for missing required measurements. Classification: 174,241 eligible
rows; score a fixed 2,000-row sample, 100/well. The 172,241 sampling omissions are
separate from 49,311 ineligible rows. All candidates within a task score identical
rows. These classification findings are sampled, not full-population estimates.

| Regressor | Pooled MAE (µs/ft) | RMSE (µs/ft) |
| --- | ---: | ---: |
| Mean baseline | 24.560 | 30.056 |
| Median baseline | 25.425 | 32.672 |
| Linear | 8.783 | 12.125 |
| Tree, fixed primary | 8.136 | 11.500 |
| PCA2-linear | 8.694 | 12.068 |
| Forest | 7.670 | 10.986 |
| Boosting | 7.427 | 10.740 |

Tree beats median in 20/20 wells and linear in 16/20; per-well MAE ranges 5.296–17.612.
Equal-weight tree MAE is 8.488. Forest/boosting have lower observed pooled errors,
but this does not retrospectively change the primary selection.

KNN balanced accuracy 0.715, recall 0.460, AP 0.700 and log loss 0.633; prior log loss
is 0.481. Neural balanced accuracy 0.678, recall 0.382, AP 0.683, log loss 0.309.
Logistic balanced accuracy 0.580, recall 0.196; Gini tree 0.646 and 0.315 respectively.
All thresholds remain 0.5. See the aggregate metrics for full confusion matrices,
Brier scores, well/rock slices and support diagnostics; no calibration claim.

## Limitations, support and failures

Correlated depths and related wells limit independent-sample inference. No
row-independent confidence intervals are claimed. Entire-well exclusion reduces
leakage but cannot guarantee transfer. Rare rock types have sparse support:
code 88000 MAE 55.54 on 20 rows from one well; code 90000 MAE 26.73 on 460 rows in 11 wells.
The 125 out-of-range regression rows have MAE 19.96 versus 8.13 inside the marginal
training envelope. Bounds are not a joint-support or safety guarantee. All such
rows remain in primary scoring. KNN misses 201/372 sandstone positives; one well
has recall 0.020. Finite-budget neural nonconvergence remains unresolved.

Missing-DTC intervals lack observed truth for direct validation. Expert rock labels
are interpretations. Complete cases may be systematically different from excluded
rows. Clusters are geometric summaries, not lithology truth. NLOD 2.0 governs data;
MIT governs repository code. No private/person-level data are used.

## Evidence and reproducibility

Notebook 09 and reports/final_v2 reproduce tables/figures without raw data or
rescoring. Aggregate copies are byte-identical to the completed original run and
checksummed. Model/prediction payloads remain local and ignored. To reproduce
fitting/scoring, use frozen revision f7f0b22 in a separate checkout with locked
dependencies and the audited archive, writing new output paths. Preserve and
label any rerun; it is not a new untouched holdout. Do not change models on these
test findings. Further improvement requires new independent evaluation evidence.
