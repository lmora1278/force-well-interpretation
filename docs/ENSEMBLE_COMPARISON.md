# Regression ensemble comparison

Updated December 12, 2026. Owner: Liam Mora.

## Design

Question: can averaging randomized trees or sequential residual correction
improve sonic-slowness reconstruction across development wells? Features remain
GR, RHOB and NPHI; target is observed DTC in microseconds/ft. The existing split
excludes 20 reserved wells and retains 58 training and 20 validation wells.
Seed 577 samples at most 100 complete rows per well, giving 5,800 training and
2,000 validation rows. All five candidates use the same rows. Scaling is fitted
on training only for linear regression. Missing targets are never imputed.

Fixed settings: single tree depth 4/leaf 50 (from earlier development evidence);
forest 30 trees/depth 5/leaf 20/two features per node/seed 577; boosting 50 stages,
depth 2/leaf 20/learning rate .1. No hyperparameter search or early stopping.
The single-tree comparator has prior development tuning, so this is comparative
development evidence rather than an independent final audit.

## Recorded sampled results

| Model | MAE | RMSE | Signed bias |
| --- | ---: | ---: | ---: |
| Mean baseline | 19.134 | 23.405 | -0.915 |
| Linear | 10.098 | 14.513 | 0.125 |
| Single tree | 9.536 | 13.888 | -1.735 |
| Forest | 8.371 | 11.983 | -1.068 |
| Boosting | 8.540 | 12.341 | -0.994 |

All errors are microseconds/ft. Forest MAE improves about 12.2% over the single
tree and is lower than every individual forest member's MAE in this run.
The .169 MAE gap versus boosting is small, with no uncertainty claim attached.
Both ensembles still have substantial errors and slight overall underprediction.
Linear fitting met its gradient tolerance after 556 iterations.

## Interpretation and limits

Notebook 07 shows target distributions, correlations, shared-sample metrics,
boosting stage curves, member-versus-average error, paired well errors and
residual plots. Stage curves are diagnostic: the final count remains 50.
The variance-of-an-average derivation motivates randomization but is not an
estimated prediction interval. Row OOB scores are omitted because correlated
depths would not simulate an unseen well. The applied narrative follows the
reviewed Lecture 15 forest and boosting notebooks; see REGRESSION_ENSEMBLES.md.

One split/seed, capped rows, missingness, geological differences and development
reuse limit conclusions. Do not directly compare these estimates with earlier
full-validation tables. Reconstruction where DTC is observed does not validate
filling genuinely missing logs. No operational tolerance or final winner is set.

## Reproduction

Run `uv run --locked python -m dsm_project.experiments.force_ensembles` or execute
notebooks/07-regression-ensembles.ipynb with the DSM Project kernel. The audited
archive at data/local/force-train.zip is required and checksum verified. Consult
DATASET_CARD.md for source, license and acquisition. Outputs are ignored under
artifacts/force_ensembles: validation.json, sample_ids.csv, predictions.csv,
per_well.csv and stages.csv. Integration testing saves an executed notebook
review copy there. Committed notebook outputs remain cleared.

Sample identities:
- Training: bf388d5339fcec41b0e9b454952636f3968bce95a52263f9955d068f96adf59c
- Validation: c9f988e51c7a7f07b65bee790df9652ec4c37ceb9a3f853b8c80b9fbd8336d76

Tests check well isolation, reserved-data independence, row-order invariant
sampling, complete-case filtering, training-only scaling, identical validation
rows and stage consistency. The notebook executes against local full data;
CI without that archive skips the full-data integration but runs synthetic tests.
Reserved wells were not scored and existing v1 artifacts remain preserved.
