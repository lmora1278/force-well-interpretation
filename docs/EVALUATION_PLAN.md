# Expanded final evaluation protocol — v2

Owner: Liam Mora. Prepared December 12, 2026.
Protocol ID: expanded-v2. Artifact schema: 2.
Status: pre-score freeze, effective after this milestone is committed and merged.
No reserved-well scores were produced while preparing this protocol. It supersedes
the narrower November protocol; Git history preserves that decision record and
the local v1 bundle remains untouched. FINAL_PROJECT_GUIDE.txt defines the rubric.

## Scientific questions and prior selection

Reconstruct DTC (microseconds/ft) using GR, RHOB and NPHI in unseen wells. Compare
transparent and nonlinear models, and describe differences across wells and rock
labels. Supporting classification screens code 30000 sandstone against all other
observed codes, including mixed sandstone/shale. Targets, wells and depths never
enter predictors. PCA/clustering investigations remain development evidence;
clustering is not a lithology predictor and requires no invented DBSCAN inference.

Retain the previously selected depth 4/minimum-leaf 50 tree as the primary sonic
demonstration. Its advantage over linear was examined over five development splits;
it is also interpretable. The later forest/boosting comparison improved sampled
development MAE but is not a reason to erase that prespecified primary analysis.
Report both ensembles prominently as fixed secondary comparisons. No model will
be reselected after inspecting final scores. No primary classifier is promoted;
all classifiers remain exploratory, threshold 0.5 throughout.

## Immutable population and preprocessing

Use the original audited archive SHA256 and 20-well reserved manifest. Exclude
reserved wells before training eligibility, sampling or preprocessing. Final
training uses all 78 development wells, including former validation wells.
Regression requires complete GR/RHOB/NPHI/DTC; classification requires complete
predictors and an observed lithology. No target imputation, test-driven clipping,
new feature engineering, label-based sampling or replacement wells is allowed.

For each task, sample up to 100 eligible rows per development well with seed 577
using the existing sorted well/depth sampling function. This replaces the earlier
250-row final-training cap and matches the latest shared-sample comparisons.
Every candidate within a task receives identical rows. Record counts, well lists,
sample fingerprints, training ranges and fitted preprocessing. The cap balances
wells differently from full-row weighting and can underrepresent rare intervals.

## Frozen candidates

| Task/candidate | Procedure |
| --- | --- |
| Regression mean/median baselines | Constant from the same sampled training DTC |
| Linear | StandardScaler then custom LectureLinearRegressor: learning_rate=0.05, max_iterations=5000, gradient tolerance=1e-7 |
| Tree, primary | Custom SquaredErrorTreeRegressor: max_depth 4, min_samples_leaf 50, all features |
| PCA2-linear | StandardScaler, custom CenteredPCA(2), same custom linear estimator |
| Forest | Custom BootstrapForestRegressor: 30 trees, depth 5, leaf 20, max_features=2 per node, seed 577 |
| Boosting | Custom ResidualBoostingRegressor: 50 stages, learning_rate=0.1, depth 2, leaf 20 |
| Classification prior | DummyClassifier prior from the same sample |
| Logistic | StandardScaler then custom BatchLogisticClassifier: learning_rate=0.2, max_iterations=20000, gradient tolerance=1e-7, threshold 0.5 |
| Gini tree | Custom GiniTreeClassifier: max_depth 4, min_samples_leaf 20 |
| KNN | StandardScaler then custom KNNClassifier: 15 neighbors, uniform votes, batch_size=128 |
| Neural network | StandardScaler then custom BinaryMLPClassifier: 8 hidden units, learning_rate=0.05, max_iter=2000, training-loss tolerance=1e-7, seed 577 |

No PCA whitening, class weighting, regularization or hyperparameter search is
added. Exact estimator parameters and class identities are saved in metadata.
Linear, PCA-linear and logistic must converge under their existing criteria before
artifact creation. The neural network is explicitly a finite-budget candidate:
save and report its actual convergence flag, update count and final training loss.
Nonconvergence is a limitation, not a hidden pass; no test-guided budget extension
is allowed. Invalid/nonfinite fitting still fails. Different convergence criteria
across estimators are not interchangeable.

## Fixed scoring populations

Regression: all eligible rows of the 20 reserved wells, identical for all seven
regressors. Classification: up to 100 eligible rows per reserved well, seed 577,
identical for all five classifiers. This bounds exact KNN cost (training rows
times query rows) while retaining whole-well separation. Sampling uses well/depth
order and the fixed seed, never outcome values or predictions. Missing labels
affect eligibility only. Do not compare sampled classification numbers with older
full-validation numbers as if populations were identical.

Coverage records raw, eligible and scored counts, sampling omissions, wells with
no eligible rows, support coverage and sorted scored-ID fingerprints. Saved
prediction tables identify every scored observation. In classification, all
pooled/per-well/rock/support metrics refer to the capped sample, not the full
eligible population. In regression they refer to all eligible reserved rows.

## Metrics and variability

Regression primary metric: pooled MAE in microseconds/ft; also RMSE and signed
bias (prediction minus observation). Report per-well MAE, equal-weight mean well
MAE, rock slices with row/well counts, and nonpositive prediction counts. For
the fixed primary tree, summarize paired per-well differences against linear,
median, forest and boosting: median/range and count favoring the tree. These
are descriptive variability summaries, not independent-row confidence intervals.

Classification: prevalence, accuracy, balanced accuracy, precision, recall,
average precision, log loss, Brier score and confusion counts in class order 0/1.
Report per-well and rock-type flag rates with support. Undefined single-class
quantities remain null; distinguish undefined recall from zero positive predictions.
No threshold tuning or calibration is performed on test labels. Preserve poor
KNN log loss and any neural nonconvergence rather than only reporting ranking gains.

## Support and interpretation

Store marginal inclusive feature minima/maxima from each task's training sample.
Primary metrics include every row in that task's fixed scoring population,
including out-of-range inputs; separately report inside/outside range metrics.
Bounds are diagnostics, not a joint-density guarantee or a physical safety limit.
Negative NPHI is not automatically rejected if observed in training. Never change
the envelope or hide unsupported cases after opening scores.

If the tree fails to beat the median baseline on pooled MAE, retain the failure
and do not present it as validated reconstruction. Do not substitute the test
winner as the selected model. Even success is educational evidence from this
collection, not proof of acceptable operational error or transfer to other basins.
The classifier does not detect hydrocarbons. No deployed API/UI or operational
monitoring claim follows from these offline results.

## Artifact and execution gates

1. Commit and merge this protocol and its aligned fitter/evaluator tests.
2. At clean identifiable source, fit candidates without reserved scoring into a
   new directory such as artifacts/force_final/v2. Never overwrite v1 or any bundle.
3. Save schema/protocol ID, candidate identities/parameters, training fingerprints,
   preprocessing/support/convergence, source revision, source/config/lock/protocol
   hashes, archive hash, runtime packages and serialized model checksum.
4. Verify bundle integrity and frozen policy before deserializing trusted local
   files or scoring. Schema 1 bundles are rejected by this v2 runner. Source/hash
   compatibility checks remain strict; do not bypass them to reuse v1.
5. At clean compatible source, reserve a new output directory and write STARTED
   before score access. Predict only; no fitting/selection. Save all candidates'
   predictions, coverage, metrics, final report and completion checksums.
6. Produce final results notebook/model card, review claims and reproduce from
   the final committed revision. Update README and submission evidence.

One-time evaluation means no test-guided tuning or selection. Any reproducibility
rerun or necessary correction must preserve prior output and explicitly record
test reuse and the reason. A failed/incomplete run is not erased. Historical
product/interface plans do not add API/UI or oral-defense requirements to the
explicit final rubric. This offline evaluation and its limitations are the
submission evidence.
