# Custom regression ensembles

## Scope

The package implements BootstrapForestRegressor and ResidualBoostingRegressor
using the existing custom SquaredErrorTreeRegressor. Registry names are
bootstrap_forest and residual_boosting. This milestone verifies mathematics
and API behavior; no new field comparison or reserved-well scoring is performed.
Notebook 07 will compare these methods with the existing regression baselines.

## Random forest

For each of B trees, draw n training row positions with replacement. At each
splittable node, choose m distinct predictor columns without replacement and
search only those columns for the best squared-error split. Average all B tree
predictions: F(x) = sum(tree_b(x)) / B. Mean leaves and their average keep forest
predictions within the observed training target range.

Default controls: 30 trees, depth 5, minimum leaf size 20, seed 577. max_features
defaults to max(1, floor(sqrt(d))); an explicit integer may be used. These are API
defaults, not selected FORCE settings. A node remains a leaf if its sampled
features offer no improving split. The feature subset is drawn per node, not
once per tree. Stable feature ordering resolves equal-quality split ties.
The saved bootstrap_indices_ make the sampling inspectable and reproducible.

The standalone tree's default max_features=None still examines every feature,
preserving its earlier behavior. The new random_state only affects feature
sampling when fewer than all columns are requested. Refitting restarts the seed.

Bootstrapping rows is an ensemble mechanism, not a claim that depths are
independent. Row-level out-of-bag scoring is deliberately omitted: nearby rows
from the same well would not measure transfer to unseen wells. Whole-well
development validation remains the scientific evaluation boundary.

## Gradient boosting

Initialize F0 with the mean training target. At stage m, compute residuals
r_m = y - F_(m-1)(X), fit a shallow custom squared-error tree h_m to them, and
update F_m = F_(m-1) + learning_rate * h_m. Residuals are the negative gradient
of half squared error; leaf means give the optimal local squared-error correction.

Defaults: 50 stages, learning rate 0.1, depth 2 and minimum leaf size 20. No
subsampling, stochastic feature selection or early stopping is used. Training
history records full MSE initially and after each stage. staged_predict yields
independent arrays after each fitted tree; predict returns the final additive
model. Prediction retains the learning rate used during fitting, even if the
constructor setting is subsequently changed. Parameter changes require refitting
to train a different model. Fixed stages can overfit; lower training loss is not
proof of better well-level generalization.

## Contracts and evidence

Both estimators validate finite complete numeric inputs, positive tree counts,
depth/leaf controls, fitted state and feature width. Boosting requires shrinkage
in (0,1]; forest requires a nonnegative integer seed and a valid feature count.
Failed refits clear fitted state. No library ensemble or library tree is used
in production behavior. Scikit-learn provides estimator/validation interfaces
and independent references in tests.

Tests reproduce bootstrap draws, compare all-feature forest members with trusted
trees, verify arithmetic averaging, feature resampling across nodes, seed/refit
behavior, constant targets, invalid controls and input errors. Boosting tests
check exact hand-calculated stage updates, independent staged arrays, decreasing
training MSE on a controlled example, and trusted stagewise predictions.
Earlier single-tree tests remain part of verification.

## Course reference and adaptation

Randy Davila, Lecture 15, src/rice_dsm/ml/ensembles.py, in
https://github.com/RandyRDavila/Data-Science-Machine-Learning-Fall-2026
at inspected snapshot b697d54af35e43f9d5032d01d77fbc291d947aeb.

The course RandomForestClassifier exposes bootstrap draws and randomized tree
aggregation using a library classification tree. Here those mechanisms are
adapted to regression with our own squared-error trees, per-node feature
sampling, and mean aggregation. The course SquaredErrorGradientBoostingRegressor
supplies the residual-fitting/shrinkage approach. Our history also includes the
initial loss and our estimators support cloneable parameter APIs.

## Next applied experiment

Use fixed, bounded development samples shared with comparator regressors.
Evaluate MAE/RMSE in sonic-slowness units, inspect per-well errors and boosting
training curves, and distinguish averaging from sequential correction. Preserve
the 20 reserved wells. Freeze expanded candidate settings before final scoring;
the modified tree source requires new versioned final artifacts, not bypassing
the existing source-integrity checks or overwriting v1.
