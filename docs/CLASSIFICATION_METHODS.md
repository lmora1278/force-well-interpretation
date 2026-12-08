# Classification tree and nearest neighbors

## Scope and status

The package now implements `GiniTreeClassifier` and `KNNClassifier` directly.
This milestone verifies algorithm behavior on analytic and synthetic examples;
it does not report FORCE performance or score the reserved wells. The planned
joint classification notebook will compare these methods with logistic
regression and a small neural network on identical development observations.

## Classification tree

For a node containing class proportions p_k, Gini impurity is
`G = 1 - sum(p_k**2)`. A candidate split minimizes
`n_left * G_left + n_right * G_right`. Sorted feature values and cumulative
class counts evaluate every distinct admissible boundary. A split must improve
the parent objective, satisfy the minimum leaf size, and respect maximum depth.
Leaves return empirical class proportions; predictions choose the largest.

The implementation defaults to depth 4 and minimum leaf size 1. These are API
defaults, not selected FORCE hyperparameters. Feature/threshold ties choose the
first feature and lowest threshold; class ties choose the first sorted label.
Constant features, pure nodes, and nodes with no improving split remain leaves.
Only Gini splitting is implemented; entropy and post-pruning are outside scope.

## Nearest neighbors

The estimator computes Euclidean distance directly and sorts neighbors stably.
Uniform voting counts class membership among k neighbors. Distance voting uses
inverse distances; when exact matches exist, only those matches vote. Dividing
all inverse-distance weights by a common factor preserves vote proportions and
avoids overflow near zero. Exact-distance ties retain training-row order.

Query batching limits the distance workspace to approximately
`batch_size * training_rows`; it does not approximate neighbors or change results.
Search still requires work proportional to query rows times training rows, plus
sorting. Field comparisons therefore need bounded, documented development
samples. Scaling must be fitted only on training data because predictor units
otherwise dominate Euclidean distance.

## API and failure behavior

Both estimators expose `fit`, `predict`, `predict_proba`, `classes_` and
`n_features_in_`, support cloning, and reject prediction before fitting.
KNN also exposes `kneighbors`, returning distances and training indices.
Inputs must be complete finite numeric feature matrices with discrete labels.
Prediction width must match fitting width. Invalid controls raise `ValueError`;
a failed refit clears earlier fitted state. Single-class training is supported.
Probability columns follow sorted original labels. Vote/leaf proportions are
not calibrated confidence estimates.

Registry names are `gini_tree_classifier` and `knn_classifier`.

## Course references

Core mechanics follow Randy Davila's course source files:

- Lecture 13, `src/rice_dsm/ml/neighbors.py`: Euclidean neighbors, stable ordering,
  uniform/distance votes and exact-match handling.
- Lecture 14, `src/rice_dsm/ml/trees.py`: Gini splits, cumulative class counts,
  recursive regions and empirical leaf probabilities.

Reference repository: https://github.com/RandyRDavila/Data-Science-Machine-Learning-Fall-2026

Inspected snapshot: `b697d54af35e43f9d5032d01d77fbc291d947aeb`.
This implementation adds bounded query batches and stable extreme-distance
handling; it is narrower than the course tree's entropy/pruning options.
Scikit-learn supplies estimator interfaces and input validation, while the
actual splitting, distance search and voting are implemented here. Its tree and
neighbor estimators appear only as independent test references.

## Verification and limitations

Tests cover hand-calculated impurity/votes, trusted-estimator agreement,
stopping rules, constant/adjacent values, exact-match and class ties, batching,
owned training arrays, single-class fitting, invalid controls, nonfinite data,
feature width, cloning, unfitted use and failed refits. Numerical range errors
in distance computation are explicit rather than silently returning invalid
probabilities. No field accuracy claim follows from these correctness tests.

Next: implement the neural network, then construct the joint development-only
classification notebook with mathematical explanations, metrics and limitations.
