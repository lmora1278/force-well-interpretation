# Custom estimator API

All estimators accept finite two-dimensional numeric X. Supervised fit also
accepts a one-dimensional response of matching length. Fit returns self and
stores learned state with trailing underscores. Invalid fits clear preceding
learned state; predictions before successful fitting raise NotFittedError.
Feature widths must match. Missing-value imputation and scaling are explicit
external decisions, not silently learned at inference time.

| Module | Estimators | Public outputs |
| --- | --- | --- |
| linear_regression | LectureLinearRegressor | predict: (n,) regression values |
| logistic_regression | BatchLogisticClassifier | decision_function: (n,), predict_proba: (n,2), predict: 0/1 |
| regression_tree | SquaredErrorTreeRegressor | predict: (n,), inspectable tree_ |
| classification_tree | GiniTreeClassifier | predict_proba: (n, number of classes), predict: original labels |
| neighbors | KNNClassifier | kneighbors: distances/indices, predict_proba, predict |
| neural_network | BinaryMLPClassifier | decision_function, two-class predict_proba and predict |
| ensembles | BootstrapForestRegressor, ResidualBoostingRegressor | predict: (n,); boosting staged_predict yields independent stage predictions |
| unsupervised | CenteredPCA | transform: (n,k), inverse_transform: (n,d) |
| unsupervised | LloydKMeans | labels_, cluster_centers_, predict: cluster IDs |
| unsupervised | DensityDBSCAN | labels_, core_sample_indices_; no out-of-sample predict |

Class and method docstrings specify controls, shapes and exceptions. Logistic
fit requires both 0/1 classes; the neural network requires exactly two classes.
Tree/KNN support their documented class labels. Predictions use classes_ order.
Scale linear, logistic, neural, neighbor and geometry methods on training data.
Seeded estimators reset their explicit random_state per fit. Inspect convergence
flags before interpreting a finite-budget iterative fit as an optimum.

Core computations are custom. Estimator mixins/validation and preprocessing
utilities do not replace gradients, tree splitting, voting, backpropagation,
bootstrap averaging, residual boosting, SVD projection or density expansion.
The separate template exemplar is retained for inherited smoke tests and does
not count as an additional required algorithm.
