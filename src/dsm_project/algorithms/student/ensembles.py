"""Bootstrap averaging and residual boosting following Davila Lecture 15.

Both ensembles use the project's custom squared-error trees. The course forest
classifies; this implementation adapts its bootstrap/random-subspace mechanics
to regression. Row-level out-of-bag scores are omitted for correlated well data.
"""

from __future__ import annotations

from collections.abc import Iterator
from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from dsm_project.algorithms.student.regression_tree import SquaredErrorTreeRegressor


def _positive_integer(value: int, name: str, minimum: int = 1) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer at least {minimum}")


def _features(model: BaseEstimator, X: ArrayLike) -> NDArray[np.float64]:
    check_is_fitted(model, ["estimators_", "n_features_in_"])
    matrix = check_array(X, dtype=float)
    if matrix.shape[1] != model.n_features_in_:
        raise ValueError("Feature count differs from fitted data")
    return matrix


class BootstrapForestRegressor(RegressorMixin, BaseEstimator):
    """Average custom trees trained on bootstrap rows and random node features.

    Parameters
    ----------
    n_estimators : int, default=30
        Positive number of trees.
    max_depth : int, default=5
        Nonnegative maximum depth per tree.
    min_samples_leaf : int, default=20
        Minimum bootstrap observations in a leaf, including repeated draws.
    max_features : int or None, default=None
        Features drawn without replacement at each splittable node. None uses
        max(1, floor(sqrt(d))). No search outside the drawn subset is made.
    random_state : int, default=577
        Nonnegative seed for bootstrap draws and per-tree feature sampling.

    Attributes
    ----------
    estimators_ : list
        Fitted custom regression trees.
    bootstrap_indices_ : list of ndarrays
        Training row positions drawn for each tree, with replacement.
    n_features_in_ : int
        Fitted feature width.
    max_features_ : int
        Resolved node feature count.

    Notes
    -----
    Each fit restarts the seed. All trees predict every query; their arithmetic
    mean is returned. Forest predictions cannot exceed the training target
    range. Bootstrap rows are an algorithmic device, not independent wells;
    use whole-well validation rather than interpreting row OOB scores as such.
    """

    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int = 5,
        min_samples_leaf: int = 20,
        max_features: int | None = None,
        random_state: int = 577,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit bootstrap members from complete numeric training observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite features.
        y : array-like of shape (n_samples,)
            Finite continuous targets.

        Returns
        -------
        self
            Fitted estimator. Invalid data or controls raise ValueError and
            clear earlier fitted state.
        """
        for name in (
            "estimators_",
            "bootstrap_indices_",
            "n_features_in_",
            "max_features_",
        ):
            self.__dict__.pop(name, None)
        for name in ("n_estimators", "min_samples_leaf"):
            _positive_integer(getattr(self, name), name)
        _positive_integer(self.max_depth, "max_depth", 0)
        _positive_integer(self.random_state, "random_state", 0)
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        count = (
            max(1, int(np.sqrt(X.shape[1])))
            if self.max_features is None
            else self.max_features
        )
        _positive_integer(count, "max_features")
        if count > X.shape[1]:
            raise ValueError("max_features cannot exceed input width")
        rng = np.random.default_rng(self.random_state)
        estimators, samples = [], []
        for _ in range(self.n_estimators):
            sample = rng.integers(0, len(y), size=len(y))
            tree = SquaredErrorTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=count,
                random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
            )
            tree.fit(X[sample], y[sample])
            estimators.append(tree)
            samples.append(sample)
        self.estimators_, self.bootstrap_indices_ = estimators, samples
        self.n_features_in_, self.max_features_ = X.shape[1], count
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Average member predictions.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Finite predictors with fitted width.

        Returns
        -------
        ndarray of shape (n_queries,)
            Arithmetic mean of tree outputs.
        """
        matrix = _features(self, X)
        # Divide before summing to reduce overflow risk for large target offsets.
        result = np.zeros(len(matrix))
        for tree in self.estimators_:
            result += tree.predict(matrix) / len(self.estimators_)
        return result


class ResidualBoostingRegressor(RegressorMixin, BaseEstimator):
    """Add shallow residual trees using squared-error gradient boosting.

    Parameters
    ----------
    n_estimators : int, default=50
        Positive number of sequential stages.
    learning_rate : float, default=0.1
        Shrinkage in (0, 1].
    max_depth : int, default=2
        Nonnegative member tree depth.
    min_samples_leaf : int, default=20
        Minimum observations in each member leaf.

    Attributes
    ----------
    estimators_ : list
        Custom trees fitted to successive residuals.
    initial_prediction_ : float
        Mean training target, before any trees.
    training_loss_ : list of float
        Full mean squared error initially and after each stage.
    n_features_in_ : int
        Fitted feature width.
    learning_rate_ : float
        Shrinkage used at fit time and retained for prediction.

    Notes
    -----
    F0 = mean(y); rm = y - F(m-1); Fm = F(m-1) + eta * tree_m(X).
    Residuals are the negative gradient of half squared error. Leaf means
    supply the squared-error optimal corrections. No subsampling or early
    stopping is used; this estimator is deterministic and may overfit.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 2,
        min_samples_leaf: int = 20,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit each member to residuals from earlier stages only.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Complete finite features.
        y : array-like of shape (n_samples,)
            Finite continuous targets.

        Returns
        -------
        self
            Fitted estimator. Invalid fitting clears earlier fitted state.
        """
        for name in (
            "estimators_",
            "n_features_in_",
            "initial_prediction_",
            "training_loss_",
            "learning_rate_",
        ):
            self.__dict__.pop(name, None)
        for name in ("n_estimators", "min_samples_leaf"):
            _positive_integer(getattr(self, name), name)
        _positive_integer(self.max_depth, "max_depth", 0)
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not np.isfinite(self.learning_rate)
            or not 0 < self.learning_rate <= 1
        ):
            raise ValueError("learning_rate must lie in (0, 1]")
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        estimators = []
        try:
            with np.errstate(over="raise", invalid="raise"):
                initial = float(y.mean())
                running = np.full(len(y), initial)
                loss = [float(np.mean((y - running) ** 2))]
                for _ in range(self.n_estimators):
                    tree = SquaredErrorTreeRegressor(
                        self.max_depth, self.min_samples_leaf
                    ).fit(X, y - running)
                    running += self.learning_rate * tree.predict(X)
                    loss.append(float(np.mean((y - running) ** 2)))
                    estimators.append(tree)
        except FloatingPointError as error:
            raise ValueError("Targets exceed stable squared-error range") from error
        self.estimators_, self.training_loss_ = estimators, loss
        self.initial_prediction_, self.learning_rate_ = initial, self.learning_rate
        self.n_features_in_ = X.shape[1]
        return self

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        """Yield independent predictions after each fitted stage.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite predictors.

        Yields
        ------
        ndarray of shape (n_queries,)
            Predictions after one more stage; no initial-only output.
        """
        matrix = _features(self, X)
        prediction = np.full(len(matrix), self.initial_prediction_)
        for tree in self.estimators_:
            prediction += self.learning_rate_ * tree.predict(matrix)
            yield prediction.copy()

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the complete additive prediction.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite predictors.

        Returns
        -------
        ndarray of shape (n_queries,)
            Initial mean plus all shrunk corrections.
        """
        for stage_prediction in self.staged_predict(X):
            prediction = stage_prediction
        return prediction
