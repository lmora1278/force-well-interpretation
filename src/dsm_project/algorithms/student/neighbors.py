"""Exact neighbor voting following Randy Davila's Lecture 13 neighbors.py.

Implements Euclidean search and voting directly; adds bounded query batches.
"""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class KNNClassifier(ClassifierMixin, BaseEstimator):
    """Classify using exact Euclidean neighbors and explicit weighted votes.

    Parameters
    ----------
    n_neighbors : int, default=5
        Positive neighbor count, at most the training sample size.
    weights : {'uniform', 'distance'}, default='uniform'
        Uniform or inverse-distance votes. Exact matches alone vote when present.
    batch_size : int, default=128
        Maximum queries processed together; bounds distance workspace.

    Attributes
    ----------
    features_ : ndarray
        Owned copy of training predictors.
    targets_ : ndarray
        Owned copy of training labels.
    classes_ : ndarray
        Sorted labels defining probability-column order.
    n_features_in_ : int
        Training feature width.

    Notes
    -----
    Standardize features using training data before applying this estimator.
    Equal distances retain training-row order; vote ties choose the first class.
    Single-class training is supported. Search costs O(queries * rows * features)
    plus O(queries * rows * log(rows)) sorting, with O(batch_size * rows) distance
    workspace. Changing batch_size does not change results. No neighbor library
    or random sampling is used; large field evaluations need bounded samples.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
        batch_size: int = 128,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.batch_size = batch_size

    def _validate_controls(self) -> None:
        for name in ("n_neighbors", "batch_size"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be uniform or distance")

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Store validated training rows without learning from future queries.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric features, normally standardized externally.
        y : array-like of shape (n_samples,)
            Discrete numeric or string labels.

        Returns
        -------
        self
            Fitted estimator owning independent copies of training arrays.

        Raises
        ------
        ValueError
            If controls, input shapes, labels or neighbor count are invalid.
        """
        for attr in ("features_", "targets_", "classes_", "n_features_in_"):
            self.__dict__.pop(attr, None)
        self._validate_controls()
        X, y = check_X_y(X, y, dtype=float)
        check_classification_targets(y)
        if self.n_neighbors > len(X):
            raise ValueError("n_neighbors cannot exceed training rows")
        self.features_, self.targets_ = X.copy(), y.copy()
        self.classes_, self.n_features_in_ = np.unique(y), X.shape[1]
        return self

    def kneighbors(self, X: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Find sorted Euclidean distances and training indices.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Finite queries of the fitted width.

        Returns
        -------
        distances, indices : tuple of ndarrays
            Each has shape (n_queries, n_neighbors); distance ties preserve
            original training-row order.
        """
        check_is_fitted(self, ["features_", "targets_", "classes_"])
        self._validate_controls()
        if self.n_neighbors > len(self.features_):
            raise ValueError("n_neighbors cannot exceed training rows")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from fitted data")
        selected = np.empty((len(X), self.n_neighbors), dtype=np.int64)
        distances = np.empty(selected.shape)
        for start in range(0, len(X), self.batch_size):
            query = X[start : start + self.batch_size]
            # hypot avoids squaring overflow and a query x reference x feature cube.
            pairwise = np.zeros((len(query), len(self.features_)))
            with np.errstate(over="raise", invalid="raise"):
                try:
                    for feature in range(self.n_features_in_):
                        delta = (
                            query[:, feature, None] - self.features_[None, :, feature]
                        )
                        pairwise = np.hypot(pairwise, delta)
                except FloatingPointError as error:
                    raise ValueError("Features exceed stable distance range") from error
            order = np.argsort(pairwise, axis=1, kind="stable")[:, : self.n_neighbors]
            selected[start : start + len(query)] = order
            distances[start : start + len(query)] = np.take_along_axis(
                pairwise, order, axis=1
            )
        return distances, selected

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return normalized class vote mass.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite queries.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            Vote proportions in classes_ order, not calibrated probabilities.
        """
        distances, ids = self.kneighbors(X)
        mass = np.ones(distances.shape)
        if self.weights == "distance":
            exact = distances == 0
            has_exact = exact.any(axis=1)
            mass[has_exact] = exact[has_exact]
            nonzero = distances[~has_exact]
            # Scaling all inverse distances by their minimum preserves votes
            # while avoiding overflow for extremely close nonidentical points.
            mass[~has_exact] = nonzero.min(axis=1, keepdims=True) / nonzero
        labels = self.targets_[ids]
        votes = np.column_stack(
            [np.sum(mass * (labels == label), axis=1) for label in self.classes_]
        )
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return original labels using deterministic vote ties.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite queries.

        Returns
        -------
        ndarray of shape (n_queries,)
            Predicted original labels.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
