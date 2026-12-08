"""Gini tree mechanics informed by Randy Davila's Lecture 14 trees.py.

Uses sorted class-count splits and empirical leaf probabilities. Unlike the
course's broader estimator, this bounded version omits entropy and post-pruning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


@dataclass
class ClassificationNode:
    """Store fitted class counts and a deterministic binary partition."""

    counts: NDArray[np.int64]
    impurity: float
    feature: int | None = None
    threshold: float | None = None
    left: ClassificationNode | None = None
    right: ClassificationNode | None = None


class GiniTreeClassifier(ClassifierMixin, BaseEstimator):
    """Grow a greedy axis-aligned tree by minimizing weighted Gini impurity.

    Parameters
    ----------
    max_depth : int, default=4
        Nonnegative depth limit; the root has depth zero.
    min_samples_leaf : int, default=1
        Positive minimum training count in both children of a split.

    Attributes
    ----------
    tree_ : ClassificationNode
        Root containing fitted counts, impurity and children.
    classes_ : ndarray
        Sorted original labels defining probability-column order.
    n_features_in_ : int
        Fitted feature width.
    depth_ : int
        Actual maximum tree depth.
    n_leaves_ : int
        Number of terminal regions.

    Notes
    -----
    Only strictly improving splits are accepted. Ties choose the first feature
    and lowest threshold. Equal class probabilities choose the first class.
    Single-class training is supported. No missing-value routing is learned.
    Sorting costs approximately O(depth * features * rows * log(rows)); class
    count workspace is O(rows * classes). No randomness or library tree is used.
    """

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 1) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Learn splits and leaf counts from labeled observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Complete finite numerical predictors.
        y : array-like of shape (n_samples,)
            Discrete numeric or string labels.

        Returns
        -------
        self
            Fitted classifier.

        Raises
        ------
        ValueError
            If controls, features or labels violate the contract.
        """
        for attr in ("tree_", "classes_", "n_features_in_", "depth_", "n_leaves_"):
            self.__dict__.pop(attr, None)
        for name, minimum in (("max_depth", 0), ("min_samples_leaf", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        X, y = check_X_y(X, y, dtype=float)
        check_classification_targets(y)
        classes, encoded = np.unique(y, return_inverse=True)
        n_classes = len(classes)

        def grow(
            ids: NDArray[np.int64], depth: int
        ) -> tuple[ClassificationNode, int, int]:
            counts = np.bincount(encoded[ids], minlength=n_classes)
            n = len(ids)
            impurity = float(1 - np.sum((counts / n) ** 2))
            node = ClassificationNode(counts, impurity)
            if (
                depth >= self.max_depth
                or n < 2 * self.min_samples_leaf
                or impurity <= 0
            ):
                return node, depth, 1
            best_loss, best = n * impurity, None
            for feature in range(X.shape[1]):
                ordered = ids[np.argsort(X[ids, feature], kind="stable")]
                values = X[ordered, feature]
                positions = np.arange(
                    self.min_samples_leaf, n - self.min_samples_leaf + 1
                )
                positions = positions[values[positions - 1] < values[positions]]
                if not len(positions):
                    continue
                indicators = np.zeros((n, n_classes), dtype=np.int64)
                indicators[np.arange(n), encoded[ordered]] = 1
                left = np.cumsum(indicators, axis=0)[positions - 1]
                right = counts - left
                losses = n - np.sum(left.astype(float) ** 2, axis=1) / positions
                losses -= np.sum(right.astype(float) ** 2, axis=1) / (n - positions)
                index = int(np.argmin(losses))
                if losses[index] < best_loss - 1e-12:
                    cut = int(positions[index])
                    low, high = values[cut - 1], values[cut]
                    threshold = low / 2 + high / 2
                    if not low <= threshold < high:
                        threshold = low
                    best_loss = float(losses[index])
                    best = feature, float(threshold), ordered[:cut], ordered[cut:]
            if best is None:
                return node, depth, 1
            node.feature, node.threshold, left_ids, right_ids = best
            node.left, left_depth, left_leaves = grow(left_ids, depth + 1)
            node.right, right_depth, right_leaves = grow(right_ids, depth + 1)
            return node, max(left_depth, right_depth), left_leaves + right_leaves

        tree, depth, leaves = grow(np.arange(len(y)), 0)
        self.tree_, self.depth_, self.n_leaves_ = tree, depth, leaves
        self.classes_, self.n_features_in_ = classes, X.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return empirical leaf proportions, not calibrated confidence.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Finite predictors with fitted feature width.

        Returns
        -------
        ndarray of shape (n_queries, n_classes)
            Probabilities in classes_ order, with each row summing to one.
        """
        check_is_fitted(self, ["tree_", "classes_"])
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from fitted data")
        result = np.empty((len(X), len(self.classes_)))

        def visit(node: ClassificationNode, ids: NDArray[np.int64]) -> None:
            if not len(ids):
                return
            if node.feature is None:
                result[ids] = node.counts / node.counts.sum()
                return
            mask = X[ids, node.feature] <= node.threshold
            visit(node.left, ids[mask])
            visit(node.right, ids[~mask])

        visit(self.tree_, np.arange(len(X)))
        return result

    def predict(self, X: ArrayLike) -> NDArray:
        """Return original labels using deterministic majority ties.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite predictors.

        Returns
        -------
        ndarray of shape (n_queries,)
            Predicted original labels.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
