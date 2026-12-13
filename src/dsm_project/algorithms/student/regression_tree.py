"""Greedy squared-error tree following Lecture 14, regression-trees notebook.

Uses the course's sorted-prefix SSE calculation and mean leaves. Depth and
minimum leaf size provide structural regularization; no post-pruning is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


@dataclass
class RegressionNode:
    """Inspectable fitted region; counts refer only to training observations."""

    prediction: float
    n_samples: int
    sse: float
    feature: int | None = None
    threshold: float | None = None
    left: RegressionNode | None = None
    right: RegressionNode | None = None


class SquaredErrorTreeRegressor(RegressorMixin, BaseEstimator):
    """Deterministic CART-style regression with finite, complete numeric inputs.

    Ties retain the first feature and lowest threshold encountered. Root depth
    is zero. A split must strictly reduce SSE. Predictions cannot extrapolate
    outside the training target range. This is a single tree, not an ensemble.
    max_features=None retains all-feature deterministic behavior. An integer
    draws that many features at each splittable node using random_state; only
    those features are considered, even if none offers an improving split.

    Parameters
    ----------
    max_depth : int, default=3
        Maximum depth, with root depth zero.
    min_samples_leaf : int, default=50
        Minimum observations on both sides of a split.
    max_features : int or None, default=None
        Candidate features per node; None considers all features.
    random_state : int, default=577
        Nonnegative seed used when features are subsampled.

    Attributes
    ----------
    tree_ : RegressionNode
        Fitted root with inspectable children and region statistics.
    n_features_in_ : int
        Fitted feature count.
    depth_ : int
        Maximum realized depth.
    n_leaves_ : int
        Number of fitted terminal regions.
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 50,
        max_features: int | None = None,
        random_state: int = 577,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit finite complete observations using greedy squared-error splits.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Complete finite numeric features.
        y : array-like of shape (n_samples,)
            Finite numeric response values.

        Returns
        -------
        self
            Fitted estimator; learned state uses trailing-underscore attributes.

        Raises
        ------
        ValueError
            If inputs or controls are invalid.
        """
        for attr in ("tree_", "n_features_in_", "depth_", "n_leaves_"):
            self.__dict__.pop(attr, None)
        for name, minimum in (("max_depth", 0), ("min_samples_leaf", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        for name in ("tree_", "n_features_in_", "depth_", "n_leaves_"):
            self.__dict__.pop(name, None)

        if (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, (int, np.integer))
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer")
        count = X.shape[1] if self.max_features is None else self.max_features
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or not 1 <= count <= X.shape[1]
        ):
            raise ValueError("max_features must be between 1 and input width")
        rng = np.random.default_rng(self.random_state)

        def grow(
            indices: NDArray[np.int64], depth: int
        ) -> tuple[RegressionNode, int, int]:
            targets = y[indices]
            mean = float(targets.mean())
            centered = targets - mean
            parent_sse = float(centered @ centered)
            if not np.isfinite(parent_sse):
                raise ValueError("Targets exceed stable squared-error range")
            node = RegressionNode(mean, len(indices), parent_sse)
            if depth >= self.max_depth or len(indices) < 2 * self.min_samples_leaf:
                return node, depth, 1
            best_loss, best = parent_sse, None
            # Centering preserves SSE while reducing cancellation for large offsets.
            features = (
                np.arange(X.shape[1])
                if count == X.shape[1]
                else np.sort(rng.choice(X.shape[1], count, replace=False))
            )
            for feature in features:
                order = np.argsort(X[indices, feature], kind="stable")
                values, ordered_y = X[indices[order], feature], centered[order]
                positions = np.arange(
                    self.min_samples_leaf, len(indices) - self.min_samples_leaf + 1
                )
                positions = positions[values[positions - 1] < values[positions]]
                if not len(positions):
                    continue
                sums, squares = np.cumsum(ordered_y), np.cumsum(ordered_y**2)
                left_sum, left_sq = sums[positions - 1], squares[positions - 1]
                right_sum, right_sq = sums[-1] - left_sum, squares[-1] - left_sq
                losses = np.maximum(left_sq - left_sum**2 / positions, 0)
                losses += np.maximum(
                    right_sq - right_sum**2 / (len(indices) - positions), 0
                )
                k = int(np.argmin(losses))
                loss = float(losses[k])
                if loss < best_loss - 1e-12:
                    position = positions[k]
                    low, high = values[position - 1], values[position]
                    threshold = low / 2 + high / 2
                    # Adjacent floating-point values may round their midpoint up.
                    if threshold >= high or threshold < low:
                        threshold = low
                    best_loss = loss
                    best = (
                        feature,
                        float(threshold),
                        indices[order[:position]],
                        indices[order[position:]],
                    )
            if best is None:
                return node, depth, 1
            node.feature, node.threshold, left_ids, right_ids = best
            node.left, left_depth, left_leaves = grow(left_ids, depth + 1)
            node.right, right_depth, right_leaves = grow(right_ids, depth + 1)
            return node, max(left_depth, right_depth), left_leaves + right_leaves

        self.tree_, self.depth_, self.n_leaves_ = grow(np.arange(len(y)), 0)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict using fitted region means.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Complete finite numeric features.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted response values.

        Raises
        ------
        ValueError
            If inputs or controls are invalid.
        NotFittedError
            If fitting has not completed successfully.
        """
        check_is_fitted(self, ["tree_", "n_features_in_"])
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from fitted data")
        predictions = np.empty(len(X))

        def visit(node: RegressionNode, indices: NDArray[np.int64]) -> None:
            if node.feature is None:
                predictions[indices] = node.prediction
                return
            left = X[indices, node.feature] <= node.threshold
            visit(node.left, indices[left])
            visit(node.right, indices[~left])

        visit(self.tree_, np.arange(len(X)))
        return predictions
