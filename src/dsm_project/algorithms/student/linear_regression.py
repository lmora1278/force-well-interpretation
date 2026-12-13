"""Affine regression following Lecture 10's full-MSE batch updates.

Reference: Randy Davila, Lecture 10, gradient-descent-from-functions-to-neuron.
"""

from __future__ import annotations

from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def mse_and_gradient(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    bias: float,
) -> tuple[float, NDArray[np.float64], float]:
    """Return full mean-squared error and analytic derivatives.

    Parameters
    ----------
    features : ndarray of shape (n_samples, n_features)
        Finite design, validated by the calling fit routine.
    targets : ndarray of shape (n_samples,)
        Finite response values.
    weights : ndarray of shape (n_features,)
        Current coefficients.
    bias : float
        Current intercept.

    Returns
    -------
    loss : float
        Mean squared error, without a one-half factor.
    weight_gradient : ndarray
        Coefficient derivative.
    bias_gradient : float
        Intercept derivative.
    """
    residual = features @ weights + bias - targets
    return (
        float(np.mean(residual**2)),
        2 * features.T @ residual / len(targets),
        float(2 * residual.mean()),
    )


class LectureLinearRegressor(RegressorMixin, BaseEstimator):
    """Fit y = Xw + b with zero initialization and full-batch gradient descent.

    Parameters
    ----------
    learning_rate : float
        Finite positive step size. Standardize inputs before fitting.
    max_iterations : int
        Maximum number of full-data parameter updates.
    tolerance : float
        Nonnegative stopping threshold for the joint gradient norm.

    Notes
    -----
    Cost is O(iterations * rows * features); history uses O(iterations) memory.
    Correlated inputs may converge slowly. A finite iteration budget can leave
    the solution short of least squares; inspect converged_ and gradient_norm_.
    """

    def __init__(
        self,
        learning_rate: float = 0.05,
        max_iterations: int = 5000,
        tolerance: float = 1e-7,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit validated finite observations and retain initial/final MSE history.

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
        for name in (
            "coef_",
            "intercept_",
            "n_features_in_",
            "loss_history_",
            "n_iter_",
            "converged_",
            "gradient_norm_",
        ):
            self.__dict__.pop(name, None)
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if (
            isinstance(self.max_iterations, bool)
            or not isinstance(self.max_iterations, int)
            or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer")
        if (
            isinstance(self.tolerance, bool)
            or not isinstance(self.tolerance, Real)
            or not np.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError("tolerance must be finite and nonnegative")
        weights, bias = np.zeros(X.shape[1]), 0.0
        history = []
        with np.errstate(over="raise", invalid="raise"):
            try:
                for step in range(self.max_iterations + 1):
                    loss, dw, db = mse_and_gradient(X, y, weights, bias)
                    norm = float(np.linalg.norm(np.r_[dw, db]))
                    if not np.isfinite(loss) or not np.isfinite(norm):
                        raise FloatingPointError
                    history.append(loss)
                    if norm <= self.tolerance or step == self.max_iterations:
                        break
                    weights -= self.learning_rate * dw
                    bias -= self.learning_rate * db
            except FloatingPointError as error:
                raise ValueError(
                    "Optimization diverged; scale inputs or reduce step"
                ) from error
        self.coef_, self.intercept_ = weights, bias
        self.n_features_in_ = X.shape[1]
        self.loss_history_ = np.asarray(history)
        self.n_iter_, self.gradient_norm_ = step, norm
        self.converged_ = norm <= self.tolerance
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Return sonic predictions when trained with a sonic response.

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
        check_is_fitted(self, "coef_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Prediction feature count differs from training")
        return X @ self.coef_ + self.intercept_
