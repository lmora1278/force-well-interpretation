"""Manual backpropagation following Davila Lecture 12, notebook 01 and neural.py.

Uses the notebook's binary sigmoid/cross-entropy output contract and ReLU
extension, with a single hidden layer and full-batch gradient descent.
"""

from __future__ import annotations

from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

FloatArray = NDArray[np.float64]


def _sigmoid(z: FloatArray) -> FloatArray:
    result = np.empty_like(z)
    positive = z >= 0
    result[positive] = 1 / (1 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1 + exp_z)
    return result


def _loss_gradients(
    X: FloatArray,
    y: FloatArray,
    w1: FloatArray,
    b1: FloatArray,
    w2: FloatArray,
    b2: FloatArray,
) -> tuple[float, tuple[FloatArray, FloatArray, FloatArray, FloatArray]]:
    """Return mean BCE and all gradients at the same parameter state."""
    z1 = X @ w1 + b1
    hidden = np.maximum(z1, 0)
    logits = hidden @ w2 + b2
    loss = float(np.mean(np.logaddexp(0, logits) - y * logits))
    delta2 = (_sigmoid(logits) - y) / len(y)
    grad_w2 = hidden.T @ delta2
    grad_b2 = delta2.sum(axis=0)
    delta1 = (delta2 @ w2.T) * (z1 > 0)
    return loss, (X.T @ delta1, delta1.sum(axis=0), grad_w2, grad_b2)


class BinaryMLPClassifier(ClassifierMixin, BaseEstimator):
    """Fit one ReLU hidden layer and a binary sigmoid output explicitly.

    Parameters
    ----------
    hidden_units : int, default=8
        Positive hidden-layer width.
    learning_rate : float, default=0.05
        Positive full-batch gradient-descent step size.
    max_iter : int, default=2000
        Maximum number of simultaneous parameter updates.
    tolerance : float, default=1e-7
        Stop when absolute training-loss change is at most this value.
        Zero disables early stopping. This is not validation-based stopping.
    random_state : int, default=577
        Nonnegative seed; each fit starts from the same initialization.

    Attributes
    ----------
    coefs_ : list of ndarrays
        Input-to-hidden (d, h) and hidden-to-output (h, 1) weights.
    intercepts_ : list of ndarrays
        Hidden (h,) and output (1,) biases.
    classes_ : ndarray of shape (2,)
        Sorted original labels. The second is the positive class.
    n_features_in_ : int
        Fitted input width.
    loss_history_ : list of float
        Mean binary cross-entropy before fitting and after each update.
    n_iter_ : int
        Number of completed updates.
    converged_ : bool
        Whether the training-loss tolerance criterion was reached.

    Notes
    -----
    Fit scaling on training observations externally. Hidden weights use He
    normal initialization; output weights use standard deviation 1/sqrt(h).
    Biases start at zero. ReLU's derivative at zero is defined as zero.
    No framework, autodifferentiation, class weighting, dropout or regularizer
    is used. Nonconvex optimization can stall or overfit; loss convergence is
    not proof of a global optimum, calibration or generalization.
    """

    def __init__(
        self,
        hidden_units: int = 8,
        learning_rate: float = 0.05,
        max_iter: int = 2000,
        tolerance: float = 1e-7,
        random_state: int = 577,
    ) -> None:
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit from a fresh seeded initialization using exactly two classes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Complete finite numeric features.
        y : array-like of shape (n_samples,)
            Discrete labels containing exactly two distinct values.

        Returns
        -------
        self
            Fitted classifier.

        Raises
        ------
        ValueError
            For invalid controls, data, labels or nonfinite optimization.
            Failed fitting clears any earlier fitted state.
        """
        for attr in (
            "coefs_",
            "intercepts_",
            "classes_",
            "n_features_in_",
            "loss_history_",
            "n_iter_",
            "converged_",
        ):
            self.__dict__.pop(attr, None)
        for name, minimum in (
            ("hidden_units", 1),
            ("max_iter", 1),
            ("random_state", 0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer at least {minimum}")
        for name in ("learning_rate", "tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0:
            raise ValueError("learning_rate must be positive")
        X, y = check_X_y(X, y, dtype=float)
        check_classification_targets(y)
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Exactly two classes are required")
        target = encoded.astype(float).reshape(-1, 1)
        rng = np.random.default_rng(self.random_state)
        params = [
            rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], self.hidden_units)),
            np.zeros(self.hidden_units),
            rng.normal(0, np.sqrt(1 / self.hidden_units), (self.hidden_units, 1)),
            np.zeros(1),
        ]
        converged = False
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                loss, gradients = _loss_gradients(X, target, *params)
                history = [loss]
                for _iteration in range(1, self.max_iter + 1):
                    params = [
                        p - self.learning_rate * g
                        for p, g in zip(params, gradients, strict=True)
                    ]
                    loss, gradients = _loss_gradients(X, target, *params)
                    if not np.isfinite(loss) or any(
                        not np.isfinite(g).all() for g in gradients
                    ):
                        raise FloatingPointError("Nonfinite loss or gradient")
                    history.append(loss)
                    if self.tolerance > 0 and abs(history[-2] - loss) <= self.tolerance:
                        converged = True
                        break
        except FloatingPointError as error:
            raise ValueError(
                "Nonfinite optimization; scale inputs or reduce learning_rate"
            ) from error
        self.coefs_, self.intercepts_ = [params[0], params[2]], [params[1], params[3]]
        self.classes_, self.n_features_in_ = classes, X.shape[1]
        self.loss_history_, self.n_iter_, self.converged_ = (
            history,
            len(history) - 1,
            converged,
        )
        return self

    def decision_function(self, X: ArrayLike) -> FloatArray:
        """Return output logits for the second sorted class.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite features with the fitted width.

        Returns
        -------
        ndarray of shape (n_queries,)
            Unbounded binary decision scores.
        """
        check_is_fitted(self, ["coefs_", "classes_"])
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from fitted data")
        try:
            with np.errstate(over="raise", invalid="raise"):
                hidden = np.maximum(X @ self.coefs_[0] + self.intercepts_[0], 0)
                logits = (hidden @ self.coefs_[1] + self.intercepts_[1]).ravel()
                if not np.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite logits")
        except FloatingPointError as error:
            raise ValueError("Features exceed stable prediction range") from error
        return logits

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Return two class probabilities in classes_ order.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite features.

        Returns
        -------
        ndarray of shape (n_queries, 2)
            Sigmoid probabilities; calibration is not guaranteed.
        """
        positive = _sigmoid(self.decision_function(X))
        return np.column_stack((1 - positive, positive))

    def predict(self, X: ArrayLike) -> NDArray:
        """Return labels, choosing the positive class at probability 0.5.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features)
            Complete finite features.

        Returns
        -------
        ndarray of shape (n_queries,)
            Original labels at the fixed 0.5 threshold.
        """
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0).astype(int)]
