"""Explicit centered SVD, Lloyd updates and density-connected expansion."""

from __future__ import annotations

from collections import deque
from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


def _integer(value: int, name: str, minimum: int = 1) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer at least {minimum}")


def _clear(model: BaseEstimator) -> None:
    for name in list(vars(model)):
        if name.endswith("_"):
            delattr(model, name)


def _matrix(model: BaseEstimator, X: ArrayLike) -> NDArray[np.float64]:
    check_is_fitted(model, ["n_features_in_"])
    matrix = check_array(X, dtype=float)
    if matrix.shape[1] != model.n_features_in_:
        raise ValueError("Feature count differs from fitted data")
    return matrix


def _distances(X: NDArray, centers: NDArray) -> NDArray:
    """Compute Euclidean distances without squaring large feature differences."""
    distances = np.zeros((len(X), len(centers)))
    try:
        with np.errstate(over="raise", invalid="raise"):
            for j in range(X.shape[1]):
                distances = np.hypot(distances, X[:, j, None] - centers[None, :, j])
    except FloatingPointError as error:
        raise ValueError("Features exceed stable distance range") from error
    return distances


class CenteredPCA(TransformerMixin, BaseEstimator):
    """Center data and learn principal axes using NumPy's full thin SVD.

    Parameters
    ----------
    n_components : int, default=2
        Rank in [1, min(n_samples, n_features)]; at least two rows are required.

    Attributes
    ----------
    mean_ : ndarray
        Training feature means.
    components_ : ndarray
        Orthonormal axes, one per row; largest absolute loading is positive.
    explained_variance_ : ndarray
        Retained singular values squared divided by n_samples - 1.
    explained_variance_ratio_ : ndarray
        Fractions of total centered variance, zero for constant data.
    singular_values_ : ndarray
        Retained singular values.
    n_features_in_ : int
        Fitted feature width.

    Notes
    -----
    No whitening or feature scaling is implicit. Fit any scaler on training
    data separately. Repeated eigenvalues permit different valid bases.
    """

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Learn axes from finite X; optional y is ignored.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Complete numeric observations.
        y : ignored
            Pipeline compatibility argument.

        Returns
        -------
        self
            Fitted transformer; invalid input raises ValueError.
        """
        _clear(self)
        _integer(self.n_components, "n_components")
        X = check_array(X, dtype=float, ensure_min_samples=2)
        if self.n_components > min(X.shape):
            raise ValueError("n_components exceeds matrix rank bound")
        try:
            with np.errstate(over="raise", invalid="raise"):
                mean = X.mean(axis=0)
                _, singular, vt = np.linalg.svd(X - mean, full_matrices=False)
                variance = singular**2 / (len(X) - 1)
                total = variance.sum()
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError("Data exceed stable SVD range") from error
        axes = vt[: self.n_components].copy()
        signs = np.sign(axes[np.arange(len(axes)), np.argmax(np.abs(axes), axis=1)])
        axes *= np.where(signs == 0, 1, signs)[:, None]
        self.mean_, self.components_ = mean, axes
        self.singular_values_ = singular[: self.n_components]
        self.explained_variance_ = variance[: self.n_components]
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total
            if total > 0
            else np.zeros(self.n_components)
        )
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project observations using the fitted training mean and axes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric input with the fitted width.

        Returns
        -------
        ndarray of shape (n_samples, fitted_rank)
            Principal component scores.

        Raises
        ------
        NotFittedError
            If fit has not completed.
        ValueError
            If input is nonfinite or has incompatible dimensions.
        """
        return (_matrix(self, X) - self.mean_) @ self.components_.T

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct component scores in original feature coordinates.

        Parameters
        ----------
        X : array-like of shape (n_samples, fitted_rank)
            Finite numeric input with the fitted width.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Approximate observations including the fitted mean.

        Raises
        ------
        NotFittedError
            If fit has not completed.
        ValueError
            If input is nonfinite or has incompatible dimensions.
        """
        check_is_fitted(self, ["components_"])
        scores = check_array(X, dtype=float)
        if scores.shape[1] != len(self.components_):
            raise ValueError("Score width differs from fitted rank")
        return scores @ self.components_ + self.mean_


class LloydKMeans(ClusterMixin, BaseEstimator):
    """Alternate nearest-center assignments and mean updates with seeded restarts.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of centroids, at most the number of distinct training rows.
    n_init : int, default=5
        Independent random distinct-row initializations; lowest inertia wins.
    max_iter : int, default=100
        Maximum updates per initialization.
    tolerance : float, default=1e-6
        Nonnegative maximum centroid shift for stopping.
    random_state : int, default=577
        Nonnegative seed restarted on each fit.

    Attributes
    ----------
    cluster_centers_ : ndarray
        Selected fitted centroids.
    labels_ : ndarray
        Nearest-center training assignments; ties choose the lowest index.
    inertia_ : float
        Sum of squared distances to assigned centers.
    inertia_history_ : list
        Initial and post-update inertias for the selected run.
    n_iter_ : int
        Updates completed in the selected run.
    converged_ : bool
        Whether centroid shift met tolerance.
    n_features_in_ : int
        Fitted feature width.

    Notes
    -----
    Empty groups retain their preceding centroid. Consequently fewer than k
    occupied labels are possible; inspect occupancy. This is random-row
    initialization, not k-means++. Scaling is an external modeling decision.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        n_init: int = 5,
        max_iter: int = 100,
        tolerance: float = 1e-6,
        random_state: int = 577,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Learn groups from complete numeric observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite observations in the desired distance geometry.
        y : ignored
            Compatibility argument; labels do not influence fitting.

        Returns
        -------
        self
            Fitted estimator with training labels.

        Raises
        ------
        ValueError
            If input or hyperparameters are invalid.
        """
        _clear(self)
        for name in ("n_clusters", "n_init", "max_iter"):
            _integer(getattr(self, name), name)
        _integer(self.random_state, "random_state", 0)
        if (
            isinstance(self.tolerance, bool)
            or not isinstance(self.tolerance, Real)
            or not np.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError("tolerance must be finite and nonnegative")
        X = check_array(X, dtype=float)
        unique = np.unique(X, axis=0)
        if len(unique) < self.n_clusters:
            raise ValueError("n_clusters exceeds distinct training rows")
        rng, best = np.random.default_rng(self.random_state), None
        for _ in range(self.n_init):
            centers = unique[
                rng.choice(len(unique), self.n_clusters, replace=False)
            ].copy()
            history, converged = [], False
            for iteration in range(self.max_iter + 1):
                distances = _distances(X, centers)
                labels = distances.argmin(axis=1)
                with np.errstate(over="ignore"):
                    inertia = float(np.sum(distances[np.arange(len(X)), labels] ** 2))
                if not np.isfinite(inertia):
                    raise ValueError("Features exceed stable squared-distance range")
                history.append(inertia)
                if converged or iteration == self.max_iter:
                    break
                updated = centers.copy()
                for cluster in range(self.n_clusters):
                    if np.any(labels == cluster):
                        updated[cluster] = X[labels == cluster].mean(axis=0)
                shift = np.max(np.diag(_distances(centers, updated)))
                centers = updated
                converged = bool(shift <= self.tolerance)
            if best is None or inertia < best[0]:
                best = (
                    inertia,
                    centers.copy(),
                    labels.copy(),
                    history,
                    iteration,
                    converged,
                )
        (
            self.inertia_,
            self.cluster_centers_,
            self.labels_,
            self.inertia_history_,
            self.n_iter_,
            self.converged_,
        ) = best
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Assign queries to their closest fitted centroid.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite numeric input with the fitted width.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster indices; ties choose the lowest index.

        Raises
        ------
        NotFittedError
            If fit has not completed.
        ValueError
            If input is nonfinite or has incompatible dimensions.
        """
        return _distances(_matrix(self, X), self.cluster_centers_).argmin(axis=1)


class DensityDBSCAN(ClusterMixin, BaseEstimator):
    """Expand density-connected core neighborhoods without supplied labels.

    Parameters
    ----------
    eps : float, default=0.5
        Positive inclusive Euclidean neighborhood radius.
    min_samples : int, default=5
        Core threshold counting the point itself and duplicate observations.

    Attributes
    ----------
    labels_ : ndarray
        Training cluster IDs; -1 denotes noise.
    core_sample_indices_ : ndarray
        Row positions with at least min_samples neighbors.
    components_ : ndarray
        Owned copy of core observations, possibly empty.
    n_features_in_ : int
        Fitted feature width.

    Notes
    -----
    Brute-force neighborhood scans take O(n^2 d) time and O(n d + n) working
    memory. Use bounded samples. Border points shared by multiple components
    join the first encountered component; labels can depend on row order.
    No out-of-sample predict rule is invented. Scale externally before fitting.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Learn groups from complete numeric observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite observations in the desired distance geometry.
        y : ignored
            Compatibility argument; labels do not influence fitting.

        Returns
        -------
        self
            Fitted estimator with training labels.

        Raises
        ------
        ValueError
            If input or hyperparameters are invalid.
        """
        _clear(self)
        _integer(self.min_samples, "min_samples")
        if (
            isinstance(self.eps, bool)
            or not isinstance(self.eps, Real)
            or not np.isfinite(self.eps)
            or self.eps <= 0
        ):
            raise ValueError("eps must be finite and positive")
        X = check_array(X, dtype=float)

        def neighborhood(i: int) -> NDArray:
            return np.flatnonzero(_distances(X, X[i : i + 1])[:, 0] <= self.eps)

        core = np.array(
            [len(neighborhood(i)) >= self.min_samples for i in range(len(X))]
        )
        labels = np.full(len(X), -1, dtype=np.int64)
        cluster = 0
        for start in range(len(X)):
            if not core[start] or labels[start] != -1:
                continue
            labels[start] = cluster
            queue = deque([start])
            while queue:
                for neighbor in neighborhood(queue.popleft()):
                    if labels[neighbor] == -1:
                        labels[neighbor] = cluster
                        if core[neighbor]:
                            queue.append(int(neighbor))
            cluster += 1
        self.labels_, self.core_sample_indices_ = labels, np.flatnonzero(core)
        self.components_ = X[core].copy()
        self.n_features_in_ = X.shape[1]
        return self
