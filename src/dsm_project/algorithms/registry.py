"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.classification_tree import GiniTreeClassifier
from dsm_project.algorithms.student.ensembles import (
    BootstrapForestRegressor,
    ResidualBoostingRegressor,
)
from dsm_project.algorithms.student.linear_regression import LectureLinearRegressor
from dsm_project.algorithms.student.logistic_regression import BatchLogisticClassifier
from dsm_project.algorithms.student.neighbors import KNNClassifier
from dsm_project.algorithms.student.neural_network import BinaryMLPClassifier
from dsm_project.algorithms.student.regression_tree import SquaredErrorTreeRegressor
from dsm_project.algorithms.student.unsupervised import (
    CenteredPCA,
    DensityDBSCAN,
    LloydKMeans,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "batch_logistic_regression": BatchLogisticClassifier,
    "binary_mlp": BinaryMLPClassifier,
    "bootstrap_forest": BootstrapForestRegressor,
    "residual_boosting": ResidualBoostingRegressor,
    "centered_pca": CenteredPCA,
    "lloyd_kmeans": LloydKMeans,
    "density_dbscan": DensityDBSCAN,
    "gini_tree_classifier": GiniTreeClassifier,
    "knn_classifier": KNNClassifier,
    "lecture_linear_regression": LectureLinearRegressor,
    "squared_error_tree": SquaredErrorTreeRegressor,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
