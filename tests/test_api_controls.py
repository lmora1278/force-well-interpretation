"""Older estimator controls reject nonnumeric values with useful exceptions."""

import pytest
from sklearn.exceptions import NotFittedError

from dsm_project.algorithms.student.linear_regression import LectureLinearRegressor
from dsm_project.algorithms.student.logistic_regression import BatchLogisticClassifier


@pytest.mark.parametrize("kind", [LectureLinearRegressor, BatchLogisticClassifier])
@pytest.mark.parametrize("control", ["learning_rate", "tolerance"])
@pytest.mark.parametrize("invalid", ["invalid", None, True])
def test_invalid_controls_clear_previous_fit(kind, control, invalid):
    model = kind(max_iterations=1).fit([[0], [1]], [0, 1])
    model.set_params(**{control: invalid})
    with pytest.raises(ValueError, match=control):
        model.fit([[0], [1]], [0, 1])
    with pytest.raises(NotFittedError):
        model.predict([[0]])


@pytest.mark.parametrize("invalid", ["invalid", None, True])
def test_logistic_threshold_rejects_invalid_controls(invalid):
    model = BatchLogisticClassifier(max_iterations=1).fit([[0], [1]], [0, 1])
    model.set_params(threshold=invalid)
    with pytest.raises(ValueError, match="threshold"):
        model.predict([[0]])
