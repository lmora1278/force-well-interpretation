"""Independent gradient and prediction checks for manual backpropagation."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.neural_network import MLPClassifier

from dsm_project.algorithms.student.neural_network import (
    BinaryMLPClassifier,
    _loss_gradients,
    _sigmoid,
)


def test_every_parameter_gradient_against_central_difference():
    x = np.array([[0.2, -0.4], [0.8, 0.3], [-0.2, 0.5]])
    y = np.array([[0.0], [1.0], [1.0]])
    params = [
        np.array([[0.3, -0.4], [0.2, 0.7]]),
        np.array([0.5, -0.1]),
        np.array([[0.6], [-0.2]]),
        np.array([0.1]),
    ]
    _, gradients = _loss_gradients(x, y, *params)
    for parameter, gradient in zip(params, gradients, strict=True):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + 1e-6
            plus = _loss_gradients(x, y, *params)[0]
            parameter[index] = original - 1e-6
            minus = _loss_gradients(x, y, *params)[0]
            parameter[index] = original
            assert gradient[index] == pytest.approx((plus - minus) / 2e-6, abs=1e-8)


def test_one_update_uses_same_preupdate_weights_for_all_gradients():
    x = np.array([[0.2, 0.4], [-0.3, 0.7]])
    y = np.array([0, 1])
    rng = np.random.default_rng(577)
    params = [
        rng.normal(0, 1, (2, 3)),
        np.zeros(3),
        rng.normal(0, np.sqrt(1 / 3), (3, 1)),
        np.zeros(1),
    ]
    initial, gradients = _loss_gradients(x, y[:, None], *params)
    expected = [p - 0.05 * g for p, g in zip(params, gradients, strict=True)]
    model = BinaryMLPClassifier(hidden_units=3, max_iter=1).fit(x, y)
    for actual, wanted in zip(
        [model.coefs_[0], model.intercepts_[0], model.coefs_[1], model.intercepts_[1]],
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(actual, wanted)
    assert model.loss_history_[0] == initial
    assert len(model.loss_history_) == 2 and model.n_iter_ == 1


def test_nonlinear_xor_learning_and_seeded_refit():
    x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    y = np.array(["other", "sand", "sand", "other"])
    model = BinaryMLPClassifier(max_iter=1500, tolerance=0).fit(x, y)
    np.testing.assert_array_equal(model.predict(x), y)
    assert model.loss_history_[-1] < model.loss_history_[0] * 0.2
    before = model.predict_proba(x)
    model.fit(x, y)
    np.testing.assert_array_equal(model.predict_proba(x), before)
    assert clone(model).get_params() == model.get_params()


def test_trusted_forward_pass_with_identical_weights():
    x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    y = np.array([0, 1, 1, 0])
    ours = BinaryMLPClassifier(hidden_units=3, max_iter=10).fit(x, y)
    reference = MLPClassifier(
        hidden_layer_sizes=(3,),
        activation="relu",
        solver="lbfgs",
        random_state=577,
        max_iter=1000,
    ).fit(x, y)
    # Transfer our parameters: compare inference mathematics, not optimizer paths.
    reference.coefs_ = [w.copy() for w in ours.coefs_]
    reference.intercepts_ = [b.copy() for b in ours.intercepts_]
    query = np.array([[0.4, -0.2], [2.1, 0.7]])
    np.testing.assert_allclose(
        ours.predict_proba(query), reference.predict_proba(query)
    )


def test_stable_sigmoid_and_extreme_logit_loss():
    np.testing.assert_allclose(_sigmoid(np.array([-1000.0, 0, 1000])), [0, 0.5, 1])
    loss, gradients = _loss_gradients(
        np.array([[1.0], [-1.0]]),
        np.array([[0.0], [1.0]]),
        np.array([[1.0]]),
        np.zeros(1),
        np.array([[1000.0]]),
        np.zeros(1),
    )
    assert np.isfinite(loss)
    assert all(np.isfinite(g).all() for g in gradients)


def test_fitted_state_shapes_failures_and_convergence():
    model = BinaryMLPClassifier(tolerance=10, max_iter=5)
    for method in (model.predict, model.predict_proba, model.decision_function):
        with pytest.raises(NotFittedError):
            method([[0]])
    model.fit([[0], [1]], [0, 1])
    assert model.converged_ and model.n_iter_ == 1
    assert model.predict([[0]]).shape == (1,)
    np.testing.assert_allclose(model.predict_proba([[0], [1]]).sum(axis=1), 1)
    for bad in ([[1, 2]], [[np.nan]], [[np.inf]]):
        with pytest.raises(ValueError):
            model.predict(bad)
    with pytest.raises(ValueError):
        model.fit([[0], [1]], [1, 1])
    with pytest.raises(NotFittedError):
        model.predict([[0]])


@pytest.mark.parametrize(
    "options",
    [
        {"hidden_units": 0},
        {"hidden_units": True},
        {"max_iter": 0},
        {"max_iter": 2.5},
        {"learning_rate": 0},
        {"learning_rate": np.inf},
        {"tolerance": -1},
        {"tolerance": np.nan},
        {"random_state": -1},
    ],
)
def test_invalid_controls(options):
    with pytest.raises(ValueError):
        BinaryMLPClassifier(**options).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize("labels", [[0, 1, 2], [0.1, 0.2, 0.3], [0, 1]])
def test_invalid_targets(labels):
    with pytest.raises(ValueError):
        BinaryMLPClassifier().fit([[0], [1], [2]], labels)
