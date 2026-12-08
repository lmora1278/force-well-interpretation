"""Mechanistic and trusted-reference tests for custom regression ensembles."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeRegressor

from dsm_project.algorithms.student.ensembles import (
    BootstrapForestRegressor,
    ResidualBoostingRegressor,
)
from dsm_project.algorithms.student.regression_tree import SquaredErrorTreeRegressor


def test_forest_bootstrap_average_and_reference_members():
    x = np.arange(40, dtype=float)[:, None]
    y = np.sin(x[:, 0] / 4)
    model = BootstrapForestRegressor(
        n_estimators=4, max_depth=3, min_samples_leaf=2, max_features=1
    ).fit(x, y)
    rng = np.random.default_rng(577)
    predictions = []
    for sample, tree in zip(model.bootstrap_indices_, model.estimators_, strict=True):
        expected = rng.integers(0, len(y), size=len(y))
        rng.integers(0, np.iinfo(np.int32).max)
        np.testing.assert_array_equal(sample, expected)
        assert len(np.unique(sample)) < len(y)
        reference = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2).fit(
            x[sample], y[sample]
        )
        np.testing.assert_allclose(tree.predict(x), reference.predict(x), atol=1e-12)
        predictions.append(reference.predict(x))
    np.testing.assert_allclose(model.predict(x), np.mean(predictions, axis=0))
    assert model.predict(x).min() >= y.min() and model.predict(x).max() <= y.max()


def test_node_feature_sampling_reproducible_and_not_a_fixed_tree_subspace():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(200, 4))
    y = x @ np.array([1, 2, 3, 4])

    def features(node):
        if node.feature is None:
            return []
        return [node.feature, *features(node.left), *features(node.right)]

    tree = SquaredErrorTreeRegressor(4, 2, max_features=1, random_state=577).fit(x, y)
    # One candidate per node, yet the whole tree uses more than one feature.
    assert len(set(features(tree.tree_))) > 1
    again = clone(tree).fit(x, y)
    np.testing.assert_array_equal(tree.predict(x), again.predict(x))
    all_features = SquaredErrorTreeRegressor(4, 2).fit(x, y)
    explicit = SquaredErrorTreeRegressor(4, 2, max_features=4, random_state=2).fit(x, y)
    np.testing.assert_array_equal(all_features.predict(x), explicit.predict(x))


def test_boosting_hand_update_and_staged_independence():
    x = np.arange(4)[:, None]
    y = np.array([0.0, 0.0, 4.0, 4.0])
    model = ResidualBoostingRegressor(2, 0.5, 1, 1).fit(x, y)
    stages = list(model.staged_predict(x))
    np.testing.assert_allclose(stages[0], [1, 1, 3, 3])
    np.testing.assert_allclose(stages[1], [0.5, 0.5, 3.5, 3.5])
    np.testing.assert_allclose(model.training_loss_, [4, 1, 0.25])
    stages[0][:] = 99
    np.testing.assert_allclose(model.predict(x), stages[1])
    model.set_params(learning_rate=0.9)
    np.testing.assert_allclose(model.predict(x), stages[1])


def test_boosting_matches_trusted_stagewise_regression():
    x = np.linspace(-2, 2, 71)[:, None]
    y = np.exp(x[:, 0]) + 0.2 * x[:, 0]
    ours = ResidualBoostingRegressor(8, 0.1, 2, 3).fit(x, y)
    reference = GradientBoostingRegressor(
        n_estimators=8,
        learning_rate=0.1,
        max_depth=2,
        min_samples_leaf=3,
        random_state=577,
    ).fit(x, y)
    np.testing.assert_allclose(ours.predict(x), reference.predict(x), atol=1e-10)
    assert np.all(np.diff(ours.training_loss_) <= 1e-12)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BootstrapForestRegressor(3, min_samples_leaf=1),
        lambda: ResidualBoostingRegressor(3, min_samples_leaf=1),
    ],
)
def test_shared_contract_constant_targets_and_failed_refit(factory):
    model = factory()
    with pytest.raises(NotFittedError):
        model.predict([[0]])
    x = np.arange(12)[:, None]
    model.fit(x, np.full(12, 7.0))
    np.testing.assert_allclose(model.predict([[100], [-100]]), [7, 7])
    assert clone(model).get_params() == model.get_params()
    for bad in ([[1, 2]], [[np.nan]], [[np.inf]]):
        with pytest.raises(ValueError):
            model.predict(bad)
    with pytest.raises(ValueError):
        model.fit(x, [1])
    with pytest.raises(NotFittedError):
        model.predict([[0]])


def test_forest_seed_restarts_and_changes_bootstrap_draws():
    x = np.arange(30)[:, None]
    y = np.sin(x[:, 0])
    first = BootstrapForestRegressor(3, min_samples_leaf=1).fit(x, y)
    samples = [s.copy() for s in first.bootstrap_indices_]
    before = first.predict(x)
    first.fit(x, y)
    np.testing.assert_array_equal(before, first.predict(x))
    other = BootstrapForestRegressor(3, random_state=578).fit(x, y)
    assert not np.array_equal(samples[0], other.bootstrap_indices_[0])


@pytest.mark.parametrize(
    "model",
    [
        BootstrapForestRegressor(n_estimators=0),
        BootstrapForestRegressor(max_features=2),
        BootstrapForestRegressor(random_state=-1),
        BootstrapForestRegressor(max_depth=True),
        ResidualBoostingRegressor(n_estimators=0),
        ResidualBoostingRegressor(learning_rate=0),
        ResidualBoostingRegressor(learning_rate=1.1),
        ResidualBoostingRegressor(learning_rate=np.nan),
        ResidualBoostingRegressor(min_samples_leaf=0),
        SquaredErrorTreeRegressor(max_features=0),
    ],
)
def test_invalid_controls(model):
    with pytest.raises(ValueError):
        model.fit([[0], [1]], [0, 1])
