"""Analytic, reference and contract tests for classification algorithms."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms.student.classification_tree import GiniTreeClassifier
from dsm_project.algorithms.student.neighbors import KNNClassifier


def test_tree_hand_calculated_gini_and_leaf_votes():
    model = GiniTreeClassifier(max_depth=1).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
    assert model.tree_.impurity == pytest.approx(0.5)
    assert model.tree_.threshold == 1.5
    assert model.depth_ == 1 and model.n_leaves_ == 2
    np.testing.assert_allclose(model.predict_proba([[1], [2]]), [[1, 0], [0, 1]])


def test_tree_matches_reference_on_unambiguous_splits():
    rng = np.random.default_rng(577)
    x = rng.normal(size=(150, 1))
    y = np.where(x[:, 0] < -0.5, 0, np.where(x[:, 0] < 0.6, 1, 2))
    query = rng.normal(size=(75, 1))
    ours = GiniTreeClassifier(max_depth=3, min_samples_leaf=3).fit(x, y)
    reference = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3).fit(x, y)
    np.testing.assert_allclose(
        ours.predict_proba(query), reference.predict_proba(query)
    )


@pytest.mark.parametrize("options", [{"max_depth": 0}, {"min_samples_leaf": 3}])
def test_tree_stopping_and_majority_tie(options):
    model = GiniTreeClassifier(**options).fit(
        [[0], [1], [2], [3]], ["b", "a", "b", "a"]
    )
    assert model.n_leaves_ == 1
    np.testing.assert_allclose(model.predict_proba([[9]]), [[0.5, 0.5]])
    assert model.predict([[9]])[0] == "a"


def test_tree_constant_and_adjacent_features():
    constant = GiniTreeClassifier().fit([[1], [1], [1]], [0, 1, 1])
    assert constant.n_leaves_ == 1
    x = np.array([[1.0], [np.nextafter(1.0, 2.0)]])
    model = GiniTreeClassifier().fit(x, [0, 1])
    np.testing.assert_array_equal(model.predict(x), [0, 1])


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_knn_matches_reference_and_batch_invariance(weights):
    rng = np.random.default_rng(577)
    x = rng.normal(size=(50, 3))
    y = rng.integers(0, 3, size=50)
    query = rng.normal(size=(17, 3))
    ours = KNNClassifier(5, weights, batch_size=2).fit(x, y)
    reference = KNeighborsClassifier(5, weights=weights, algorithm="brute").fit(x, y)
    np.testing.assert_allclose(
        ours.predict_proba(query), reference.predict_proba(query)
    )
    large = KNNClassifier(5, weights, batch_size=100).fit(x, y)
    np.testing.assert_allclose(ours.predict_proba(query), large.predict_proba(query))


def test_knn_hand_votes_and_exact_matches():
    model = KNNClassifier(3, "distance").fit([[0], [0], [2]], ["a", "b", "b"])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[0.5, 0.5]])
    assert model.predict([[0]])[0] == "a"
    model = KNNClassifier(2, "distance").fit([[0], [3]], [0, 1])
    np.testing.assert_allclose(model.predict_proba([[1]]), [[2 / 3, 1 / 3]])


def test_knn_distance_tie_preserves_training_order_and_owns_arrays():
    x = np.array([[-1.0], [1.0]])
    y = np.array([1, 0])
    model = KNNClassifier(1).fit(x, y)
    x[:] = 99
    y[:] = 9
    assert model.predict([[0]])[0] == 1
    distances, indices = model.kneighbors([[0]])
    np.testing.assert_allclose(distances, [[1]])
    np.testing.assert_array_equal(indices, [[0]])


def test_knn_extreme_distances_have_explicit_behavior():
    tiny = KNNClassifier(2, "distance").fit([[0], [2e-300]], [0, 1])
    np.testing.assert_allclose(tiny.predict_proba([[1e-300]]), [[0.5, 0.5]])
    huge = KNNClassifier(1).fit([[-1e308]], [0])
    with pytest.raises(ValueError, match="stable distance"):
        huge.predict([[1e308]])


@pytest.mark.parametrize("factory", [GiniTreeClassifier, lambda: KNNClassifier(1)])
def test_shared_fitted_state_shape_and_label_contract(factory):
    model = factory()
    with pytest.raises(NotFittedError):
        model.predict([[1]])
    model.fit([[0], [1]], ["sandstone", "sandstone"])
    np.testing.assert_allclose(model.predict_proba([[4]]), [[1]])
    assert clone(model).get_params() == model.get_params()
    for bad in ([[np.nan]], [[np.inf]], [[1, 2]]):
        with pytest.raises(ValueError):
            model.predict(bad)
    with pytest.raises(ValueError):
        model.fit([[0], [1]], [0.1, 0.2])
    with pytest.raises(NotFittedError):
        model.predict([[0]])


@pytest.mark.parametrize(
    "model",
    [
        GiniTreeClassifier(max_depth=-1),
        GiniTreeClassifier(max_depth=True),
        GiniTreeClassifier(min_samples_leaf=0),
        KNNClassifier(0),
        KNNClassifier(3),
        KNNClassifier(1, weights="bad"),
        KNNClassifier(1, batch_size=0),
    ],
)
def test_invalid_controls(model):
    with pytest.raises(ValueError):
        model.fit([[0], [1]], [0, 1])
