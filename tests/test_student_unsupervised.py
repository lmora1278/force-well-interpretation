"""Analytic and permutation-invariant checks for unsupervised estimators."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms.student.unsupervised import (
    CenteredPCA,
    DensityDBSCAN,
    LloydKMeans,
)


def test_pca_subspace_variance_and_reconstruction_match_reference():
    x = np.random.default_rng(577).normal(size=(80, 4)) * [4, 2, 1, 0.2] + 10
    model, reference = CenteredPCA(2).fit(x), PCA(2, svd_solver="full").fit(x)
    np.testing.assert_allclose(
        model.components_.T @ model.components_,
        reference.components_.T @ reference.components_,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        model.components_ @ model.components_.T, np.eye(2), atol=1e-12
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_, reference.explained_variance_ratio_
    )
    np.testing.assert_allclose(model.transform(x).mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(x)),
        reference.inverse_transform(reference.transform(x)),
        atol=1e-12,
    )
    errors = []
    for k in range(1, 5):
        pca = CenteredPCA(k).fit(x)
        errors.append(np.sum((x - pca.inverse_transform(pca.transform(x))) ** 2))
    assert np.all(np.diff(errors) <= 0)
    assert errors[-1] < 1e-20


def test_pca_constant_and_rank_one_geometry():
    model = CenteredPCA(1).fit([[1, 2], [2, 4], [3, 6]])
    assert model.explained_variance_ratio_[0] == pytest.approx(1)
    constant = CenteredPCA(2).fit(np.ones((4, 2)))
    np.testing.assert_array_equal(constant.explained_variance_ratio_, [0, 0])
    np.testing.assert_allclose(constant.transform([[1, 1]]), [[0, 0]])


def test_kmeans_means_inertia_and_reference_partition():
    x = np.array([[0.0, 0], [0, 2], [10, 0], [10, 2]])
    model = LloydKMeans(2, n_init=10).fit(x)
    reference = KMeans(2, init="random", n_init=10, random_state=577).fit(x)
    assert adjusted_rand_score(model.labels_, reference.labels_) == 1
    assert model.inertia_ == pytest.approx(4)
    assert model.converged_
    for k in range(2):
        np.testing.assert_allclose(
            model.cluster_centers_[k], x[model.labels_ == k].mean(axis=0)
        )
    assert np.all(np.diff(model.inertia_history_) <= 1e-10)
    np.testing.assert_array_equal(model.predict(x), model.labels_)
    again = clone(model).fit(x)
    np.testing.assert_array_equal(again.cluster_centers_, model.cluster_centers_)


def test_kmeans_budget_duplicate_and_single_cluster_contracts():
    x = np.array([[0.0], [0.0], [1.0], [9.0], [12.0]])
    model = LloydKMeans(2, max_iter=1).fit(x)
    assert model.n_iter_ <= 1 and len(model.inertia_history_) == model.n_iter_ + 1
    np.testing.assert_array_equal(model.labels_, model.predict(x))
    single = LloydKMeans(1).fit(x)
    np.testing.assert_allclose(single.cluster_centers_, [x.mean(axis=0)])
    with pytest.raises(ValueError, match="distinct"):
        LloydKMeans(3).fit([[0], [0], [1]])


def test_dbscan_core_border_noise_and_reference():
    x = np.array([[0.0], [0.1], [0.2], [0.4], [3.0], [3.1], [3.2], [8.0]])
    model = DensityDBSCAN(eps=0.21, min_samples=3).fit(x)
    reference = DBSCAN(eps=0.21, min_samples=3).fit(x)
    assert adjusted_rand_score(model.labels_, reference.labels_) == 1
    np.testing.assert_array_equal(
        model.core_sample_indices_, reference.core_sample_indices_
    )
    assert model.labels_[3] == model.labels_[2] and 3 not in model.core_sample_indices_
    assert model.labels_[-1] == -1
    assert not hasattr(model, "predict")


def test_dbscan_self_inclusion_duplicates_all_noise_and_radius_boundary():
    np.testing.assert_array_equal(
        DensityDBSCAN(1, 2).fit_predict([[0.0], [1.0]]), [0, 0]
    )
    np.testing.assert_array_equal(
        DensityDBSCAN(0.1, 2).fit_predict([[0.0], [0.0], [5.0]]), [0, 0, -1]
    )
    model = DensityDBSCAN(0.1, 5).fit([[0], [1]])
    np.testing.assert_array_equal(model.labels_, [-1, -1])
    assert model.components_.shape == (0, 1)


@pytest.mark.parametrize("model", [CenteredPCA(1), LloydKMeans(1), DensityDBSCAN()])
def test_shared_invalid_data_and_failed_refit(model):
    model.fit([[0, 1], [1, 2], [2, 3]])
    assert clone(model).get_params() == model.get_params()
    with pytest.raises(ValueError):
        model.fit([[np.nan, 1]])
    assert not hasattr(model, "n_features_in_")


def test_transform_predict_unfitted_and_width_checks():
    for model, method in [(CenteredPCA(1), "transform"), (LloydKMeans(1), "predict")]:
        with pytest.raises(NotFittedError):
            getattr(model, method)([[0]])
        model.fit([[0], [1]])
        with pytest.raises(ValueError):
            getattr(model, method)([[0, 1]])
    with pytest.raises(NotFittedError):
        CenteredPCA().inverse_transform([[0, 1]])
    with pytest.raises(ValueError):
        CenteredPCA(1).fit([[0], [1]]).inverse_transform([[0, 1]])


@pytest.mark.parametrize(
    "model",
    [
        CenteredPCA(0),
        CenteredPCA(3),
        LloydKMeans(0),
        LloydKMeans(1, n_init=0),
        LloydKMeans(1, tolerance=np.nan),
        LloydKMeans(1, random_state=-1),
        DensityDBSCAN(eps=0),
        DensityDBSCAN(eps=np.inf),
        DensityDBSCAN(min_samples=True),
    ],
)
def test_invalid_controls(model):
    with pytest.raises(ValueError):
        model.fit([[0], [1]])
