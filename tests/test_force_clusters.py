"""Scientific boundaries and undefined-metric handling for clustering."""

import numpy as np
import pandas as pd

from dsm_project.data.force import FEATURES, LITHOLOGY
from dsm_project.experiments.force_clusters import (
    cluster_diagnostics,
    fit_study,
    prepare_sample,
)


def fixture():
    rng = np.random.default_rng(577)
    frame = pd.DataFrame(rng.normal(size=(120, 3)), columns=FEATURES)
    frame["WELL"] = np.repeat(["a", "b", "c", "d", "reserved"], 24)
    frame["DEPTH_MD"] = np.tile(np.arange(24), 5)
    frame["observation_id"] = frame.WELL + ":" + frame.DEPTH_MD.astype(str)
    frame[LITHOLOGY] = np.where(frame.GR > 0, 30000, 65000)
    frame["DTC"] = np.nan
    return frame


def test_sample_is_target_independent_and_excludes_entire_wells():
    frame = fixture()
    sample, coverage = prepare_sample(frame, ["reserved"], validation_wells=1, cap=10)
    altered = frame.copy()
    altered[LITHOLOGY] = np.nan
    altered["DTC"] = 999
    other, second = prepare_sample(
        altered.sample(frac=1, random_state=2), ["reserved"], validation_wells=1, cap=10
    )
    assert coverage == second
    assert sample.observation_id.tolist() == other.observation_id.tolist()
    assert len(sample) == 30
    assert set(sample.WELL).isdisjoint(
        ["reserved", *coverage["excluded_validation_wells"]]
    )


def test_labels_do_not_influence_fits_and_scaler_sees_only_sample():
    sample, _ = prepare_sample(fixture(), ["reserved"], validation_wells=1)
    first = fit_study(sample)
    second = fit_study(sample.assign(**{LITHOLOGY: np.nan}))
    np.testing.assert_allclose(first["scaler"].mean_, sample.loc[:, FEATURES].mean())
    assert first["scaler"].n_samples_seen_ == len(sample)
    for name in first["models"]:
        np.testing.assert_array_equal(
            first["models"][name].labels_, second["models"][name].labels_
        )
    assert second["audits"]["kmeans_5"]["ari_including_noise"] is None
    assert (
        first["assignments"].observation_id.tolist() == sample.observation_id.tolist()
    )


def test_noise_and_one_group_have_no_silhouette():
    X = np.arange(6).reshape(-1, 1)
    assert cluster_diagnostics(X, np.full(6, -1))["silhouette_nonnoise"] is None
    assert cluster_diagnostics(X, np.zeros(6))["silhouette_nonnoise"] is None
    result = cluster_diagnostics(X, np.array([0, 0, 1, 1, -1, -1]))
    assert result["noise_fraction"] == 2 / 6
    assert result["clusters"] == 2
    assert np.isfinite(result["silhouette_nonnoise"])
