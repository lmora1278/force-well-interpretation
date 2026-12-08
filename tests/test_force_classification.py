"""Shared-sample, isolation and preprocessing checks for classifier comparisons."""

import numpy as np
import pandas as pd
import pytest

from dsm_project.data.force import FEATURES
from dsm_project.experiments.force_classification import (
    evaluate_models,
    fit_models,
    prepare_samples,
)


def synthetic():
    rows = []
    for well in range(5):
        for depth in range(40):
            rows.append(
                {
                    "WELL": str(well),
                    "DEPTH_MD": depth,
                    "observation_id": f"{well}:{depth}",
                    "GR": depth,
                    "RHOB": 2 + depth / 100,
                    "NPHI": depth / 100,
                    "sandstone": depth % 2,
                }
            )
    return pd.DataFrame(rows)


def test_samples_are_order_invariant_disjoint_and_reserved_independent():
    frame = synthetic()
    a, b, coverage = prepare_samples(frame, ["4"], validation_wells=1, cap=20)
    changed = frame.sample(frac=1, random_state=1)
    changed.loc[changed.WELL == "4", "GR"] = 1e10
    c, d, second = prepare_samples(changed, ["4"], validation_wells=1, cap=20)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)
    assert coverage == second
    assert set(a.WELL).isdisjoint(b.WELL)
    assert "4" not in set(a.WELL) | set(b.WELL)
    assert len(a) == 60 and len(b) == 20


def test_all_candidates_share_training_preprocessing_and_validation_rows():
    train, valid, _ = prepare_samples(synthetic(), ["4"], validation_wells=1, cap=30)
    models = fit_models(train)
    for name in ["logistic", "knn", "neural_network"]:
        scaler = models[name].steps[0][1]
        np.testing.assert_allclose(scaler.mean_, train.loc[:, FEATURES].mean())
        assert scaler.n_samples_seen_ == len(train)
    metrics, per_well, predictions = evaluate_models(models, valid)
    assert len(metrics) == 5 and len(predictions) == len(valid)
    assert set(per_well.well) == set(valid.WELL)
    for values in metrics.values():
        assert np.sum(values["confusion_matrix"]) == len(valid)
    assert predictions.observation_id.tolist() == valid.observation_id.tolist()


def test_missing_rows_are_filtered_after_well_assignment():
    frame = synthetic()
    frame.loc[frame.DEPTH_MD == 0, "NPHI"] = np.nan
    train, valid, coverage = prepare_samples(frame, ["4"], validation_wells=1)
    assert train.NPHI.notna().all() and valid.NPHI.notna().all()
    assert coverage["validation"]["eligible_rows"] == 39
    with pytest.raises(ValueError, match="both binary"):
        fit_models(train.assign(sandstone=0))
