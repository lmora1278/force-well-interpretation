"""Whole-well and identical-row contracts for ensemble comparisons."""

import numpy as np
import pandas as pd

from dsm_project.data.force import FEATURES
from dsm_project.experiments.force_ensembles import (
    evaluate_models,
    fit_models,
    prepare_samples,
)


def fixture():
    return pd.DataFrame(
        [
            {
                "WELL": str(w),
                "DEPTH_MD": d,
                "observation_id": f"{w}:{d}",
                "GR": d,
                "RHOB": 2 + d / 100,
                "NPHI": d / 100,
                "DTC": 80 + d + w,
            }
            for w in range(5)
            for d in range(40)
        ]
    )


def test_samples_exclude_reserved_and_are_order_invariant():
    frame = fixture()
    a, b, metadata = prepare_samples(frame, ["4"], validation_wells=1, cap=20)
    frame.loc[frame.WELL == "4", "DTC"] = 9999
    c, d, second = prepare_samples(
        frame.sample(frac=1, random_state=2), ["4"], validation_wells=1, cap=20
    )
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)
    assert metadata == second
    assert set(a.WELL).isdisjoint(b.WELL)
    assert "4" not in set(a.WELL) | set(b.WELL)


def test_shared_rows_training_only_scaling_and_complete_stages():
    frame = fixture()
    frame.loc[frame.DEPTH_MD == 0, "DTC"] = np.nan
    train, valid, coverage = prepare_samples(frame, ["4"], validation_wells=1, cap=30)
    assert coverage["validation"]["eligible_rows"] == 39
    models = fit_models(train)
    scaler = models["linear"].steps[0][1]
    np.testing.assert_allclose(scaler.mean_, train.loc[:, FEATURES].mean())
    assert scaler.n_samples_seen_ == len(train)
    result = evaluate_models(models, train, valid)
    assert len(result["metrics"]) == 5
    assert (
        result["predictions"].observation_id.tolist() == valid.observation_id.tolist()
    )
    assert set(result["per_well"].well) == set(valid.WELL)
    assert result["stages"].stage.tolist() == list(range(1, 51))
    assert (
        result["stages"].validation_rmse.iloc[-1]
        == result["metrics"]["boosting"]["rmse"]
    )
    assert len(result["forest_member_mae"]) == 30
