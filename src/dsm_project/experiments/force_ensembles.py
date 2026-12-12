"""Fixed ensemble comparison on capped whole-well development samples."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.ensembles import (
    BootstrapForestRegressor,
    ResidualBoostingRegressor,
)
from dsm_project.algorithms.student.linear_regression import LectureLinearRegressor
from dsm_project.algorithms.student.regression_tree import SquaredErrorTreeRegressor
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.force import FEATURES, development_partitions, eligible_rows
from dsm_project.experiments.force_linear import sample_training_wells


def prepare_samples(
    frame: pd.DataFrame,
    reserved: list[str],
    *,
    validation_wells: int = 20,
    cap: int = 100,
    seed: int = 577,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Exclude reserved wells, split development wells, then filter and cap rows."""
    train, valid = development_partitions(
        frame, reserved, validation_wells=validation_wells, seed=seed
    )
    training = sample_training_wells(eligible_rows(train, "regression"), cap, seed)
    validation = sample_training_wells(eligible_rows(valid, "regression"), cap, seed)
    coverage = {}
    for name, raw, sampled in [
        ("training", train, training),
        ("validation", valid, validation),
    ]:
        coverage[name] = {
            "raw_rows": len(raw),
            "eligible_rows": len(eligible_rows(raw, "regression")),
            "sampled_rows": len(sampled),
            "wells": sorted(sampled.WELL.unique()),
            "target_mean": float(sampled.DTC.mean()),
            "sample_ids_sha256": hashlib.sha256(
                "\n".join(sorted(sampled.observation_id)).encode()
            ).hexdigest(),
        }
    return training, validation, coverage


def fit_models(training: pd.DataFrame) -> dict:
    """Fit fixed candidates on identical rows; only the affine model is scaled."""
    models = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "linear": make_pipeline(StandardScaler(), LectureLinearRegressor()),
        "single_tree": SquaredErrorTreeRegressor(max_depth=4, min_samples_leaf=50),
        "forest": BootstrapForestRegressor(
            n_estimators=30,
            max_depth=5,
            min_samples_leaf=20,
            max_features=2,
            random_state=577,
        ),
        "boosting": ResidualBoostingRegressor(
            n_estimators=50, learning_rate=0.1, max_depth=2, min_samples_leaf=20
        ),
    }
    for model in models.values():
        model.fit(training.loc[:, FEATURES], training.DTC)
    return models


def regression_metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    """Report MAE and RMSE in target units, plus signed prediction bias."""
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(root_mean_squared_error(y, prediction)),
        "bias": float(np.mean(prediction - y)),
    }


def evaluate_models(
    models: dict, training: pd.DataFrame, validation: pd.DataFrame
) -> dict:
    """Return pooled, per-well and stagewise evidence without changing settings."""
    metrics, per_well = {}, []
    predictions = validation[["observation_id", "WELL", "DEPTH_MD", "DTC"]].copy()
    X, Xv = training.loc[:, FEATURES], validation.loc[:, FEATURES]
    for name, model in models.items():
        prediction = model.predict(Xv)
        predictions[name] = prediction
        metrics[name] = {
            **regression_metrics(validation.DTC.to_numpy(), prediction),
            "training_mae": float(mean_absolute_error(training.DTC, model.predict(X))),
        }
        for well, group in predictions.groupby("WELL"):
            per_well.append(
                {
                    "model": name,
                    "well": well,
                    "rows": len(group),
                    **regression_metrics(group.DTC.to_numpy(), group[name].to_numpy()),
                }
            )
    stages = []
    booster = models["boosting"]
    for stage, prediction in enumerate(booster.staged_predict(Xv), start=1):
        stages.append(
            {
                "stage": stage,
                "training_rmse": float(np.sqrt(booster.training_loss_[stage])),
                "validation_rmse": float(
                    root_mean_squared_error(validation.DTC, prediction)
                ),
            }
        )
    forest = models["forest"]
    members = np.vstack([tree.predict(Xv) for tree in forest.estimators_])
    member_mae = [float(mean_absolute_error(validation.DTC, p)) for p in members]
    return {
        "metrics": metrics,
        "per_well": pd.DataFrame(per_well),
        "predictions": predictions,
        "stages": pd.DataFrame(stages),
        "forest_member_mae": member_mae,
    }


def run_experiment() -> dict:
    """Reproduce fixed development evidence and save ignored local artifacts."""
    config = load_config("configs/force.toml")
    manifest = json.loads(
        (config.root / config.split["reserved_manifest"]).read_text(
            encoding="utf-8-sig"
        )
    )
    training, validation, coverage = prepare_samples(
        load_project_dataset(config).observations,
        manifest["reserved_test_wells"],
        validation_wells=config.split["validation_wells"],
        seed=config.split["random_state"],
    )
    models = fit_models(training)
    result = evaluate_models(models, training, validation)
    parameters = {
        name: (model.steps[-1][1] if hasattr(model, "steps") else model).get_params()
        for name, model in models.items()
    }
    linear = models["linear"].steps[-1][1]
    report = {
        "scope": "sampled development validation; reserved wells not scored",
        "source_sha256": manifest["source_sha256"],
        "rows_per_well": 100,
        "seed": config.split["random_state"],
        "coverage": coverage,
        "parameters": parameters,
        "selection": "fixed comparison; diagnostic curves only, no early stopping",
        "metrics": result["metrics"],
        "forest_member_mae": result["forest_member_mae"],
        "linear_converged": bool(linear.converged_),
        "linear_iterations": linear.n_iter_,
    }
    destination = config.root / "artifacts/force_ensembles"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    for name in ("per_well", "predictions", "stages"):
        result[name].to_csv(destination / f"{name}.csv", index=False)
    pd.concat(
        [
            training[["observation_id", "WELL"]].assign(partition="training"),
            validation[["observation_id", "WELL"]].assign(partition="validation"),
        ]
    ).to_csv(destination / "sample_ids.csv", index=False)
    return {
        **result,
        "report": report,
        "training": training,
        "validation": validation,
        "models": models,
    }


if __name__ == "__main__":
    print(json.dumps(run_experiment()["report"], indent=2))
