"""Bounded, shared-sample classification comparison; reserved wells excluded."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.classification_tree import GiniTreeClassifier
from dsm_project.algorithms.student.logistic_regression import BatchLogisticClassifier
from dsm_project.algorithms.student.neighbors import KNNClassifier
from dsm_project.algorithms.student.neural_network import BinaryMLPClassifier
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.force import FEATURES, development_partitions, eligible_rows
from dsm_project.experiments.force_linear import sample_training_wells
from dsm_project.experiments.force_logistic import classification_metrics


def prepare_samples(
    frame: pd.DataFrame,
    reserved: list[str],
    *,
    validation_wells: int = 20,
    cap: int = 100,
    seed: int = 577,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split whole wells before filtering and sample both partitions reproducibly.

    Returns training, validation and coverage metadata. Only complete predictors
    and observed labels are eligible. Caps change observation weighting; sampled
    rows remain correlated within wells. Reserved rows are never returned.
    """
    train, valid = development_partitions(
        frame, reserved, validation_wells=validation_wells, seed=seed
    )
    training = sample_training_wells(eligible_rows(train, "classification"), cap, seed)
    validation = sample_training_wells(
        eligible_rows(valid, "classification"), cap, seed
    )
    coverage = {}
    for name, raw, sampled in [
        ("training", train, training),
        ("validation", valid, validation),
    ]:
        coverage[name] = {
            "raw_rows": len(raw),
            "eligible_rows": len(eligible_rows(raw, "classification")),
            "sampled_rows": len(sampled),
            "wells": sorted(sampled.WELL.unique()),
            "prevalence": float(sampled.sandstone.mean()),
            "sample_ids_sha256": hashlib.sha256(
                "\n".join(sorted(sampled.observation_id)).encode()
            ).hexdigest(),
        }
    return training, validation, coverage


def fit_models(training: pd.DataFrame) -> dict:
    """Fit fixed candidates with training-only pipeline preprocessing."""
    X, y = training.loc[:, FEATURES], training.sandstone.astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Training sample must contain both binary classes")
    models = {
        "prior_baseline": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(), BatchLogisticClassifier()),
        "gini_tree": GiniTreeClassifier(max_depth=4, min_samples_leaf=20),
        "knn": make_pipeline(
            StandardScaler(),
            KNNClassifier(n_neighbors=15, weights="uniform", batch_size=128),
        ),
        "neural_network": make_pipeline(
            StandardScaler(),
            BinaryMLPClassifier(
                hidden_units=8,
                learning_rate=0.05,
                max_iter=2000,
                tolerance=1e-7,
                random_state=577,
            ),
        ),
    }
    for model in models.values():
        model.fit(X, y)
    return models


def evaluate_models(
    models: dict, validation: pd.DataFrame
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Evaluate identical rows at threshold 0.5 and retain explicit well diagnostics."""
    predictions = validation[["observation_id", "WELL", "DEPTH_MD", "sandstone"]].copy()
    metrics, per_well = {}, []
    for name, model in models.items():
        probabilities = model.predict_proba(validation.loc[:, FEATURES])[:, 1]
        predictions[name] = probabilities
        metrics[name] = classification_metrics(
            validation.sandstone.astype(int), probabilities
        )
        for well, group in predictions.groupby("WELL"):
            values = classification_metrics(group.sandstone.astype(int), group[name])
            per_well.append(
                {
                    "model": name,
                    "well": well,
                    "rows": len(group),
                    "positives": int(group.sandstone.sum()),
                    **{k: v for k, v in values.items() if k != "confusion_matrix"},
                }
            )
    return metrics, pd.DataFrame(per_well), predictions


def run_experiment() -> dict:
    """Run fixed development comparison and write ignored reproducibility artifacts."""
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
    metrics, per_well, predictions = evaluate_models(models, validation)
    parameters, optimization = {}, {}
    for name, model in models.items():
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        parameters[name] = estimator.get_params()
        if hasattr(estimator, "loss_history_"):
            optimization[name] = {
                "iterations": estimator.n_iter_,
                "converged": bool(estimator.converged_),
                "final_training_loss": float(estimator.loss_history_[-1]),
            }
    report = {
        "scope": "sampled development validation; reserved wells not scored",
        "source_sha256": manifest["source_sha256"],
        "rows_per_well": 100,
        "split_and_sample_seed": config.split["random_state"],
        "threshold": 0.5,
        "selection": "fixed initial comparison; no search or threshold tuning",
        "coverage": coverage,
        "parameters": parameters,
        "optimization": optimization,
        "metrics": metrics,
    }
    destination = config.root / "artifacts/force_classification"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    per_well.to_csv(destination / "per_well.csv", index=False)
    predictions.to_csv(destination / "predictions.csv", index=False)
    pd.concat(
        [
            training[["observation_id", "WELL"]].assign(partition="training"),
            validation[["observation_id", "WELL"]].assign(partition="validation"),
        ]
    ).to_csv(destination / "sample_ids.csv", index=False)
    return {
        "report": report,
        "training": training,
        "validation": validation,
        "models": models,
        "per_well": per_well,
        "predictions": predictions,
    }


if __name__ == "__main__":
    print(json.dumps(run_experiment()["report"], indent=2))
