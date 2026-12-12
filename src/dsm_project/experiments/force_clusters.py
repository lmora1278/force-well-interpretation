"""Bounded, training-only measurement clustering with post-fit label audits."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.unsupervised import (
    CenteredPCA,
    DensityDBSCAN,
    LloydKMeans,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.force import FEATURES, LITHOLOGY, development_partitions
from dsm_project.experiments.force_linear import sample_training_wells


def prepare_sample(
    frame: pd.DataFrame,
    reserved: list[str],
    *,
    validation_wells: int = 20,
    cap: int = 20,
    seed: int = 577,
) -> tuple[pd.DataFrame, dict]:
    """Exclude validation/reserved wells before complete-predictor sampling.

    Parameters
    ----------
    frame : DataFrame
        Validated FORCE observations, including well and observation identities.
    reserved : list of str
        Wells excluded before any filtering or sampling.
    validation_wells : int
        Number of additional whole wells excluded by the development split.
    cap : int
        Maximum sampled observations per training well.
    seed : int
        Reproducible split and sampling seed.

    Returns
    -------
    sample : DataFrame
        Sorted complete-predictor rows; targets may be missing.
    coverage : dict
        Population counts, well identities and sample fingerprint.
    """
    train, valid = development_partitions(
        frame, reserved, validation_wells=validation_wells, seed=seed
    )
    eligible = train.dropna(subset=list(FEATURES))
    sample = sample_training_wells(eligible, cap, seed)
    if len(sample) < 9:
        raise ValueError("Clustering study needs at least nine complete training rows")
    return sample, {
        "raw_training_rows": len(train),
        "complete_predictor_rows": len(eligible),
        "sampled_rows": len(sample),
        "rows_per_well_cap": cap,
        "seed": seed,
        "training_wells": sorted(sample.WELL.unique()),
        "excluded_validation_wells": sorted(valid.WELL.unique()),
        "sample_ids_sha256": hashlib.sha256(
            "\n".join(sorted(sample.observation_id)).encode()
        ).hexdigest(),
    }


def cluster_diagnostics(X: np.ndarray, labels: np.ndarray) -> dict:
    """Summarize geometry while explicitly excluding DBSCAN noise from silhouette.

    Parameters
    ----------
    X : ndarray
        Standardized observations used for fitting.
    labels : ndarray
        Cluster IDs, with -1 reserved for noise.

    Returns
    -------
    dict
        Cluster sizes, coverage and silhouette, or None when undefined.
    """
    retained = labels != -1
    groups, counts = np.unique(labels[retained], return_counts=True)
    score = None
    if 1 < len(groups) < retained.sum():
        score = float(silhouette_score(X[retained], labels[retained]))
    return {
        "clusters": len(groups),
        "noise_fraction": float(np.mean(~retained)),
        "cluster_sizes": {str(k): int(n) for k, n in zip(groups, counts, strict=True)},
        "silhouette_nonnoise": score,
    }


def fit_study(sample: pd.DataFrame) -> dict:
    """Fit fixed candidate groups using predictors only, then audit available labels.

    Parameters
    ----------
    sample : DataFrame
        Bounded training sample with complete GR/RHOB/NPHI and optional rock labels.

    Returns
    -------
    dict
        Fitted preprocessing/models, geometry, sensitivity and external audits.
        All scores describe this sample; none is held-out predictive performance.
    """
    scaler = StandardScaler().fit(sample.loc[:, FEATURES])
    X = scaler.transform(sample.loc[:, FEATURES])
    pca = CenteredPCA(2).fit(X)
    models, rows = {}, []
    settings = [
        (f"kmeans_{k}", LloydKMeans(k, n_init=5, random_state=577)) for k in (3, 5, 8)
    ] + [
        (f"dbscan_{eps}", DensityDBSCAN(eps, min_samples=10)) for eps in (0.3, 0.5, 0.8)
    ]
    for name, model in settings:
        model.fit(X)
        models[name] = model
        row = {"method": name, **cluster_diagnostics(X, model.labels_)}
        if isinstance(model, LloydKMeans):
            row.update(inertia=model.inertia_, converged=model.converged_)
        rows.append(row)
    # Prespecified illustrations, not winners selected by silhouette or labels.
    primary = {name: models[name] for name in ("kmeans_5", "dbscan_0.5")}
    audits, profiles, assignments, well_rows = {}, [], sample.copy(), []
    for name, model in primary.items():
        assignments[name] = model.labels_
        known = sample[LITHOLOGY].notna().to_numpy()
        audits[name] = {
            "known_label_rows": int(known.sum()),
            "ari_including_noise": (
                float(
                    adjusted_rand_score(
                        sample.loc[known, LITHOLOGY], model.labels_[known]
                    )
                )
                if known.sum() > 1
                else None
            ),
        }
        grouped = sample.assign(cluster=model.labels_)
        for cluster, group in grouped.groupby("cluster"):
            profiles.append(
                {
                    "method": name,
                    "cluster": int(cluster),
                    "rows": len(group),
                    "wells": group.WELL.nunique(),
                    **{feature: float(group[feature].median()) for feature in FEATURES},
                }
            )
        for well, group in grouped.groupby("WELL"):
            well_rows.append(
                {
                    "method": name,
                    "well": well,
                    "rows": len(group),
                    "noise_fraction": float(group.cluster.eq(-1).mean()),
                }
            )
    alternate = LloydKMeans(5, n_init=5, random_state=578).fit(X)
    stability = float(
        adjusted_rand_score(models["kmeans_5"].labels_, alternate.labels_)
    )
    return {
        "scaler": scaler,
        "pca": pca,
        "X": X,
        "scores": pca.transform(X),
        "models": models,
        "diagnostics": pd.DataFrame(rows),
        "audits": audits,
        "profiles": pd.DataFrame(profiles),
        "assignments": assignments,
        "per_well": pd.DataFrame(well_rows),
        "seed_agreement_ari": stability,
    }


def run_experiment() -> dict:
    """Run and save the bounded development study; never score reserved wells."""
    config = load_config("configs/force.toml")
    manifest = json.loads(
        (config.root / config.split["reserved_manifest"]).read_text(
            encoding="utf-8-sig"
        )
    )
    sample, coverage = prepare_sample(
        load_project_dataset(config).observations,
        manifest["reserved_test_wells"],
        validation_wells=config.split["validation_wells"],
        seed=config.split["random_state"],
    )
    result = fit_study(sample)
    report = {
        "scope": "training exploration; validation and reserved wells excluded",
        "source_sha256": manifest["source_sha256"],
        "coverage": coverage,
        "features": list(FEATURES),
        "primary_illustrations": ["kmeans_5", "dbscan_0.5"],
        "settings": {
            name: model.get_params() for name, model in result["models"].items()
        },
        "label_audits": result["audits"],
        "seed_agreement_ari": result["seed_agreement_ari"],
        "scaler_mean": result["scaler"].mean_.tolist(),
        "scaler_scale": result["scaler"].scale_.tolist(),
    }
    destination = config.root / "artifacts/force_clusters"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "study.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    for key in ("diagnostics", "profiles", "assignments", "per_well"):
        result[key].to_csv(destination / f"{key}.csv", index=False)
    return {**result, "sample": sample, "report": report}


if __name__ == "__main__":
    print(json.dumps(run_experiment()["report"], indent=2))
