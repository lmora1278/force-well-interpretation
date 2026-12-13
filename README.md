# Reconstructing Missing Sonic Logs in Unseen Wells

Liam Mora · Rice University INDE 577 · Solo final project

## Scientific question

How accurately can gamma ray, bulk density and neutron porosity measurements
reconstruct compressional sonic slowness in wells excluded from training, and
how does error vary between wells and rock types?

Supporting investigations compare sandstone-label classifiers and explore
measurement redundancy and clustering. These are educational analyses of public
FORCE 2020 data, not evidence of oil, reserves or safe drilling decisions.

**Status:** all required algorithm families have custom implementations and
applied notebooks. The frozen final evaluation is complete. Start with
[09 final evaluation](notebooks/09-final-evaluation.ipynb) for results; it runs
from committed aggregate evidence without the raw archive. Fresh-copy installation,
build and test verification passed; see [verification record](docs/SUBMISSION_VERIFICATION.md)
and the [final rubric audit](docs/FINAL_RUBRIC_AUDIT.md).

## Final held-out findings

The 20 reserved wells were scored under the committed protocol. Regression uses
all 172,672 eligible rows; classification uses the same fixed 2,000-row sample for
each classifier. Training used 7,800 sampled rows per task from 78 other wells.

| Regression candidate | Test MAE (µs/ft) |
| --- | ---: |
| Median baseline | 25.42 |
| Linear | 8.78 |
| Tree, frozen primary | 8.14 |
| Forest | 7.67 |
| Boosting | 7.43 |

The tree beats median in 20/20 wells and linear in 16/20, but its per-well MAE
ranges 5.30–17.61 and some rare rock slices perform much worse. Boosting has the
lowest observed pooled error; the test results do not change primary selection.
KNN reaches balanced accuracy 0.715 but recall is only 0.460 and log loss 0.633 is
worse than the prior baseline 0.481. The neural network's fixed-budget
nonconvergence remains a limitation. No post-test tuning was performed.

See the [model card](docs/MODEL_CARD.md), [final report](notebooks/09-final-evaluation.ipynb)
and [checksummed aggregates](reports/final_v2/README.md) for complete comparisons,
coverage, well/rock failures, probability diagnostics and reproducible figures.

## Install and verify

Prerequisites: Git and uv. Run from the repository root:

```powershell
git clone https://github.com/lmora1278/force-well-interpretation.git
cd force-well-interpretation
uv python install
uv sync --locked
uv run --locked python scripts/setup_project.py
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
```

The project selects Python 3.12. The original environment used 3.12.10;
fresh-copy verification passed on 3.12.14. Setup registers the **DSM Project**
kernel and verifies the inherited Wine smoke example; Wine is not the project's
scientific dataset. In VS Code, open a numbered FORCE notebook below, select
DSM Project and run all cells. Each notebook can run independently from a clean
kernel after acquiring the field archive. Most tracked notebook outputs are
cleared; executed review copies and numerical reports are saved locally under
ignored `artifacts/` directories. Aggregate findings are also recorded in `docs/`.

Without the field archive, synthetic algorithm tests and notebook structure
checks run; FORCE execution tests explicitly skip. Passing lightweight CI does
not establish full-data execution. GitHub Actions installs locked dependencies,
builds the package, runs lint/tests and checks inherited smoke infrastructure.
See [verification status](docs/REQUIREMENTS_AUDIT.md).

## Data access and scientific boundaries

Download [the FORCE training ZIP](https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master/lithology_competition/data/train.zip)
to `data/local/force-train.zip`, without extracting or editing it. Source:
[FORCE repository](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition)
and [archived release](https://zenodo.org/records/4351156), recorded under NLOD 2.0.
The data license is separate from this repository's MIT code license.

```powershell
uv run --locked python scripts/check_force_data.py
```

The loader enforces SHA256
`e996c8466f2d0dc7116daa71485cc90c31fcfac6345a5bb33165026478b642e9`.
See [dataset card](docs/DATASET_CARD.md) for acquisition, attribution and exclusions.
Raw data, environments and generated model bundles are not committed.

| Field | Role | Units/definition |
| --- | --- | --- |
| GR | Predictor | Gamma ray, API units |
| RHOB | Predictor | Bulk density, g/cm³ |
| NPHI | Predictor | Neutron porosity, fraction |
| DTC | Regression target | Compressional sonic slowness, µs/ft |
| Lithology | Classification target/audit | Code 30000 is positive sandstone; other observed codes are negative, including mixed sandstone/shale |
| WELL, DEPTH_MD | Grouping and identity only | Entire wells are separated; depth is not a predictor |

The archive has 98 wells; 20 are reserved and 78 are development wells. The main
development split uses 58 training and 20 validation wells. Preprocessing fits
training data only. Complete-case filtering never imputes targets. Samples vary
by experiment: later supervised comparisons use 100 observations per well;
clustering uses 20 per training well. Do not compare different-population scores
as if they were a common leaderboard. Notebook 05 explores whole-well variability.

## Required algorithm and notebook map

Implementations are in `src/dsm_project/algorithms/student/`. Notebooks import
package experiment runners, which import these custom estimators. NumPy linear
algebra and scikit-learn preprocessing/metrics are utilities; core estimator
behavior is implemented in this package. Trusted estimators are test references.

| Algorithm | Implementation class | Applied notebook |
| --- | --- | --- |
| Linear regression | LectureLinearRegressor | [01 sonic regression](notebooks/01-sonic-regression.ipynb) |
| Logistic regression | BatchLogisticClassifier | [02 sandstone classification](notebooks/02-sandstone-classification.ipynb), 06 |
| Regression tree | SquaredErrorTreeRegressor | [03 tree comparison](notebooks/03-tree-comparison.ipynb) |
| PCA | CenteredPCA | [04 representation](notebooks/04-pca-representation.ipynb), 08 |
| Classification tree | GiniTreeClassifier | [06 classification comparison](notebooks/06-classification-comparison.ipynb) |
| K-nearest neighbors | KNNClassifier | 06 classification comparison |
| Neural network | BinaryMLPClassifier | 06 classification comparison |
| Random forest | BootstrapForestRegressor | [07 regression ensembles](notebooks/07-regression-ensembles.ipynb) |
| Additional ensemble | ResidualBoostingRegressor | 07 regression ensembles |
| K-means | LloydKMeans | [08 measurement clustering](notebooks/08-measurement-clusters.ipynb) |
| DBSCAN | DensityDBSCAN | 08 measurement clustering |

[05 robustness](notebooks/05-robustness-analysis.ipynb) adds repeated well splits,
rock-type failures and sampling analysis. Read the notebooks in numerical order,
or begin with 06–08 for the shared-sample comparisons and clustering.

## Selected development findings

- On 2,000 sampled validation rows, forest MAE was 8.37 µs/ft, boosting 8.54,
  single tree 9.54, linear 10.10 and mean baseline 19.13. The small forest/boosting
  difference does not establish stable superiority across new wells.
- On a separate classification sample of 2,000 validation rows, KNN balanced
  accuracy was 0.758, but its extreme probabilities worsened log loss. The neural
  network did not reach its convergence tolerance within the fixed budget.
- Two PCA axes retained 91.0% of training variance in the original regression
  study. Clustering groups only weakly matched supplied rock labels; DBSCAN noise
  coverage changed substantially with radius.

See [ensemble results](docs/ENSEMBLE_COMPARISON.md),
[classifier results](docs/CLASSIFICATION_COMPARISON.md),
[PCA results](docs/PCA_ANALYSIS.md) and [clustering results](docs/CLUSTERING_ANALYSIS.md).
These findings include limitations and losing candidates, not just best scores.

## Package organization and API

- `algorithms/student/`: estimators with fit, predict or transform operations.
- `data/force.py`: archive validation, task eligibility and whole-well boundaries.
- `experiments/force_*.py`: reproducible experiment settings and reports.
- `tests/`: analytic, gradient, reference, invalid-input and execution checks.
- `configs/force.toml`, `configs/reserved_wells.json`: data settings and reserved identities.
- `docs/`: methodology, provenance, scientific decisions and requirements evidence.

See [algorithm API](src/dsm_project/algorithms/student/README.md).
Example: `uv run --locked python -m dsm_project.experiments.force_ensembles`.
The final run is complete. Do not overwrite historical v1/v2 bundles or original
evaluation outputs. Reproducing fitting/scoring requires frozen revision f7f0b22
in a separate checkout and new output paths; identify any rerun as test reuse.
Notebook 09 reproduces the final narrative without training or rescoring.

The inherited `examples/`, notebook 00 and template guides are reference material,
not FORCE results. The generic service/CLI smoke examples do not serve evaluated
FORCE predictions. [Final Project Guide](docs/FINAL_PROJECT_GUIDE.txt) is the
grading reference; [requirements audit](docs/REQUIREMENTS_AUDIT.md) tracks remaining work.

## Limitations and attribution

Adjacent depths are correlated, and wells may share geology. Complete-case
selection, unequal well lengths, rare lithologies and instrument differences
limit generalization. We reconstruct observed DTC to assess accuracy; genuinely
missing DTC has no observed truth for direct scoring. Rock labels are expert
interpretations, probabilities are not guaranteed calibrated, and geometric
clusters are not geological truth. No autonomous operational use is supported.

Scaffolding derives from [Randy Davila's course template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template),
with its included license retained. Algorithm-specific verified course references
are documented in source and method reports. See [ownership](docs/TEAM_OWNERSHIP.md)
and Git history for integration evidence.
