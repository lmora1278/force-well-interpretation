# Measurement clustering study

Owner: Liam Mora. Updated December 12, 2026.

## Question and boundaries

Do standardized GR/RHOB/NPHI measurements form recurring groups or sparse intervals,
and how do those groups relate to supplied rock labels after fitting?
This is training-only exploration, not a lithology predictor or held-out score.
The 20 validation and 20 reserved wells are excluded before complete-predictor
filtering. Neither DTC nor lithology availability determines eligibility.
Of 706,823 training rows, 431,307 have complete predictors. Sample 20 per well,
seed 577: 1,160 rows from 58 wells. Fit StandardScaler only on this sample.
Fingerprint: 721d85f1c7c5abd0297fbf9fb21f4aaaac3faf66f327e1140c2a369ac679c350.
Archive checksum/provenance are recorded in the dataset card and local study.json.

## Fixed methods and diagnostics

Custom Lloyd k-means: k=3,5,8, five initializations, seed577, 100 updates maximum,
tolerance 1e-6. Custom DBSCAN: eps=0.3,0.5,0.8, min_samples=10, inclusive radius.
Illustrations are prespecified k=5 and eps=0.5; no setting is selected from labels.
Both use all three standardized predictors; custom two-axis PCA is for plots only.
For k=5, compare initialization seed578 to seed577 on identical rows.

| Setting | Groups excluding noise | Noise fraction | Non-noise silhouette |
| --- | ---: | ---: | ---: |
| k=3 | 3 | 0 | 0.344 |
| k=5 | 5 | 0 | 0.315 |
| k=8 | 8 | 0 | 0.279 |
| eps=0.3 | 10 | 0.378 | 0.153 |
| eps=0.5 | 1 | 0.097 | undefined |
| eps=0.8 | 1 | 0.021 | undefined |

On 1,160 observations from 58 training wells, k=5 has silhouette 0.315 and
rock-label ARI 0.107. Its two-seed agreement is 0.921: assignments are similar,
but not identical. The 52-row high-GR group spans 19 wells, so it is not simply
one isolated well; this still does not establish a distinct geological unit.

DBSCAN at eps=0.5 finds one connected group and marks 113 rows (9.7%) as noise.
Its silhouette is undefined, not zero. At eps=0.3 it produces 10 groups while
rejecting 37.8%; at eps=0.8 it returns one group with 2.1% noise. This sensitivity
and weak rock-label agreement (ARI -0.024 at eps=0.5, including noise) argue
against interpreting these density groups as lithology classes. A negative ARI
is possible and means agreement below the chance-adjusted reference, not an error.
K-means also has weak label agreement despite separating measurement geometry.

## Limits and interpretation

Silhouette on non-noise rows changes population as density settings change;
it is not directly a ranking against all-row k-means. Noise is not proof of a
bad sensor or unusual geology. ARI audits use observed rock codes and count all
noise as one category. Missing labels would be excluded only from this audit.
Seed agreement is initialization stability, not robustness across new wells.
Sampling caps alter density and weighting; correlated depths, complete-case
selection, scale and finite extremes constrain interpretation. The PCA view
omits a direction. DBSCAN has no invented new-point predict operation.

No model is promoted. Use groups to organize review, keeping the supervised
reconstruction/screening tasks and reserved evaluation separate.

## Reproduction and verification

Run `uv run --locked python -m dsm_project.experiments.force_clusters` or notebook
08-measurement-clusters.ipynb. Ignored artifacts/force_clusters holds study.json,
sample identities/assignments, geometry, profiles, per-well tables and executed
notebook. Input identities are retained for every sampled observation.
Synthetic tests verify whole-well exclusion, target-independent sampling/fitting,
training-only scaling and undefined silhouettes. A clean-kernel integration test
executes the field notebook when the audited local archive exists.
