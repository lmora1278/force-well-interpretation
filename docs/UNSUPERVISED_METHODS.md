# Custom representation and clustering methods

Owner: Liam Mora. Updated December 12, 2026.

## Implementation

`src/dsm_project/algorithms/student/unsupervised.py` contains three estimators.
NumPy performs array operations and SVD; scikit-learn supplies estimator
interfaces and input validation, not the clustering or projection algorithms.
Registry keys are `centered_pca`, `lloyd_kmeans` and `density_dbscan`.

### Centered PCA

Subtract the training mean, compute thin SVD X = U S V^T, and retain the first
k rows of V^T. Transform uses the stored training mean; inverse transform
projects back and restores it. Explained variance is S^2/(n-1), divided by
total centered variance for ratios. Constant data produce zero variance ratios.
No scaling or whitening is implicit. Components are integer ranks bounded by
min(n_samples, n_features); fitting requires at least two observations.
Axis signs are normalized for readable outputs. Repeated singular values allow
different valid bases, so correctness comparisons use projection subspaces.

### Lloyd k-means

Minimize within-group squared Euclidean distances by alternating nearest-center
assignments and group means. Initialize from distinct observed rows with a fixed
seed, restart independently and retain the lowest-inertia run. This is random-row
initialization, not k-means++. Empty groups retain their previous center, so
occupied cluster count can be smaller than k. Inspect occupancy in applications.
Stop when maximum center movement meets tolerance or the iteration limit is
reached. Final labels are recomputed against final centers. A limited run need
not be a fixed point; `converged_`, `n_iter_` and inertia history expose this.
Distance ties choose the first center. Scaling determines the geometry.

### Density-based clustering (DBSCAN)

Compute inclusive eps neighborhoods, count each point itself, identify cores
with at least min_samples neighbors, and expand density-connected core groups.
Attach reachable border points; label unreached points -1 (noise). Duplicate
observations count separately. A shared border joins the first encountered
component, so row order can affect ambiguous border assignments. Border points
do not expand a group and therefore cannot bridge separate core components.
The brute-force implementation uses O(n^2 d) time with O(nd+n) working memory;
use bounded samples. It intentionally has no out-of-sample predict method.

## Course and reference alignment

Reviewed the official course repository at commit
`5ab94ea24f4cf14a5cc0b4f9e9ab20aec1584f84` on December 12:

- `notebooks/lecture-16-unsupervised-learning/01-principal-component-analysis.ipynb`
  motivates centering, SVD, explained variance and reconstruction.
- `textbook/chapters/20-unsupervised-learning.tex` describes PCA geometry,
  k-means assignment/mean updates, scaling and cautious cluster interpretation.
- No DBSCAN-specific implementation was located in that snapshot's source,
  notebooks or textbook chapters. The explicit density expansion above follows
  standard core/border/noise definitions and is checked independently against
  scikit-learn DBSCAN; no course implementation is claimed for it.

Course source: https://github.com/RandyRDavila/Data-Science-Machine-Learning-Fall-2026

## Correctness evidence and remaining application

Tests cover analytic PCA rank/constant cases, reconstruction and subspaces
against scikit-learn PCA; known k-means centers/inertia and trusted partitions;
DBSCAN core/border/noise, duplicates, radius boundaries and trusted partitions.
They also cover invalid controls/data, failed refits, unfitted use, feature widths
and seeded k-means reproducibility. Cluster comparisons use adjusted Rand index
because numeric cluster identifiers are arbitrary.

This milestone implements and tests algorithms only. Notebook 04 still uses
library PCA and must be updated. Planned notebook 08 will apply both clustering
methods to bounded development measurements with documented sample identities,
training-only scaling, sensitivity checks and rock-label audits after fitting.
No reserved wells were scored and no existing model artifacts were replaced.
