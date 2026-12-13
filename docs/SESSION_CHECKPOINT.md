# Session checkpoint

Updated December 12, 2026. Owner: Liam Mora.
Branch: feature/expanded-evaluation.

## Current state

Expanded-v2 protocol and schema 2 fitter/evaluator prepared. Seven regressors and
five classifiers use identical per-task training samples capped at 100 rows per
development well. The fixed primary remains the shallow tree. Regression scoring
uses all eligible reserved rows; every classifier uses the same cap100/well sample.
Neural nonconvergence is explicitly permitted only as a finite-budget comparison;
linear/logistic convergence remains required. Custom PCA replaces library PCA in
the final pipeline. Historical v1 bundles and evidence remain untouched.

## Verification

Synthetic final-fitting/evaluation tests: 20 passed. Full suite: 256 passed in 232 seconds; Ruff passed. Two existing Starlette/Windows ZMQ warnings remain. Development-only fitting preflight used 7,800 rows per task: linear converged in 500 updates, PCA-linear in 204, logistic in 3,418. Neural network reached its fixed 2,000-update budget without convergence, as explicitly permitted and recorded by this protocol.
No reserved scores or final v2 bundle were produced during preparation.

## Next

Commit/push and merge after CI passes. Pull clean main, then build a NEW v2 bundle
using force_final. Inspect its manifest and convergence before running the frozen
force_evaluate command to a NEW results directory. Do not overwrite v1 or reuse
obsolete source hashes. After scoring: final results notebook/model card, README,
fresh-clone verification and submission. Do not tune/reselect on test results.
