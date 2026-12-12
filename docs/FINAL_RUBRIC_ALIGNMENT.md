# Final rubric alignment and implementation sequence

Updated December 12, 2026. Owner: Liam Mora.
Authority: the professor's Final Project Guide supplied December 8, preserved
verbatim in FINAL_PROJECT_GUIDE.txt. The supplied text says December 15 submission
of the repository link and no oral defense. Its example folder structure is
illustrative; notebook organization may differ if every algorithm is mapped.
The copied phrase "-means clustering" is interpreted as k-means, with the leading
character apparently lost in copying. No other missing text was apparent.

This record supersedes the earlier three-method-only scope and implementation
priorities. It does not erase historical experiments or change their results.

## Rubric and evidence map

| Category | Points | Evidence to finish |
| --- | ---: | --- |
| Machine-learning package | 30 | All required algorithms under src; genuine core behavior, validation, fitted state, reproducibility, type hints and NumPy-style docstrings |
| Applied teaching notebooks | 25 | Every method mapped to an executable question-led notebook with EDA, mathematics, evaluation, interpretation and limits |
| Testing and correctness | 15 | Analytic examples, core units, invalid/unfitted cases, shapes, determinism and trusted comparisons |
| Software engineering and CI | 10 | Clean installation, locked dependencies, tests/lint/notebook checks, portable fresh-clone reproduction |
| Documentation and usability | 10 | Clear README, setup/tests/examples, package and method mapping, provenance/license/downloads and limits |
| Data/evaluation/judgment | 5 | Whole-well boundaries, training-only preprocessing, appropriate metrics, variability and subgroup/missingness discussion |
| Git/collaboration | 5 | Meaningful branches/PRs, self-review for solo work, testing evidence and clean final repository |

## Algorithm-to-evidence plan

Existing notebooks are retained. Proposed filenames below are plans, not claims
that those notebooks or implementations already exist. Library comparisons remain
references, not substitutes for the required implementations.

| Requirement | Current evidence | Implementation and notebook work |
| --- | --- | --- |
| Linear regression | Custom implementation; 01-sonic-regression | Audit types/docstrings and preserve mathematical/reference tests |
| Logistic regression | Custom implementation; 02-sandstone-classification | Audit types/docstrings and API contracts |
| Neural network | Custom binary MLP, gradient tests and 06-classification-comparison | Small one-hidden-layer classifier with explicit forward/backpropagation; 06-classification-comparison |
| K-nearest neighbors | Custom classifier, correctness tests and 06-classification-comparison | Deterministic distance/voting classifier, bounded query batches; 06-classification-comparison |
| Classification tree | Custom Gini classifier, correctness tests and 06-classification-comparison | Greedy Gini splits, majority/probability leaves and stopping rules; 06-classification-comparison |
| Regression tree | Custom implementation; 03-tree-comparison | Retain and audit API, validation and type hints |
| Random forests | Custom regression forest, tests and 07-regression-ensembles | Bootstrap custom regression trees with per-node random feature subsets; 07-regression-ensembles |
| Additional ensemble | Custom residual boosting, tests and 07-regression-ensembles | Squared-error gradient boosting with shallow custom residual trees; 07-regression-ensembles |
| PCA | Custom centered SVD and correctness tests; 04 still uses library PCA | Custom centering, NumPy SVD, fitted components/variance, transform/inverse; retain library differential tests |
| K-means | Custom Lloyd updates and correctness tests; applied notebook pending | Seeded initialization, assignment/update, empty-cluster and convergence handling; 08-measurement-clusters |
| DBSCAN | Custom density expansion and correctness tests; applied notebook pending | Explicit neighborhoods, core/border/noise and density expansion; 08-measurement-clusters |

The algorithm scope now includes every listed method. No implementation will
be counted twice because it has aliases or multiple notebooks. The template
linear exemplar is not an additional custom method. No SVM is required by this
new explicit list; do not add one solely because the older template mentions it.

## Coherent and bounded investigations

Keep FORCE, GR/RHOB/NPHI, DTC reconstruction and sandstone-label screening.
Compare new classifiers on the same whole-well development boundaries and
samples; accuracy alone is inadequate for the imbalanced label.
Compare regression ensembles against the existing tree, linear and constant
baselines using source-unit error and per-well variation.
For clustering ask whether standardized measurements reveal recurring groups
and unusual intervals, and whether those groups resemble supplied rock labels.
Cluster labels are not geological truth or evidence of oil. Use only development
measurements for fitting and diagnostic label comparisons.

Use small prespecified development-only samples for quadratic-distance methods
and clustering. Record their row/well identities and coverage. Do not silently
present sampled scores as full-validation scores. Compare methods on identical
rows within each table. Choose modest fixed networks, trees and ensemble sizes;
avoid large searches, deep learning frameworks and extra datasets unless needed.
NumPy linear algebra is permitted implementation machinery; delegating entire
required estimators to scikit-learn does not meet the stated requirement.

## Course alignment

Inspect the professor's available implementation and notebook before each method.
The reviewed course snapshot contains neural.py, neighbors.py, trees.py and
ensembles.py, with corresponding neural-network, nearest-neighbor, tree and
ensemble notebooks. Preserve source attribution and compare update/stopping
rules. Lecture numbering differs between the older local course folder and
the reviewed checkout; cite actual verified filenames, not guessed numbers.
Find relevant PCA/clustering material before implementation; the prior review
did not locate a dedicated PCA implementation. Do not invent course references.
The December 12 update reviewed upstream commit 5ab94ea, including Lecture 16
PCA and the unsupervised chapter covering k-means. No DBSCAN-specific course
implementation was located. See UNSUPERVISED_METHODS.md for exact references.

## Evaluation amendment: holdout remains closed

Do not run the old final-scoring command while expanding the required methods.
The saved v1 candidates, trained at revision 1234a2d, remain unchanged historical
artifacts. No final results directory was found during the December 8 inspection;
that is consistent with the recorded unscored status, not proof about external runs.

The November evaluation freeze covered a narrower candidate set. Before any
reserved scoring, commit a revised protocol listing final candidates, fixed
settings, sampling, selection rules, metrics and artifact identities. Use only
development evidence for these decisions. Preserve v1; later training requires
a new artifact version because algorithm/source changes will invalidate its
strict source compatibility checks. Do not weaken those checks to force reuse.
Unsupervised analyses may remain development-only with explicit scope; DBSCAN
does not naturally offer a new-point predict rule, and none should be invented.

## Ordered implementation milestones

1. Save this rubric alignment and resume-state amendment.
2. Add classification tree and KNN, with analytic/reference/contract tests.
3. Add a small neural network and the joint classification teaching notebook.
4. Add random forest and residual boosting with tested custom tree integration;
   produce the ensemble comparison notebook.
5. Implement custom PCA, k-means and DBSCAN; update representation evidence and
   complete the clustering notebook using bounded development samples.
6. Audit all algorithms for types/docstrings, input/unfitted/shape contracts,
   deterministic behavior and method-to-notebook mapping. Revise evaluation
   protocol before final training/scoring and interpretation.
7. Finish README/data access, self-review evidence and clean-clone CI. Remove
   abandoned templates/generated files and machine-specific paths from tracked
   deliverables without deleting the user's local data or model artifacts.

An API, UI, monitoring exercise and oral presentation are not listed as grading
requirements in the supplied final guide. Defer further work on those items;
retain useful existing infrastructure without making it the critical path.
Do not claim that other explicit instructions have been rescinded without evidence.
Completion is all listed algorithms plus their polished evidence, not maximum
accuracy and not merely a passing notebook-execution test.
