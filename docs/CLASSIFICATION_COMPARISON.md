# Shared-sample classification comparison

## Fixed development design

Question: does nonlinear structure improve sandstone-label screening across
development wells from GR, RHOB and NPHI? Positive code is 30000, including no
mixed sandstone/shale labels. Existing whole-well split and seed 577 are retained.
Complete cases are sampled without replacement, at most 100 per well, yielding
5,800 training and 2,000 validation rows. All candidates use identical rows.
Training-only scalers stay inside pipelines. The tree uses original features.
Reserved wells are excluded before eligibility filtering and sampling.

Settings fixed before the comparison: logistic defaults (0.2 learning rate,
20,000 maximum updates); Gini tree depth 4/minimum leaf 20; KNN 15 uniform-vote
neighbors; neural network 8 ReLU units, 0.05 learning rate, 2,000 updates,
tolerance 1e-7 and seed 577. Threshold is 0.5 throughout. No search was performed.

## Recorded development results

| Model | Balanced accuracy | Precision | Recall | Average precision | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior baseline | .500 | .000 | .000 | .172 | .460 |
| Logistic | .666 | .570 | .394 | .474 | .368 |
| Gini tree | .683 | .432 | .501 | .414 | .409 |
| KNN | .758 | .617 | .592 | .627 | .714 |
| Neural network | .738 | .646 | .536 | .528 | .348 |

Validation prevalence is 17.15%. KNN leads the primary balanced-accuracy and
ranking measures but still misses 140 of 343 positives and creates 126 false
alerts. Its worse log loss exposes unreliable extreme probabilities; better
classification does not imply calibrated scores. Neural-network precision is
higher, with 159 missed positives and 101 false alerts. The network reached its
update limit without meeting tolerance. Logistic converged after 3,696 updates.
These results do not justify operational use or final model selection.

## Reproduction and evidence

Run `uv run --locked python -m dsm_project.experiments.force_classification`, or
run notebooks/06-classification-comparison.ipynb with the DSM Project kernel.
The audited archive must exist at data/local/force-train.zip. See DATASET_CARD.md
for provenance, licensing and acquisition. The loader verifies the archive hash.
Outputs remain ignored under artifacts/force_classification: validation.json,
sample_ids.csv, predictions.csv and per_well.csv. The notebook integration test
also saves an executed review copy there. Source notebook outputs remain clear.

Sample fingerprints:
- Training: cc888340afc9578452c63c13e0b5be53642b8b132027867b62c083ab339f953a
- Validation: 7070effd303472e007f934434953e041556a220f08260626893a5f36be73a0d7

Tests check whole-well isolation, reserved-data independence, row-order invariant
sampling, training-only scaling, shared validation rows, complete-case filtering,
and clean-kernel notebook execution. CI without the local archive skips the
full-data integration and retains synthetic contract tests.

## Limits and next steps

One seed and capped samples provide bounded development evidence, not full-data
performance or uncertainty intervals. Per-well tables expose heterogeneous
behavior; correlated depths cannot be treated as independent replicates.
Complete-case filtering and the geological label definition restrict applicability.
Do not directly compare this table with earlier full-validation estimates.
Freeze the expanded protocol before final scoring, preserve v1 artifacts, and
finish the ensemble/unsupervised requirements before final conclusions.
