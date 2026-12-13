# Final rubric audit

Owner: Liam Mora. Reviewed December 12, 2026.
Authority: FINAL_PROJECT_GUIDE.txt, reconfirmed against the professor's supplied guide.
Code and experiment revision reviewed: e44cd14 (merged verification checkpoint).

## Conclusion and scope

No missing required algorithm family or blocking correctness issue was identified
in this audit. This is evidence of readiness, not a promise of full marks or a proof
that every possible input and scientific interpretation is error-free. Teaching
quality and the professor's assessment of implementation depth remain judgments.

The full local suite with the audited field archive passed: **259 passed, no skips,
two existing warnings, 179.45 seconds**. Ruff passed. Earlier fresh-copy verification
passed 251 tests with eight explicit field-archive skips, plus locked installation,
package build and smoke checks; see SUBMISSION_VERIFICATION.md. The two local test
warnings concern Starlette/httpx deprecation and Windows notebook event-loop support.

## Rubric evidence

| Category | Points | Evidence reviewed | Assessment |
| --- | ---: | --- | --- |
| Machine-learning package | 30 | Eleven required entries: linear, logistic, neural network, KNN, classification/regression trees, forest, boosting, PCA, k-means, DBSCAN; core loops under src/dsm_project/algorithms/student | Present; custom gradients, split searches, voting, bootstrap/random-feature sampling, residual updates, SVD projection, Lloyd iterations and density expansion reviewed |
| Applied teaching notebooks | 25 | Notebooks 01–08 map all required methods; questions, provenance, features, mathematics, exploration, boundaries, metrics, failures and conclusions; 09 reports frozen outcomes | Present; all nine FORCE notebooks executed in local tests; presentation corrections below improve consistency |
| Testing and correctness | 15 | Analytic affine/stump/vote examples, finite differences, neural update checks, reference comparisons, invalid/unfitted/shape tests, deterministic sampling, clustering boundaries | 259 tests passed; tests assess implementations and evaluation boundaries, not only notebook execution |
| Software engineering and CI | 10 | Push/PR workflow, locked dependencies, build/lint/tests, new-environment verification and committed aggregate integrity | Passed local checks; user reported merged PR checks passing; new presentation changes still need their own CI |
| Documentation/usability | 10 | README goal/install/test/run/data/license/limits; algorithm mapping and API guide; model card and report | Present; corrected Python-version description already merged |
| Data/evaluation/judgment | 5 | Whole-well isolation, preprocessing fit boundaries, shared per-task samples, class imbalance, per-well/rock/support diagnostics and explicit limitations | No boundary violation found; no post-test model changes |
| Git/self-review | 5 | Meaningful feature/merge history, PR descriptions/checks reported by owner, TEAM_OWNERSHIP.md and clean pre-audit working tree | Evidence present; owner final read-through and submission remain |

## Independent numerical and integrity checks

- All original evaluation completion-manifest file hashes match; committed metrics
  and report are byte-identical to those original outputs.
- Original saved model bundle hash matches the completed evaluation record.
- All frozen source/configuration fingerprints still match the training provenance.
- Development and reserved identities are disjoint: 78 and 20 wells.
- Saved prediction identities are unique, belong to reserved wells and match the
  recorded scoring-population hashes.
- Independently recomputed 2,905 numeric values across 420 metric rows from saved
  predictions: row/well accounting, regression errors, confusion counts,
  classification measures and probability losses. Values agree within numerical
  tolerance. This verification did not load models or create new predictions.
- Public estimator method annotation and NumPy-style parameter/return documentation
  checks found no gaps. Dataclass nodes are supporting fitted-state structures.
- A targeted tracked-text scan found no private-key/token patterns, conflict markers
  or machine-specific home paths after inspecting a false positive from the public
  dbGaP URL ending /home/. This is a limited pattern scan, not a universal secret audit.
- No raw archive, virtual environment, model payload, executed review notebook or
  Python cache was found among tracked generated-file candidates.

## Corrections made during this audit

Only notebook prose and audit/checkpoint documentation changed. No code cells,
estimator implementations, parameters, split identities or metric files changed.

1. Added reading-context notes to development notebooks so their historical
   future-work statements do not imply unfinished final evaluation.
2. Clarified PCA matrix dimensions: with axes A_k of shape (k,d), scores are
   Zc A_kᵀ and reconstructed centered observations are scores A_k. The existing
   implementation already follows this convention.
3. Stated predictor units directly in notebooks 01, 06 and 07.
4. Fixed missing spaces in the final-evaluation narrative.

Code-cell equality was checked before/after every notebook edit; notebook schema
validation passed. After editing, eight revised development-notebook structure checks passed,
as did all three final-report checks including clean-kernel execution. The full suite above ran before these prose-only edits.

## Remaining limits and handoff

Neural training reached its prescribed budget without convergence; KNN probability
loss and recall have important failures; rare rock slices have little independent
support. These are disclosed scientific findings, not omitted requirements.
Complete-case reconstruction cannot prove accuracy where DTC is genuinely missing.
Well variability is descriptive, not independent-row confidence intervals.

Merge the audit/presentation checkpoint after CI passes and verify clean main.
Liam should read the final README and notebook 09 and be able to explain the well
split, custom algorithms and main limitations. Follow the submission instructions
announced December 15; the supplied guide requires a repository link and no oral
defense. Preserve original local v2 artifacts. Do not tune or rescore test wells.
