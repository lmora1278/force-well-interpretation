> Final rubric-by-rubric review: [FINAL_RUBRIC_AUDIT.md](FINAL_RUBRIC_AUDIT.md).
> All 259 local tests passed with the field archive; earlier action lists below
> are retained as historical checkpoints.

> Submission verification update, December 12: final evaluation, notebook 09,
> model card, aggregate evidence and fresh-copy verification are complete.
> Fresh-copy test result: 251 passed, 8 skipped, 2 warnings in 100.63 seconds. See [verification record](SUBMISSION_VERIFICATION.md).
> Earlier action lists below are historical; remaining work is the documentation
> merge, final clean-main check and repository-link submission.

> Final-results update, December 12: expanded-v2 was frozen and merged at
> f7f0b22; v2 models were built and reserved scoring completed once. Notebook09,
> MODEL_CARD.md and reports/final_v2 now record the results. The pre-score action
> list below is historical where superseded. Remaining submission work is final
> readability/claim review, fresh-clone verification, CI and clean-main submission.

# Final submission requirements audit

Reviewed December 12, 2026. Owner: Liam Mora.
Authority: FINAL_PROJECT_GUIDE.txt (100-point final rubric). This replaces the
November template-led checklist; historical experiment results remain unchanged.
No score or grade is guaranteed by this audit.

## Evidence by rubric category

| Category | Points | Evidence inspected | Remaining work |
| --- | ---: | --- | --- |
| ML package | 30 | All eleven listed algorithm entries have custom core behavior under algorithms/student; public estimator methods have type annotations and NumPy-style parameter/return documentation | 252-test full suite passed after audit changes |
| Applied notebooks | 25 | 01–08 map all methods in root README; include scientific questions, feature definitions, mathematical explanations, development evaluation and limitations | Final results narrative after frozen evaluation; final presentation/readability review |
| Testing | 15 | Analytic/reference/gradient tests, invalid input, shape, failed-refit, seeded behavior and notebook checks | 252 passed; final-revision rerun still required after evaluation changes |
| Engineering/CI | 10 | Locked environment, pinned Python, package build; quality workflow now covers every branch push and PR; synthetic/structure checks work without archive | Fresh-clone verification at final committed revision, CI results |
| Documentation | 10 | README now gives installation, data acquisition, method mapping, API organization and limitations; dataset card and ownership updated | Final evaluated artifact identity/model-card findings; remove obsolete submission claims |
| Evaluation/judgment | 5 | Whole-well boundaries, training-only preprocessing, class imbalance, well/rock diagnostics, fixed sensitivity studies | Revised final evaluation protocol, new artifacts and untouched reserved scoring |
| Git/self-review | 5 | Meaningful feature commits/PRs and reported checks; solo ownership record | Final self-review, no conflicts, clean status and submission link |

## Findings addressed in this milestone

1. Root README and data README still described template/setup work. Replaced
   them with the actual FORCE methods, notebooks, setup and scientific boundaries.
2. Package metadata retained generic team identity. Updated author and description.
3. Linear/logistic/regression-tree public methods lacked complete type hints and
   NumPy-style docstrings. Completed them without changing optimization or splits.
4. Linear/logistic controls could raise incidental TypeError for strings/None or
   accept boolean numeric controls. They now raise explicit ValueError; regression
   tests verify failed fits clear state and invalid prediction thresholds fail.
5. Quality CI was restricted to main pushes. It now also checks feature pushes;
   PR checks and container path filters are retained.
6. Notebook introduction and ownership record were still generic template prompts.
   Replaced them with current reading order, scope and concrete solo decisions.

The estimator API audit inspected each public method in algorithms/student for
argument/return hints and parameter/return sections; no remaining gaps were found
in that check. This checks documentation coverage, not mathematical correctness.
Numerical/reference tests remain the substantive correctness evidence.

A tracked-text scan found no common absolute user paths (Windows Users, macOS
Users or Linux home). This limited scan is not a credential-security guarantee.
Do not commit environments, raw archives or generated model bundles. No existing
local data, historical model bundles or course source files were deleted.

## Evaluation amendment prepared December 12

EVALUATION_PLAN.md and the final runners now specify expanded-v2 with seven
regressors and five classifiers. This preparation must be committed and merged
before final artifact creation or reserved scoring.
The old v1 bundle is preserved historical evidence, not the final submission model.
No final-results directory was observed in the local artifacts inventory during
this audit. No reserved scoring was performed in this milestone.

The expanded record now fixes:

- Fixed final regression/classification candidates and their exact parameters.
- Primary demonstration choice based only on development evidence; preserve all
  comparison results and failure cases. Do not choose a winner on final scores.
- Identical per-task training samples and an explicit scoring population/budget
  for expensive KNN inference; no silent sampled/full-population comparisons.
- Iterative convergence policy, particularly the finite-budget neural network.
- Fixed metrics, well/rock summaries, support diagnostics and artifact version.
- Custom PCA in any final PCA pipeline; clustering may remain development-only.

After synthetic verification and merge, save a new immutable
bundle, score the reserved wells and write the final results notebook/model card.
Do not weaken source-integrity checks to load obsolete artifacts.

## Submission finish sequence

1. Merge this audit after checks pass.
2. Commit expanded evaluation freeze and aligned runner tests before reserved scoring.
3. Produce final artifacts, metrics, well-level variability and scientific conclusions.
4. Review all deliverables for current status, coherent claims and reproducibility.
5. Verify a fresh clone at the final revision, with locked installation and tests;
   separately verify the full-data notebooks using the documented archive.
6. Confirm final CI and clean main, then submit the repository link by the user's
   Monday-midnight target. The supplied guide states December 15 and no oral defense.

The explicit final rubric does not list API/UI deployment, monitoring exercises
or an oral presentation. Inherited examples, notebook00 and template guides are
clearly identified references, not unfinished FORCE scientific deliverables.
Do not count their smoke outputs as FORCE evaluation. Any cleanup must preserve
licenses, useful reference provenance and the user's local data/artifacts.

## Local verification record

252 tests passed in 192 seconds, including full-data notebook execution. Ruff,
source/wheel build and system smoke test passed. Two existing test warnings and
the existing uv/backend version-range build warning remain. This was the current
local environment, not a fresh-clone verification or proof of remote CI success.
