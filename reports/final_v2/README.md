# Frozen final aggregate evidence

These report.json and metrics.csv files are byte-identical copies from the
completed artifacts/force_evaluation/v2 run. MANIFEST.json records their SHA256
and the original completion-manifest hash. Row predictions and serialized models
remain local and ignored. These are aggregate scientific findings, not raw logs.
Well identifiers are public source identifiers, not private/person-level data.

Notebook09 reads these files without training, rescoring or requiring the raw
archive. Its figures and tables therefore remain reproducible from a fresh clone.
The manifest detects accidental changes; it is not a cryptographic signature.
Source/data/model identities and UTC run timestamps are in report.json. See
docs/MODEL_CARD.md and docs/EVALUATION_PLAN.md for interpretation and boundaries.

## Final figures

These figures are derived from the committed aggregates by notebook09.

![Regression errors](figures/regression_metrics.png)

![Paired well differences](figures/well_differences.png)

![Classification metrics](figures/classification_metrics.png)
