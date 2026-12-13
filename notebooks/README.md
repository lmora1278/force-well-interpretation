# FORCE applied notebooks

Read numbered notebooks 01–09 as the project narrative. The root README maps
every required algorithm to an implementation and notebook. Use DSM Project,
acquire the audited archive, then restart and run all cells. Individual notebooks
run independently. Most committed outputs are cleared; aggregate results are
recorded in docs/ and executed review copies remain under ignored artifacts/.

Notebook00 and examples/ are inherited teaching references, not completed FORCE
investigations. The current grading authority is docs/FINAL_PROJECT_GUIDE.txt.

## FORCE regression study

Open 01-sonic-regression.ipynb with the DSM Project kernel. Saved outputs show the development analysis. Full reruns require the audited archive in data/local/force-train.zip. The 20 final-test wells remain excluded. See docs/LINEAR_REGRESSION.md for the method and reproduction steps.

## FORCE sandstone classification study

Open 02-sandstone-classification.ipynb with the DSM Project kernel. It explains class imbalance, convergence, confusion patterns, threshold trade-offs and per-well variation. Run all cells with the audited local archive available. Committed outputs are cleared per the notebook standard; an executed review copy is saved locally under artifacts/force_logistic/02-sandstone-classification.executed.ipynb. The primary threshold remains 0.5 and final-test wells remain excluded.

## FORCE tree comparison

03-tree-comparison.ipynb compares the shallow tree, linear regression and mean baseline on development wells. It covers complexity selection, residuals, per-well failures and extrapolation. Outputs are cleared; the executed review copy is local under artifacts/force_tree/.

## FORCE PCA representation

04-pca-representation.ipynb examines standardized measurement redundancy, two-axis visualization, reconstruction loss and downstream sonic prediction. PCA fits training predictors only. Outputs are cleared; the executed review copy is local under artifacts/force_pca/.

## FORCE robustness study

05-robustness-analysis.ipynb compares fixed models across five overlapping whole-well development splits, with per-well and rock-type failures, eligibility coverage, and sandstone-screening limits. No final-test scoring or retuning occurs. Outputs are cleared; the executed review copy and figures are local under artifacts/force_robustness/.


## FORCE classification comparison

06-classification-comparison.ipynb compares logistic regression, a Gini tree,
KNN and a small neural network on identical capped development samples. It
explains the methods, ranking/threshold metrics, probability failures and
well-level variation. Committed outputs are cleared; a verified executed copy
is local under artifacts/force_classification/. See docs/CLASSIFICATION_COMPARISON.md.


## FORCE regression ensembles

07-regression-ensembles.ipynb compares custom forest and residual boosting with
single-tree, linear and mean baselines on identical capped development rows.
It covers ensemble mathematics, stage curves, member averaging, residuals and
per-well failures. Outputs are cleared; the executed review copy is local under
artifacts/force_ensembles/. See docs/ENSEMBLE_COMPARISON.md for recorded results.

## Measurement clustering

`08-measurement-clusters.ipynb` applies custom k-means and DBSCAN to bounded
training measurements, with custom PCA visualization, sensitivity, label audits
and limitations. Notebook 04 now also uses custom CenteredPCA.

## Final held-out evaluation

09-final-evaluation.ipynb reads committed checksummed aggregate evidence, so it
runs without the raw FORCE archive and never fits or rescores models. It reports
all frozen candidates, coverage, well/rock failures and the final scientific
conclusions. Executed copy and figures: artifacts/final_reporting/.
