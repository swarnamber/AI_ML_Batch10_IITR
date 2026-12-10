# Final Research Release Notes

## Release identity

- Project: Fraud Analysis Using ML Algorithms
- Release: GitHub-ready research repository, Phases 1–6
- Data source: supplied `Purchase_Fraud_Data.csv` only
- Deployment status: intentionally deferred / excluded

## Contents

This release includes the raw dataset, Python implementation, unit tests, Phase 1–5 and Phase 6 notebooks, regenerated HTML notebook snapshots, phase-wise technical and non-technical documentation, experiment result tables, selected model artifacts, model register, consolidated PDF report, expanded technical documentation (PDF/DOCX), and stakeholder presentation (PPTX/PDF).

Generated intermediate datasets and machine-specific environments are excluded to keep the repository portable and suitable for GitHub. Run `python main.py` to regenerate Phase 2–5 processed data and outputs before running Phase 6 scripts.

## Final research decisions

- Fraud classifier primary: **CatBoost**.
- Fraud classifier backup: **tuned LightGBM (`leaves15_lr02`)**.
- Customer segmentation primary: **BIRCH**.
- Customer segmentation backup: **diagonal Gaussian Mixture Model**.
- CatBoost reference threshold: **0.5334158441**, selected on validation data using F1; not production-approved.
- Platt calibration: experimental only; no calibrated-score classification threshold is assigned.

Latest three-fold expanding-window temporal validation gives CatBoost mean PR-AUC 0.368243 and tuned LightGBM 0.367636. CatBoost also has higher mean ROC-AUC (0.751643 vs 0.746461). The PR-AUC gap is small relative to fold-to-fold variation, so there is no decisive separation; CatBoost remains primary and tuned LightGBM remains backup.

## Important results and limitations

- The final chronological test set contains 3.229% fraud, compared with 11.892% in training.
- CatBoost test results at the original reference threshold: precision 0.2285, recall 0.1995, F1 0.2130, ROC-AUC 0.6717 and PR-AUC 0.1255.
- Account-age train-to-test PSI is approximately 4.3718.
- All four leading classifiers decline across later expanding chronological validation windows.
- Platt scaling improves Brier score and log loss on the available test period, but does not improve ranking metrics or establish calibration stability on future data.
- Clustering is exploratory and is not a fraud classifier.
- The models are research prototypes, not production-ready systems.

## Quality assurance performed in this archive review

- ZIP integrity validation passed.
- 20 Python source files passed syntax compilation.
- Both notebooks parsed successfully; their code cells passed syntax parsing.
- 11 automated unit tests passed in the audit runtime.
- Dataset and processed-output row counts were reconciled during archive review.
- Selected model artifacts and model-register paths were inspected.
- Phase 4 and Phase 6 final comparison documents were reconciled to the latest output tables.
- Both notebooks were cleaned of stale execution output and machine-specific absolute paths; HTML snapshots were regenerated.

The complete `python main.py` workflow was not independently rerun as one final command in this archive-review session. The project owner must run the tests and workflow in the target MacBook Conda environment before formal submission.

## Not included / not claimed

- No live or hosted application.
- No production payment integration or automatic transaction blocking.
- No production monitoring or alerting.
- No Tableau or Power BI workbook. Add one only if explicitly required by the institution's rubric.
- No claim that the model is production-ready or that aspirational performance targets have been achieved.
