# QA Review and Release Preparation

## Archive inspection

The latest uploaded ZIP passed ZIP integrity validation. The review covered the project source, notebooks, raw and processed data, result tables, saved model artifacts, documentation and automated tests.

## Research and code checks

- 20 Python source files compiled successfully during the archive audit.
- Both notebooks parsed successfully; all code cells passed syntax parsing.
- 11 automated unit tests passed in the archive audit environment.
- Raw dataset: 151,112 rows × 12 columns.
- Processed Phase 2 and Phase 3 datasets and chronological split row counts reconciled to the source population.
- The full-population BIRCH assignment file contains 151,112 records.
- Model register artifact paths were checked against the archive.
- Selected CatBoost, LightGBM, BIRCH and diagonal GMM artifacts were loadable in the audit environment, with a scikit-learn version warning for estimators saved under 1.7.2 when loaded under 1.8.0.

## Research result reconciliation

The latest `phase6_step7_temporal_validation_fold_results.csv` and `phase6_step7_temporal_validation_summary.json` are treated as the source of truth for the final multi-window model comparison. The final comparison CSV, model register, decision JSON, final model decision document, README and Phase 6 notebook summary have been aligned to these latest fold results.

Latest temporal validation:
- CatBoost mean PR-AUC: 0.368243; mean ROC-AUC: 0.751643.
- Tuned LightGBM mean PR-AUC: 0.367636; mean ROC-AUC: 0.746461.
- Tuned HistGradientBoosting mean PR-AUC: 0.362239.
- Tuned XGBoost mean PR-AUC: 0.355625.

CatBoost remains the primary classifier; tuned LightGBM remains the backup. The very small CatBoost/LightGBM PR-AUC difference is not decisive.

Phase 4 narrative tables were reconciled to the latest Phase 4 classifier and clustering comparison CSVs. The selected CatBoost and BIRCH models remain unchanged.

## Environment and reproducibility caveat

The archived `.venv` and macOS metadata are not part of the release. The previous `requirements.txt` referenced a Python 3.9 / scikit-learn 1.6.1 environment, while the serialized scikit-learn artifacts report training version 1.7.2. The archive's QA note also records a separate QA runtime using Python 3.13.5 / scikit-learn 1.8.0.

The release now provides a Conda-first `environment.yml` with scikit-learn 1.7.2 to align with the serialized artifacts. This is a recommended reproducibility baseline, not a claim that the project has already been rerun on the project owner's MacBook. The owner must run the tests and workflow in the target Conda environment before submission. If the already-working local environment differs, export its exact package specification and reconcile it with the saved model artifacts rather than blindly replacing working packages.

## Release cleanup

The GitHub-ready source release excludes:
- `.venv`, other virtual environments and Conda environment directories;
- `__MACOSX`, `.DS_Store`, Python bytecode and notebook caches;
- duplicate `outputs_backup_before_mac_qa` content;
- generated intermediate datasets that are recreated by `python main.py`;
- redundant large comparator model artifacts not required for the final model register.

The raw supplied dataset, final selected/backup artifacts, experiment artifacts, result tables, notebooks and deliverables are retained.

## Scope and limitations

This remains a research prototype, not a production fraud service. The chronological test performance is modest, the dataset exhibits substantial prevalence and account-age drift, calibration has not been validated on future periods, and the threshold is not business-approved. Deployment, hosting, production integration and live monitoring remain out of scope.
