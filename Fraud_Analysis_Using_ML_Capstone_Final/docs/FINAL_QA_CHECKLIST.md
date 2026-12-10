# Final Research Release QA Checklist

## Repository contents

- [x] Supplied raw CSV included under `data/raw/`.
- [x] Phase 1–5 workflow modules and eight Phase 6 optimisation scripts included.
- [x] Phase 1–5 and Phase 6 Jupyter notebooks included.
- [x] HTML notebook snapshots regenerated from cleaned notebooks.
- [x] Phase-wise technical and non-technical documentation included.
- [x] Consolidated report, expanded technical documentation and stakeholder presentation included under `deliverables/`.
- [x] Selected and backup classifier / clustering artifacts included.
- [x] Phase 6 experimental candidate artifacts retained where required by the scripts or model register.
- [x] Result tables, figures, model register and release manifest included.
- [x] Machine-specific environments, caches, macOS metadata, duplicate backup outputs and bulky generated intermediate datasets excluded.

## Archive review checks

- [x] ZIP integrity validation passed.
- [x] 20 Python source files passed syntax compilation.
- [x] Both notebooks parsed; code cells passed syntax parsing.
- [x] 11 automated unit tests passed in the archive-review runtime.
- [x] Source dataset and earlier processed-output row counts were reconciled before generated intermediate data was removed from the GitHub-ready package.
- [x] Model register artifact paths and selected artifacts were checked.
- [x] Phase 4 and Phase 6 final comparison documents were reconciled to the latest result tables.
- [x] Machine-specific absolute paths were removed from notebook execution outputs; notebooks were cleared of stale execution output.

## Final model decisions

- [x] Fraud classifier: CatBoost primary; tuned LightGBM (`leaves15_lr02`) backup.
- [x] Customer clustering: BIRCH primary; diagonal GMM backup.
- [x] Latest Step 7 temporal-validation metrics aligned across summary, model register, final comparison CSV, decision document and Phase 6 notebook.
- [x] Platt calibration labelled experimental; no calibrated-score threshold assigned.
- [x] Deployment and production integration clearly marked out of scope.

## Local verification still required

- [ ] Create or activate the target MacBook Conda environment using `environment.yml` or the already-working local environment.
- [ ] Run `python -m unittest discover -s tests -v`.
- [ ] Run `python main.py` from the repository root.
- [ ] Run Phase 6 scripts in the documented order if full Phase 6 reproduction is required.
- [ ] Confirm generated datasets, result tables and selected artifacts are recreated successfully.
- [ ] Export the exact Conda environment used for the successful final run if the evaluator expects an environment lockfile.
- [ ] Confirm whether the institution explicitly requires a Tableau / Power BI dashboard.

## Important limitation

The complete `python main.py` workflow was not independently rerun as one final command during this archive review. The archive audit and unit tests passed, but the final reproducibility confirmation must be performed on the project owner's MacBook Conda environment. See `QA_REVIEW_AND_REPAIRS.md` and `ENVIRONMENT_AND_REPRODUCIBILITY.md`.
