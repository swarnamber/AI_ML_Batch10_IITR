# Final Release Status and Deliverable Crosswalk

## Overall status

**Research scope (Phases 1–6): complete.** The repository contains the analysis code, notebooks, result tables, model artifacts, technical documentation and stakeholder deliverables.

**Final local reproducibility check: pending.** The project owner should run the tests and full workflow in the target MacBook Conda environment before publishing the repository. This archive review is not a substitute for that local run.

Deployment, hosting, production payment integration, live monitoring and automatic transaction blocking are intentionally out of scope.

## Research completion

| Area | Status | Evidence |
|---|---|---|
| Phase 1 – Business and dataset understanding | Complete | Phase 1 documentation, profile tables and main notebook |
| Phase 2 – EDA and data cleaning | Complete | EDA modules, data-quality outputs and findings |
| Phase 3 – Feature engineering and leakage-aware preprocessing | Complete | Chronological splits, train-only preprocessing and implementation |
| Phase 4 – Classifier and clustering comparison | Complete | Eight classifier benchmarks, clustering comparison and selected artifacts |
| Phase 5 – Evaluation and interpretation | Complete | Frozen test metrics, error analysis, drift, permutation importance and subgroup diagnostics |
| Phase 6 – Model optimisation | Complete for all eight planned experiments | Step 1–8 scripts, notebook, outputs and final decision |
| Final model decision | Complete | CatBoost / tuned LightGBM; BIRCH / diagonal GMM |
| Deployment and production integration | Deferred by project scope | Not a submission blocker for this research capstone |

## Submission deliverables

| Deliverable | Status | Location |
|---|---|---|
| Python implementation | Included | `main.py`, `src/`, `tests/` |
| Phase 1–5 Jupyter notebook | Included | `notebooks/Final_Fraud_Analysis_Capstone.ipynb` |
| Phase 6 optimisation notebook | Included | `notebooks/Phase_6_Model_Optimisation.ipynb` |
| HTML notebook snapshots | Included | `notebooks/*Exported.html` |
| Consolidated research / solution PDF | Included | `deliverables/Consolidated_Solution_Description.pdf` |
| Expanded phase-by-phase technical documentation | Included | `deliverables/Expanded_Phase_by_Phase_Technical_Documentation.pdf` and `.docx` |
| Technical stakeholder presentation | Included | `deliverables/Capstone_Technical_Stakeholder_Presentation.pptx` and `.pdf` |
| Tableau / Power BI dashboard | Not included | Only required if the institution's rubric explicitly requests it; static charts are not represented as an interactive dashboard |
| Local reproducibility verification | Pending | Run the instructions in `README.md` on the project owner's MacBook Conda environment |

## Final research decision

- Fraud classifier: **CatBoost primary**, **tuned LightGBM (`leaves15_lr02`) backup**.
- Customer segmentation: **BIRCH primary**, **diagonal Gaussian Mixture Model backup**.
- Latest expanding-window temporal validation: CatBoost mean PR-AUC **0.368243**; tuned LightGBM **0.367636**. The gap is small and not decisive; CatBoost also has higher mean ROC-AUC.
- Platt calibration remains experimental; no calibrated-score threshold is approved.
- No model is described as production-ready.

## Before publishing to GitHub

1. Create/activate the Conda environment using `environment.yml`, or compare it with the exact environment already used successfully on the MacBook.
2. Run `python -m unittest discover -s tests -v`.
3. Run `python main.py` from the repository root.
4. Run the Phase 6 scripts in the order documented in `README.md`, if a full reproduction of the optimisation phase is required.
5. Confirm generated outputs and selected artifacts are recreated without errors.
6. If the institution requires a dashboard, add and validate it as a separate deliverable.
7. Review dataset attribution and any institution-specific citation requirements before public posting.
