# Project Documentation Index and Reading Order

## Official research scope

This project documents Phases 1–6 of **Fraud Analysis Using ML Algorithms** using the supplied `Purchase_Fraud_Data.csv`. It covers business understanding, data understanding, EDA, cleaning, preprocessing, supervised fraud classification, unsupervised customer segmentation, model evaluation and optimisation. Deployment, hosting, production payment integration and live monitoring are intentionally excluded, in line with the project decision to defer deployment.

## Recommended reading order

| Order | Phase | Main question | Non-technical documentation | Technical documentation / implementation |
|---:|---|---|---|---|
| 1 | Phase 1 – Business and dataset understanding | What problem are we solving and what data do we have? | `Phase_1_Business_Understanding.md` | `Phase_1_Technical_Implementation.md`; `src/data_loader.py`; `src/phase1_dataset_profile.py` |
| 2 | Phase 2 – EDA and cleaning | What patterns and quality issues exist? | `Phase_2_EDA_and_Data_Cleaning.md` | `Phase_2_Technical_Implementation.md`; `src/phase2_eda.py`; `src/data_cleaning.py` |
| 3 | Phase 3 – Preprocessing and feature engineering | How did we prepare leakage-aware modelling data? | `Phase_3_Non_Technical_Documentation.md` | `Phase_3_Technical_Implementation.md`; `src/phase3_preprocessing.py` |
| 4 | Phase 4 – Model development | Which classifiers and clustering algorithms were compared? | `Phase_4_Non_Technical_Documentation.md` | `Phase_4_Technical_Implementation.md`; `src/phase4_advanced_comparison.py` |
| 5 | Phase 5 – Evaluation and interpretation | How well did the selected models perform, and what are the risks? | `Phase_5_Non_Technical_Documentation.md` | `Phase_5_Technical_Implementation.md`; `src/phase5_evaluation.py` |
| 6.1 | Phase 6, Step 1 – Temporal investigation and feature ablation | Is account age contributing to temporal deterioration? | `Phase_6_Step_1_Temporal_Investigation.md` | `Phase_6_Step_1_Technical_Results.md`; `src/phase6_step1_temporal_ablation.py` |
| 6.2 | Phase 6, Step 2 – Threshold optimisation | How does the decision threshold change precision and recall? | `Phase_6_Step_2_Threshold_Optimisation.md` | `Phase_6_Step_2_Technical_Results.md`; `src/phase6_step2_threshold_optimization.py` |
| 6.3 | Phase 6, Step 3 – Class imbalance | Do alternative class-weighting strategies help? | `Phase_6_Step_3_Class_Imbalance.md` | `Phase_6_Step_3_Technical_Results.md`; `src/phase6_step3_class_imbalance.py` |
| 6.4 | Phase 6, Step 4 – LightGBM tuning | Can the backup model be improved? | `Phase_6_Step_4_LightGBM_Optimisation.md` | `Phase_6_Step_4_Technical_Results.md`; `src/phase6_step4_lightgbm_optimization.py` |
| 6.5 | Phase 6, Step 5 – XGBoost tuning | Does a tuned XGBoost candidate generalise better? | `Phase_6_Step_5_XGBoost_Optimisation.md` | `Phase_6_Step_5_Technical_Results.md`; `src/phase6_step5_xgboost_optimization.py` |
| 6.6 | Phase 6, Step 6 – HistGradientBoosting tuning | Does an alternative boosting model improve results? | `Phase_6_Step_6_HistGradientBoosting_Optimisation.md` | `Phase_6_Step_6_Technical_Results.md`; `src/phase6_step6_histgb_optimization.py` |
| 6.7 | Phase 6, Step 7 – Expanding-window validation | Are the findings stable across multiple chronological windows? | `Phase_6_Step_7_Temporal_Validation.md` | `Phase_6_Step_7_Technical_Results.md`; `src/phase6_step7_temporal_validation.py` |
| 6.8 | Phase 6, Step 8 – Probability calibration | Can model scores be interpreted as probabilities? | `Phase_6_Step_8_Probability_Calibration.md` | `Phase_6_Step_8_Technical_Results.md`; `src/phase6_step8_probability_calibration.py` |

## Consolidated research narrative

- `Final_Capstone_Research_and_Model_Decision.md` is the main end-to-end research report. It consolidates the problem, dataset, EDA, preprocessing, model comparisons, evaluation, optimisation and final decisions.
- `Phase_6_Non_Technical_Documentation.md` is the stakeholder-friendly Phase 6 overview.
- `Phase_6_Technical_Implementation.md` explains execution order, reproducibility and safeguards.
- `Phase_6_Final_Model_Decision.md` records the final classifier, backup, threshold and calibration decisions.
- `FINAL_RELEASE_STATUS_AND_DELIVERABLE_CROSSWALK.md` records the status against the original expected capstone deliverables.
- `FINAL_QA_CHECKLIST.md` records the original release validation and its limits.
- `QA_REVIEW_AND_REPAIRS.md` records the subsequent archive inspection, fixes, test results and remaining limitations.

## Environment and deliverables

- `../environment.yml` – Conda environment specification aligned to the recorded notebook runtime.
- `ENVIRONMENT_AND_REPRODUCIBILITY.md` – package compatibility and local verification guidance.
- `../deliverables/Consolidated_Solution_Description.pdf` – consolidated solution report.
- `../deliverables/Expanded_Phase_by_Phase_Technical_Documentation.pdf` and `.docx` – expanded technical project record.
- `../deliverables/Capstone_Technical_Stakeholder_Presentation.pptx` and `.pdf` – final presentation.

## Executable assets

- Main notebook: `notebooks/Final_Fraud_Analysis_Capstone.ipynb`
- Main notebook HTML: `notebooks/Final_Fraud_Analysis_Capstone_Exported.html`
- Phase 6 notebook: `notebooks/Phase_6_Model_Optimisation.ipynb`
- Phase 6 notebook HTML: `notebooks/Phase_6_Model_Optimisation_exported.html`
- Python workflow: `main.py` and modules in `src/`
- Phase 6 experiment outputs: `outputs/phase6/`
- Final model decisions and artifact paths: `models/MODEL_REGISTER.json`

## How to interpret the release

This is a completed research and model-development package, not a production fraud service. The models are research prototypes. The test results are modest, temporal drift is substantial, calibration is experimental, and the operating threshold has not been approved against business costs or alert capacity.
