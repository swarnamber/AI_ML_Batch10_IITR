# Environment and Reproducibility

## Reference environment

The executed Phase 1–5 notebook records the project owner's Conda interpreter and the following package versions:

| Component | Recorded version |
|---|---:|
| Python | 3.13.9 (Conda interpreter) |
| NumPy | 2.3.5 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| CatBoost | 1.2.10 |
| LightGBM | 4.6.0 |
| XGBoost | 2.1.4 |

The saved scikit-learn estimators were serialized with scikit-learn 1.7.2. The Conda environment file pins this version to avoid the version warnings observed when loading these artifacts under scikit-learn 1.8.0.

## Create the environment

```bash
conda env create -f environment.yml
conda activate fraud-analysis
python -m unittest discover -s tests -v
python main.py
```

On macOS, install OpenMP if the native LightGBM/XGBoost runtime requires it:

```bash
brew install libomp
```

## Capture the exact local environment

After confirming the project runs on the target MacBook, capture the exact environment used for submission:

```bash
conda env export --from-history > environment.local.yml
conda list --explicit > conda-explicit-spec.txt
```

Review the exported file before committing it. Do not commit machine-specific absolute paths, local build prefixes, tokens or unrelated packages from a personal Conda environment.

## Reproducibility notes

- Run `python main.py` first to regenerate the derived Phase 2–5 data and outputs.
- Run the eight Phase 6 scripts in the order listed in the root README.
- Run notebooks from the repository root using the `fraud-analysis` kernel.
- A successful static audit is not a substitute for a full local rerun on the submission machine.
