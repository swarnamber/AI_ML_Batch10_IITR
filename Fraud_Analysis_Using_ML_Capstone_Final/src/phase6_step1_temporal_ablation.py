"""Phase 6 Step 1: temporal diagnostic and CatBoost account-age ablation.

Run from the project root:
    python src/phase6_step1_temporal_ablation.py

The original selected model artifact is loaded for its parameters and threshold,
but it is never overwritten. Test metrics are descriptive only.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "processed" / "fraud_splits"
OUT = ROOT / "outputs" / "phase6"
MODEL_OUT = ROOT / "models" / "experiments" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_OUT.mkdir(parents=True, exist_ok=True)


def metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "records": int(len(y)), "fraud_records": int(np.sum(y)),
        "fraud_prevalence": float(np.mean(y)),
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_f1_threshold(y, score):
    candidates = np.unique(np.r_[
        np.linspace(0.01, 0.99, 197),
        np.quantile(score, np.linspace(0.01, 0.99, 99))
    ])
    f1_values = [f1_score(y, score >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1_values))])


def main():
    bundle = joblib.load(ROOT / "models" / "selected_fraud_model.joblib")
    incumbent = bundle["estimator"]
    original_threshold = float(bundle["threshold"])
    params = incumbent.get_params()

    X_train = pd.read_csv(SPLIT / "X_train.csv")
    X_val = pd.read_csv(SPLIT / "X_validation.csv")
    X_test = pd.read_csv(SPLIT / "X_test.csv")
    y_train = pd.read_csv(SPLIT / "y_train.csv")["class"].astype(int).to_numpy()
    y_val = pd.read_csv(SPLIT / "y_validation.csv")["class"].astype(int).to_numpy()
    y_test = pd.read_csv(SPLIT / "y_test.csv")["class"].astype(int).to_numpy()

    all_features = list(X_train.columns)
    no_age_features = [c for c in all_features if c != "account_age_hours"]

    # Refit the incumbent under the original Phase 4 training/validation protocol.
    full_model = CatBoostClassifier(**params)
    full_model.fit(
        X_train[all_features], y_train,
        eval_set=(X_val[all_features], y_val),
        early_stopping_rounds=45, verbose=False
    )

    # Ablation A: same early-stopping protocol, with account age removed.
    no_age_early = CatBoostClassifier(**params)
    no_age_early.fit(
        X_train[no_age_features], y_train,
        eval_set=(X_val[no_age_features], y_val),
        early_stopping_rounds=45, verbose=False
    )

    # Ablation B: fixed tree budget matching the incumbent's retained tree count.
    fixed_params = dict(params)
    fixed_params["iterations"] = int(full_model.tree_count_)
    no_age_fixed = CatBoostClassifier(**fixed_params)
    no_age_fixed.fit(X_train[no_age_features], y_train, verbose=False)

    rows = []
    models = [
        ("incumbent_reproduced", full_model, all_features),
        ("without_account_age_early_stopping", no_age_early, no_age_features),
        ("without_account_age_fixed_tree_budget", no_age_fixed, no_age_features),
    ]
    for name, model, features in models:
        val_score = model.predict_proba(X_val[features])[:, 1]
        test_score = model.predict_proba(X_test[features])[:, 1]
        threshold = best_f1_threshold(y_val, val_score)
        for split_name, y, score in [
            ("validation", y_val, val_score),
            ("test_descriptive_only", y_test, test_score),
        ]:
            row = {
                "experiment": name, "split": split_name,
                "tree_count": int(model.tree_count_),
                "validation_selected_threshold": threshold,
                "threshold_used": threshold,
                **metrics(y, score, threshold),
            }
            rows.append(row)
        if name != "incumbent_reproduced":
            joblib.dump(model, MODEL_OUT / f"{name}.joblib")

    pd.DataFrame(rows).to_csv(OUT / "phase6_step1_catboost_ablation_metrics_reproduced.csv", index=False)
    pd.DataFrame({
        "feature": all_features,
        "importance": full_model.get_feature_importance()
    }).sort_values("importance", ascending=False).to_csv(
        OUT / "phase6_step1_catboost_feature_importance_reproduced.csv", index=False
    )

    # Save split prevalence and account-age distribution summary.
    split_rows = []
    for name in ["train", "validation", "test"]:
        d = pd.read_csv(SPLIT / f"{name}_engineered.csv", parse_dates=["purchase_time"])
        split_rows.append({
            "split": name, "records": len(d), "fraud_records": int(d["class"].sum()),
            "fraud_prevalence": float(d["class"].mean()),
            "start_purchase_time": str(d.purchase_time.min()),
            "end_purchase_time": str(d.purchase_time.max()),
            "account_age_mean_hours": float(d.account_age_hours.mean()),
            "account_age_median_hours": float(d.account_age_hours.median()),
            "device_prior_mean": float(d.device_prior_transaction_count.mean()),
            "ip_prior_mean": float(d.ip_prior_transaction_count.mean()),
            "ip_prior_nonzero_records": int((d.ip_prior_transaction_count > 0).sum()),
        })
    pd.DataFrame(split_rows).to_csv(
        OUT / "phase6_step1_temporal_split_diagnostics_reproduced.csv", index=False
    )

    summary = {
        "phase": 6, "step": 1,
        "purpose": "chronological performance diagnosis and CatBoost account_age_hours ablation",
        "original_selected_model_artifact_overwritten": False,
        "original_threshold": original_threshold,
        "test_used_for_model_or_threshold_selection": False,
        "note": "Test metrics are descriptive only; all thresholds are selected on validation.",
        "models": [r for r in rows],
    }
    (OUT / "phase6_step1_reproduction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Phase 6 Step 1 experiment completed.")
    print(f"Results: {OUT}")


if __name__ == "__main__":
    main()
