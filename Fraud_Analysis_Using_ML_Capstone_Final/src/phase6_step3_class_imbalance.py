"""Phase 6 Step 3: class imbalance strategy comparison.

Run from project root:
    python src/phase6_step3_class_imbalance.py

Candidates use the same chronological splits. Thresholds are selected on
validation only. Test metrics are descriptive and do not select a candidate.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, precision_recall_curve
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "processed" / "fraud_splits"
OUT = ROOT / "outputs" / "phase6"
MODEL_OUT = ROOT / "models" / "experiments" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_OUT.mkdir(parents=True, exist_ok=True)


def evaluate(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    f2 = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
    return {
        "precision": float(p), "recall": float(r), "f1": float(f1), "f2": float(f2),
        "predicted_fraud": int(pred.sum()), "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
    }


def thresholds_for_validation(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    f2 = 5 * p * r / np.maximum(4 * p + r, 1e-12)
    i1 = int(np.nanargmax(f1[:-1]))
    i2 = int(np.nanargmax(f2[:-1]))
    return float(t[i1]), float(t[i2])


def main():
    bundle = joblib.load(ROOT / "models" / "selected_fraud_model.joblib")
    base_params = bundle["estimator"].get_params()
    X_train = pd.read_csv(SPLIT / "X_train.csv")
    X_val = pd.read_csv(SPLIT / "X_validation.csv")
    X_test = pd.read_csv(SPLIT / "X_test.csv")
    y_train = pd.read_csv(SPLIT / "y_train.csv")["class"].astype(int).to_numpy()
    y_val = pd.read_csv(SPLIT / "y_validation.csv")["class"].astype(int).to_numpy()
    y_test = pd.read_csv(SPLIT / "y_test.csv")["class"].astype(int).to_numpy()

    candidates = {}
    for policy in ["none", "Balanced", "SqrtBalanced"]:
        params = dict(base_params)
        params["auto_class_weights"] = None if policy == "none" else policy
        candidates[f"CatBoost_{policy}"] = CatBoostClassifier(**params)

    for policy in ["none", "balanced"]:
        candidates[f"LightGBM_{policy}"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.025, num_leaves=31, max_depth=-1,
            min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2, class_weight=None if policy == "none" else "balanced",
            verbosity=-1, n_jobs=4, random_state=42
        )

    rows = []
    for name, model in candidates.items():
        if name.startswith("CatBoost"):
            model.fit(X_train, y_train, eval_set=(X_val, y_val),
                      early_stopping_rounds=45, verbose=False)
        else:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                      callbacks=[early_stopping(70, verbose=False), log_evaluation(0)])
        val_score = model.predict_proba(X_val)[:, 1]
        test_score = model.predict_proba(X_test)[:, 1]
        f1_threshold, f2_threshold = thresholds_for_validation(y_val, val_score)
        for policy, threshold in [
            ("validation_f1_max", f1_threshold),
            ("validation_f2_max", f2_threshold),
        ]:
            vm = evaluate(y_val, val_score, threshold)
            tm = evaluate(y_test, test_score, threshold)
            rows.append({
                "model": name, "threshold_policy": policy, "threshold": threshold,
                "tree_count": int(getattr(model, "tree_count_", getattr(model, "n_estimators_", 0))),
                "validation_pr_auc": float(average_precision_score(y_val, val_score)),
                "validation_roc_auc": float(roc_auc_score(y_val, val_score)),
                **{f"validation_{k}": v for k, v in vm.items()},
                "test_pr_auc_descriptive": float(average_precision_score(y_test, test_score)),
                "test_roc_auc_descriptive": float(roc_auc_score(y_test, test_score)),
                **{f"test_descriptive_{k}": v for k, v in tm.items()},
            })
        joblib.dump(model, MODEL_OUT / f"{name.lower()}_class_imbalance_experiment.joblib")

    pd.DataFrame(rows).to_csv(OUT / "phase6_step3_class_imbalance_comparison_reproduced.csv", index=False)
    (OUT / "phase6_step3_reproduction_summary.json").write_text(
        json.dumps({
            "phase": 6, "step": 3,
            "selection_data": "validation only",
            "test_used_for_selection": False,
            "candidates": list(candidates),
        }, indent=2), encoding="utf-8"
    )
    print("Class imbalance comparison saved to", OUT)


if __name__ == "__main__":
    main()
