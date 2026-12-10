"""Phase 6 Step 2: threshold policy analysis.

Run from project root:
    python src/phase6_step2_threshold_optimization.py

Thresholds are selected on validation only. Test results are descriptive only.
The selected model is not refitted or overwritten.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve, precision_score, recall_score, f1_score,
    confusion_matrix, average_precision_score, roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "processed" / "fraud_splits"
OUT = ROOT / "outputs" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)


def evaluate(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    f2 = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
    return {
        "threshold": float(threshold), "predicted_fraud": int(pred.sum()),
        "precision": float(p), "recall": float(r), "f1": float(f1), "f2": float(f2),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def main():
    bundle = joblib.load(ROOT / "models" / "selected_fraud_model.joblib")
    model = bundle["estimator"]
    old_threshold = float(bundle["threshold"])
    X_val = pd.read_csv(SPLIT / "X_validation.csv")
    X_test = pd.read_csv(SPLIT / "X_test.csv")
    y_val = pd.read_csv(SPLIT / "y_validation.csv")["class"].astype(int).to_numpy()
    y_test = pd.read_csv(SPLIT / "y_test.csv")["class"].astype(int).to_numpy()
    val_score = model.predict_proba(X_val)[:, 1]
    test_score = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_val, val_score)
    f1_values = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    f2_values = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    f1_idx = int(np.nanargmax(f1_values[:-1]))
    f2_idx = int(np.nanargmax(f2_values[:-1]))
    f1_threshold = float(thresholds[f1_idx])
    f2_threshold = float(thresholds[f2_idx])

    p_mask = precision[:-1] >= 0.40
    p_idx = int(np.argmax(np.where(p_mask, recall[:-1], -1)))
    p40_threshold = float(thresholds[p_idx]) if p_mask.any() else None
    r_mask = recall[:-1] >= 0.50
    r_idx = int(np.argmax(np.where(r_mask, precision[:-1], -1)))
    r50_threshold = float(thresholds[r_idx]) if r_mask.any() else None

    policies = [
        ("existing_phase4_f1", old_threshold),
        ("validation_f1_max", f1_threshold),
        ("validation_f2_max", f2_threshold),
        ("validation_precision_at_least_40pct", p40_threshold),
        ("validation_recall_at_least_50pct", r50_threshold),
    ]
    rows = []
    for name, th in policies:
        if th is None:
            continue
        v = evaluate(y_val, val_score, th)
        t = evaluate(y_test, test_score, th)
        rows.append({
            "policy": name, "threshold": th,
            **{f"validation_{k}": v[k] for k in v if k != "threshold"},
            **{f"test_descriptive_{k}": t[k] for k in t if k != "threshold"},
            "test_pr_auc_unchanged": float(average_precision_score(y_test, test_score)),
            "test_roc_auc_unchanged": float(roc_auc_score(y_test, test_score)),
        })
    pd.DataFrame(rows).to_csv(OUT / "phase6_step2_threshold_policy_comparison_reproduced.csv", index=False)

    summary = {
        "phase": 6, "step": 2, "model_refit": False,
        "selection_data": "validation only",
        "test_used_for_threshold_selection": False,
        "thresholds": {
            "existing_phase4_f1": old_threshold,
            "validation_f1_max": f1_threshold,
            "validation_f2_max": f2_threshold,
            "precision_at_least_40pct": p40_threshold,
            "recall_at_least_50pct": r50_threshold,
        }
    }
    (OUT / "phase6_step2_threshold_reproduction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Threshold policy comparison saved to", OUT)


if __name__ == "__main__":
    main()
