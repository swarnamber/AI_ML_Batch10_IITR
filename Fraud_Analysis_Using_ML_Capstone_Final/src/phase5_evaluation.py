"""Phase 5: evaluation, interpretation, error analysis and robustness checks.

The selected model and threshold are frozen from Phase 4. Validation data is
used for model interpretation and threshold diagnostics; the chronological
held-out test set is used for one final evaluation at the frozen threshold.
"""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, log_loss, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42


def _metrics(y_true, probabilities, threshold):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "records": int(len(y)),
        "fraud_records": int(y.sum()),
        "fraud_prevalence": float(y.mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc_average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "predicted_fraud": int(pred.sum()),
    }


def _save_confusion_matrix(metrics, path):
    matrix = np.array([[metrics["true_negative"], metrics["false_positive"]],
                       [metrics["false_negative"], metrics["true_positive"]]])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(matrix)
    ax.set_title("Phase 5 – Frozen-threshold test confusion matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks([0, 1], ["Regular", "Fraud"])
    ax.set_yticks([0, 1], ["Regular", "Fraud"])
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, f"{value:,}", ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_roc_pr_curves(y, probabilities, figures):
    fpr, tpr, _ = roc_curve(y, probabilities)
    precision, recall, _ = precision_recall_curve(y, probabilities)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y, probabilities):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="No-skill reference")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve – chronological test set")
    ax.legend()
    fig.tight_layout(); fig.savefig(figures / "phase5_test_roc_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(recall, precision, label=f"Average precision = {average_precision_score(y, probabilities):.3f}")
    ax.axhline(float(np.mean(y)), linestyle="--", label=f"Fraud prevalence = {np.mean(y):.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve – chronological test set")
    ax.legend()
    fig.tight_layout(); fig.savefig(figures / "phase5_test_precision_recall_curve.png", dpi=160); plt.close(fig)


def _categorical_stability_index(reference, current):
    ref = pd.Series(reference).fillna("<MISSING>").astype(str)
    cur = pd.Series(current).fillna("<MISSING>").astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_pct = ref.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_pct = cur.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy(dtype=float)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _population_stability_index(reference, current, bins=10):
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run_phase5(project_root, permutation_sample_size=2500, permutation_repeats=3):
    root = Path(project_root)
    split_dir = root / "data" / "processed" / "fraud_splits"
    out = root / "outputs"
    tables, figures, reports = out / "tables", out / "figures", out / "reports"
    for folder in (tables, figures, reports):
        folder.mkdir(parents=True, exist_ok=True)

    # Load the exact Phase 4 model bundle; do not refit or retune it here.
    bundle = joblib.load(root / "models" / "selected_fraud_model.joblib")
    model = bundle["estimator"]
    threshold = float(bundle["threshold"])
    model_name = str(bundle["model_name"])

    X_val = pd.read_csv(split_dir / "X_validation.csv")
    y_val = pd.read_csv(split_dir / "y_validation.csv")["class"].astype(int)
    X_test = pd.read_csv(split_dir / "X_test.csv")
    y_test = pd.read_csv(split_dir / "y_test.csv")["class"].astype(int)
    test_detail = pd.read_csv(split_dir / "test_engineered.csv")
    train_detail = pd.read_csv(split_dir / "train_engineered.csv")
    val_detail = pd.read_csv(split_dir / "validation_engineered.csv")

    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    validation_metrics = _metrics(y_val, val_prob, threshold)
    test_metrics = _metrics(y_test, test_prob, threshold)
    pd.DataFrame([validation_metrics]).to_csv(tables / "phase5_validation_metrics_frozen_threshold.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(tables / "phase5_test_metrics_frozen_threshold.csv", index=False)
    _save_confusion_matrix(test_metrics, figures / "phase5_test_confusion_matrix.png")
    _save_roc_pr_curves(y_test, test_prob, figures)

    # Threshold trade-off is diagnostic on validation only. The frozen threshold
    # remains the Phase 4 validation-selected threshold for the test evaluation.
    threshold_rows = []
    for t in np.arange(0.05, 0.951, 0.025):
        row = _metrics(y_val, val_prob, float(t))
        threshold_rows.append(row)
    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(tables / "phase5_validation_threshold_tradeoff.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(threshold_table.threshold, threshold_table.precision, label="Precision")
    ax.plot(threshold_table.threshold, threshold_table.recall, label="Recall")
    ax.plot(threshold_table.threshold, threshold_table.f1, label="F1")
    ax.axvline(threshold, linestyle="--", label=f"Frozen threshold = {threshold:.3f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Validation threshold trade-off")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "phase5_validation_threshold_tradeoff.png", dpi=160); plt.close(fig)

    # Probability calibration is evaluated on test, without recalibrating on it.
    fraction_positive, mean_predicted = calibration_curve(y_test, test_prob, n_bins=10, strategy="quantile")
    calibration_table = pd.DataFrame({"mean_predicted_probability": mean_predicted,
                                      "observed_fraud_fraction": fraction_positive})
    calibration_table.to_csv(tables / "phase5_test_calibration_bins.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_predicted, fraction_positive, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraud fraction", title="Probability calibration – test set")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "phase5_test_calibration.png", dpi=160); plt.close(fig)

    # Permutation importance on validation only; this does not use test outcomes.
    rng = np.random.default_rng(RANDOM_STATE)
    n = min(permutation_sample_size, len(X_val))
    ix = rng.choice(len(X_val), size=n, replace=False)
    # Manual permutation importance avoids estimator-tag compatibility issues
    # across CatBoost and scikit-learn versions.
    X_perm_base = X_val.iloc[ix].copy()
    y_perm = y_val.iloc[ix].to_numpy()
    baseline_ap = average_precision_score(y_perm, model.predict_proba(X_perm_base)[:, 1])
    rng_perm = np.random.default_rng(RANDOM_STATE)
    importance_values = []
    for column in X_perm_base.columns:
        decreases = []
        original = X_perm_base[column].to_numpy(copy=True)
        for _ in range(permutation_repeats):
            permuted = X_perm_base.copy()
            shuffled = original.copy()
            rng_perm.shuffle(shuffled)
            permuted[column] = shuffled
            permuted_ap = average_precision_score(y_perm, model.predict_proba(permuted)[:, 1])
            decreases.append(baseline_ap - permuted_ap)
        importance_values.append({
            "feature": column,
            "importance_mean": float(np.mean(decreases)),
            "importance_std": float(np.std(decreases, ddof=1)) if len(decreases) > 1 else 0.0,
        })
    importance_table = pd.DataFrame(importance_values).sort_values(
        "importance_mean", ascending=False
    )
    importance_table.to_csv(tables / "phase5_validation_permutation_importance.csv", index=False)
    top = importance_table.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.feature, top.importance_mean, xerr=top.importance_std)
    ax.set(xlabel="Decrease in validation average precision", title="Permutation importance – validation sample")
    fig.tight_layout(); fig.savefig(figures / "phase5_validation_permutation_importance.png", dpi=160); plt.close(fig)

    # Error analysis is aggregated to avoid exporting individual identifiers.
    test_predictions = (test_prob >= threshold).astype(int)
    error_frame = test_detail[["class", "source", "browser", "category", "sex"]].copy()
    error_frame["predicted_class"] = test_predictions
    error_frame["error_type"] = np.select(
        [(error_frame["class"] == 1) & (error_frame["predicted_class"] == 1),
         (error_frame["class"] == 0) & (error_frame["predicted_class"] == 1),
         (error_frame["class"] == 1) & (error_frame["predicted_class"] == 0)],
        ["true_positive", "false_positive", "false_negative"], default="true_negative")
    for group_col in ["source", "browser", "category"]:
        grouped = error_frame.groupby(group_col, dropna=False).agg(
            records=("class", "size"), fraud_records=("class", "sum"),
            predicted_fraud=("predicted_class", "sum"),
            false_positives=("error_type", lambda s: int((s == "false_positive").sum())),
            false_negatives=("error_type", lambda s: int((s == "false_negative").sum())),
        ).reset_index()
        grouped["fraud_prevalence"] = grouped.fraud_records / grouped.records
        grouped.to_csv(tables / f"phase5_error_analysis_by_{group_col}.csv", index=False)

    # Sensitive attribute is not a model input. This is a diagnostic audit only;
    # small groups are suppressed to avoid unstable comparisons.
    fairness_rows = []
    for group, subset in error_frame.groupby("sex", dropna=False):
        if len(subset) < 100:
            continue
        idx = subset.index.to_numpy()
        positions = error_frame.index.get_indexer(idx)
        y_group = y_test.iloc[positions].to_numpy()
        p_group = test_predictions[positions]
        tp = int(((y_group == 1) & (p_group == 1)).sum())
        fp = int(((y_group == 0) & (p_group == 1)).sum())
        fn = int(((y_group == 1) & (p_group == 0)).sum())
        fairness_rows.append({"sex_group": "Unknown" if pd.isna(group) else str(group), "records": int(len(subset)),
                              "fraud_records": int(y_group.sum()),
                              "precision": float(precision_score(y_group, p_group, zero_division=0)),
                              "recall": float(recall_score(y_group, p_group, zero_division=0)),
                              "false_positive_rate": float(fp / max(1, (y_group == 0).sum())),
                              "false_negative_rate": float(fn / max(1, (y_group == 1).sum())),
                              "true_positives": tp, "false_positives": fp, "false_negatives": fn})
    pd.DataFrame(fairness_rows).to_csv(tables / "phase5_sensitive_group_diagnostic_by_sex.csv", index=False)

    # Numeric feature drift: train-referenced PSI. PSI is a screening indicator,
    # not a statistical significance test or proof of causal drift.
    drift_cols = ["purchase_value", "account_age_hours",
                  "device_prior_transaction_count", "ip_prior_transaction_count"]
    drift_rows = []
    for col in drift_cols:
        if col in train_detail and col in val_detail and col in test_detail:
            drift_rows.append({"feature": col,
                               "psi_train_to_validation": _population_stability_index(train_detail[col], val_detail[col]),
                               "psi_train_to_test": _population_stability_index(train_detail[col], test_detail[col])})
    drift_table = pd.DataFrame(drift_rows)
    drift_table.to_csv(tables / "phase5_numeric_feature_drift_psi.csv", index=False)

    categorical_drift_rows = []
    for col in ["purchase_hour", "purchase_day_number", "purchase_month_number",
                "source", "browser", "category"]:
        if col in train_detail and col in val_detail and col in test_detail:
            categorical_drift_rows.append({
                "feature": col,
                "psi_train_to_validation": _categorical_stability_index(train_detail[col], val_detail[col]),
                "psi_train_to_test": _categorical_stability_index(train_detail[col], test_detail[col]),
            })
    categorical_drift = pd.DataFrame(categorical_drift_rows)
    categorical_drift.to_csv(tables / "phase5_categorical_feature_drift_psi.csv", index=False)

    # Post-hoc segment profiling. The target did not participate in K-Means fit.
    segment_path = root / "data" / "processed" / "customer_segments_phase4.csv"
    segment_summary = None
    if segment_path.exists():
        segments = pd.read_csv(segment_path)
        engineered_all = pd.read_csv(root / "data" / "processed" / "purchase_fraud_phase3_engineered.csv",
                                     usecols=["user_id", "class"])
        # Enforce one-to-one matching and full-population coverage. A previous
        # saved assignment file was short by 2,845 rows; fail loudly rather
        # than silently publishing an incomplete cluster profile.
        if len(segments) != len(engineered_all):
            raise ValueError(
                f"Cluster assignment population mismatch: {len(segments)} assignments "
                f"versus {len(engineered_all)} source customers."
            )
        if segments["user_id"].duplicated().any():
            raise ValueError("Cluster assignment file contains duplicate user_id values.")
        segments = segments.merge(
            engineered_all, on="user_id", how="left", validate="one_to_one", indicator=True
        )
        unmatched = int((segments["_merge"] != "both").sum())
        if unmatched or segments["class"].isna().any():
            raise ValueError(f"Cluster assignment merge left {unmatched} unmatched customers.")
        segments = segments.drop(columns="_merge")
        if len(segments) != len(engineered_all):
            raise AssertionError("Post-merge cluster profile does not cover the full customer population.")
        if "class" in segments.columns and "cluster" in segments.columns:
            segment_summary = segments.groupby("cluster").agg(
                customer_records=("user_id", "count"), fraud_records=("class", "sum"),
                fraud_rate=("class", "mean"), avg_purchase_value=("purchase_value", "mean"),
                avg_account_age_hours=("account_age_hours", "mean"),
            ).reset_index()
            segment_summary.to_csv(tables / "phase5_posthoc_fraud_by_cluster.csv", index=False)

    # Store model card-like summary with explicit limits and no automatic deployment claim.
    prevalence = float(y_test.mean())
    prevalence_baseline_brier = float(prevalence * (1.0 - prevalence))
    prevalence_baseline_log_loss = float(log_loss(y_test, np.full(len(y_test), prevalence), labels=[0, 1]))
    report = {
        "phase": 5, "model": model_name, "frozen_threshold_from_phase4": threshold,
        "model_refit_or_reselected_in_phase5": False,
        "validation_metrics_at_frozen_threshold": validation_metrics,
        "chronological_test_metrics_at_frozen_threshold": test_metrics,
        "constant_prevalence_probability_baseline": {
            "brier_score": prevalence_baseline_brier,
            "log_loss": prevalence_baseline_log_loss,
            "interpretation": "reference for probability quality only; not a fraud-ranking model"
        },
        "permutation_importance": "computed on validation sample using average precision; not causal attribution",
        "sensitive_group_audit": "sex excluded from model inputs; group metrics are descriptive diagnostics only; groups under 100 records omitted",
        "drift_method": "train-referenced population stability index for selected numeric fields; screening only",
        "cluster_target_usage": "fraud label used only for post-hoc profiling, not for cluster fitting",
        "cluster_population_reconciliation": {
            "assignment_rows": int(len(segments)) if segment_summary is not None else 0,
            "source_customer_rows": int(len(engineered_all)) if segment_summary is not None else 0,
            "unique_assigned_user_ids": int(segments["user_id"].nunique()) if segment_summary is not None else 0,
            "unmatched_customers": 0 if segment_summary is not None else None,
            "status": "reconciled" if segment_summary is not None else "not_available",
        },
        "deployment_readiness": "not established; model requires business threshold approval, prospective validation, monitoring, privacy/fairness review and operational controls",
        "limitations": [
            "Test-period fraud prevalence differs from training and validation periods.",
            "A single chronological test window does not establish future performance.",
            "Permutation importance describes predictive reliance, not causation.",
            "Subgroup results may be unstable where fraud counts are small.",
            "The selected BIRCH segmentation includes a small minority cluster; profiles are exploratory and require independent stability/business validation.",
        ],
    }
    with open(reports / "phase5_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"model": model_name, "threshold": threshold, "test_metrics": test_metrics,
            "importance": importance_table, "drift": drift_table, "categorical_drift": categorical_drift,
            "sensitive_group_audit": pd.DataFrame(fairness_rows),
            "cluster_profile": segment_summary}
