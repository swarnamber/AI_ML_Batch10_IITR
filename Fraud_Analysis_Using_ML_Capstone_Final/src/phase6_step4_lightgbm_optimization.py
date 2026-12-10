"""Phase 6 Step 4: LightGBM hyperparameter optimisation.

Run from project root:
    python src/phase6_step4_lightgbm_optimization.py

Ten deterministic candidates are ranked on validation PR-AUC. Only the selected
candidate and the existing backup are evaluated on test, descriptively.
The official backup artifact is never overwritten.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "processed" / "fraud_splits"
OUT = ROOT / "outputs" / "phase6"
MODEL_OUT = ROOT / "models" / "experiments" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    {"name":"baseline_balanced_reference","n_estimators":300,"learning_rate":0.025,"num_leaves":31,"max_depth":-1,"min_child_samples":50,"reg_lambda":2,"reg_alpha":0.0,"subsample":0.85,"colsample_bytree":0.85},
    {"name":"leaves15_lr02","n_estimators":600,"learning_rate":0.02,"num_leaves":15,"max_depth":-1,"min_child_samples":30,"reg_lambda":1,"reg_alpha":0.1,"subsample":0.8,"colsample_bytree":0.8},
    {"name":"leaves31_lr03_reg5","n_estimators":600,"learning_rate":0.03,"num_leaves":31,"max_depth":-1,"min_child_samples":50,"reg_lambda":5,"reg_alpha":0.1,"subsample":0.85,"colsample_bytree":0.85},
    {"name":"leaves31_depth8","n_estimators":600,"learning_rate":0.04,"num_leaves":31,"max_depth":8,"min_child_samples":75,"reg_lambda":5,"reg_alpha":1.0,"subsample":0.8,"colsample_bytree":0.9},
    {"name":"leaves63_reg10","n_estimators":700,"learning_rate":0.02,"num_leaves":63,"max_depth":-1,"min_child_samples":50,"reg_lambda":10,"reg_alpha":1.0,"subsample":0.85,"colsample_bytree":0.8},
    {"name":"leaves63_depth7","n_estimators":700,"learning_rate":0.03,"num_leaves":63,"max_depth":7,"min_child_samples":100,"reg_lambda":10,"reg_alpha":0.0,"subsample":0.8,"colsample_bytree":0.8},
    {"name":"leaves15_depth5","n_estimators":500,"learning_rate":0.05,"num_leaves":15,"max_depth":5,"min_child_samples":50,"reg_lambda":2,"reg_alpha":0.0,"subsample":0.9,"colsample_bytree":0.9},
    {"name":"leaves31_slow","n_estimators":700,"learning_rate":0.015,"num_leaves":31,"max_depth":-1,"min_child_samples":100,"reg_lambda":10,"reg_alpha":0.5,"subsample":0.9,"colsample_bytree":0.85},
    {"name":"leaves31_fast","n_estimators":500,"learning_rate":0.05,"num_leaves":31,"max_depth":-1,"min_child_samples":30,"reg_lambda":1,"reg_alpha":0.0,"subsample":0.8,"colsample_bytree":0.9},
    {"name":"leaves63_depth9","n_estimators":600,"learning_rate":0.025,"num_leaves":63,"max_depth":9,"min_child_samples":75,"reg_lambda":5,"reg_alpha":0.5,"subsample":0.9,"colsample_bytree":0.8},
]


def thresholds(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2*p*r/np.maximum(p+r, 1e-12)
    f2 = 5*p*r/np.maximum(4*p+r, 1e-12)
    i1, i2 = int(np.nanargmax(f1[:-1])), int(np.nanargmax(f2[:-1]))
    return float(t[i1]), float(t[i2])


def evaluate(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    f2 = 5*p*r/(4*p+r) if (4*p+r) else 0.0
    return {"precision":float(p),"recall":float(r),"f1":float(f1),"f2":float(f2),
            "predicted_fraud":int(pred.sum()),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn)}


def main():
    split = ROOT / "data" / "processed" / "fraud_splits"
    X_train = pd.read_csv(split / "X_train.csv")
    X_val = pd.read_csv(split / "X_validation.csv")
    X_test = pd.read_csv(split / "X_test.csv")
    y_train = pd.read_csv(split / "y_train.csv")["class"].astype(int).to_numpy()
    y_val = pd.read_csv(split / "y_validation.csv")["class"].astype(int).to_numpy()
    y_test = pd.read_csv(split / "y_test.csv")["class"].astype(int).to_numpy()

    fitted, rows = {}, []
    for cfg in CONFIGS:
        name = cfg["name"]
        params = {k:v for k,v in cfg.items() if k != "name"}
        params.update({"class_weight":"balanced","subsample_freq":1,
                       "verbosity":-1,"n_jobs":4,"random_state":42})
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val,y_val)],
                  eval_metric="average_precision",
                  callbacks=[early_stopping(80,verbose=False),log_evaluation(0)])
        score = model.predict_proba(X_val)[:,1]
        th1, th2 = thresholds(y_val,score)
        m1, m2 = evaluate(y_val,score,th1), evaluate(y_val,score,th2)
        rows.append({
            "model":name,"best_iteration":int(model.best_iteration_),
            "validation_pr_auc":float(average_precision_score(y_val,score)),
            "validation_roc_auc":float(roc_auc_score(y_val,score)),
            "f1_threshold":th1,"validation_f1":m1["f1"],
            "validation_precision_f1":m1["precision"],"validation_recall_f1":m1["recall"],
            "f2_threshold":th2,"validation_f2":m2["f2"],
            "validation_precision_f2":m2["precision"],"validation_recall_f2":m2["recall"],
        })
        fitted[name] = model

    search = pd.DataFrame(rows).sort_values(
        ["validation_pr_auc","validation_f1"],ascending=False
    ).reset_index(drop=True)
    search.to_csv(OUT / "phase6_step4_lightgbm_search_validation_reproduced.csv",index=False)
    selected_name = str(search.iloc[0]["model"])
    selected = fitted[selected_name]
    joblib.dump(selected,MODEL_OUT / f"lightgbm_tuned_candidate_{selected_name}.joblib")

    # Only the validation-selected candidate and existing backup are evaluated on test.
    backup = joblib.load(ROOT / "models" / "backup_fraud_classifier_lightgbm.joblib")
    compare_rows = []
    for name, model in [("existing_phase4_backup",backup),(f"tuned_{selected_name}",selected)]:
        vs = model.predict_proba(X_val)[:,1]
        ts = model.predict_proba(X_test)[:,1]
        th1, th2 = thresholds(y_val,vs)
        for policy,th in [("validation_f1_max",th1),("validation_f2_max",th2)]:
            vm,tm = evaluate(y_val,vs,th),evaluate(y_test,ts,th)
            compare_rows.append({
                "model":name,"threshold_policy":policy,"threshold":th,
                "validation_pr_auc":float(average_precision_score(y_val,vs)),
                "validation_roc_auc":float(roc_auc_score(y_val,vs)),
                **{f"validation_{k}":v for k,v in vm.items()},
                "test_pr_auc_descriptive":float(average_precision_score(y_test,ts)),
                "test_roc_auc_descriptive":float(roc_auc_score(y_test,ts)),
                **{f"test_descriptive_{k}":v for k,v in tm.items()},
            })
    pd.DataFrame(compare_rows).to_csv(
        OUT / "phase6_step4_lightgbm_test_descriptive_reproduced.csv",index=False
    )
    (OUT / "phase6_step4_reproduction_summary.json").write_text(json.dumps({
        "phase":6,"step":4,"selected_candidate":selected_name,
        "selection_metric":"validation average precision",
        "test_used_for_candidate_selection":False,
        "official_backup_replaced":False
    },indent=2),encoding="utf-8")
    print("Selected LightGBM candidate:",selected_name)


if __name__ == "__main__":
    main()
