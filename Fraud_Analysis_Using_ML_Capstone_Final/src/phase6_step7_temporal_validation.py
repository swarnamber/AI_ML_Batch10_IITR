"""Phase 6 Step 7: expanding-window temporal validation.

Run from project root:
    python src/phase6_step7_temporal_validation.py

Three chronological validation windows are used. The final 15% test period is
excluded from fitting, threshold selection, and this temporal validation.
Each fold fits its own preprocessing transformer on fold training data only.
"""
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix
)
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "purchase_fraud_phase3_engineered.csv"
OUT = ROOT / "outputs" / "phase6"
OUT.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "purchase_value", "account_age_hours", "device_prior_transaction_count",
    "ip_prior_transaction_count", "purchase_hour_sin", "purchase_hour_cos",
    "purchase_day_sin", "purchase_day_cos", "purchase_month_sin",
    "purchase_month_cos",
]
CATEGORICAL = ["source", "browser", "category"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "class"


def preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], remainder="drop", verbose_feature_names_out=False)


def threshold_pair(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2*p*r/np.maximum(p+r, 1e-12)
    f2 = 5*p*r/np.maximum(4*p+r, 1e-12)
    return float(t[int(np.nanargmax(f1[:-1]))]), float(t[int(np.nanargmax(f2[:-1]))])


def evaluate(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    f2 = 5*p*r/(4*p+r) if 4*p+r else 0.0
    return {
        "precision":float(p),"recall":float(r),"f1":float(f1),"f2":float(f2),
        "alerts":int(pred.sum()),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn),
    }


def psi_numeric(reference, current, bins=10):
    ref = pd.Series(reference).dropna().to_numpy()
    cur = pd.Series(current).dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0,1,bins+1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    rc = np.histogram(ref, bins=edges)[0].astype(float)
    cc = np.histogram(cur, bins=edges)[0].astype(float)
    rp = np.clip(rc/rc.sum(), 1e-6, None)
    cp = np.clip(cc/cc.sum(), 1e-6, None)
    return float(np.sum((cp-rp)*np.log(cp/rp)))


def psi_discrete(reference, current):
    edges = [-np.inf,0,1,4,np.inf]
    labels = ["0","1","2-4","5+"]
    r = pd.cut(pd.Series(reference),bins=edges,labels=labels).astype(str)
    c = pd.cut(pd.Series(current),bins=edges,labels=labels).astype(str)
    rp = r.value_counts(normalize=True).reindex(labels,fill_value=0).to_numpy()
    cp = c.value_counts(normalize=True).reindex(labels,fill_value=0).to_numpy()
    rp = np.clip(rp,1e-6,None); cp = np.clip(cp,1e-6,None)
    return float(np.sum((cp-rp)*np.log(cp/rp)))


def main():
    data = pd.read_csv(DATA, parse_dates=["purchase_time"])
    data = data.sort_values("purchase_time",kind="mergesort").reset_index(drop=True)
    n = len(data)
    times = data["purchase_time"].to_numpy()

    def boundary(frac):
        pos = min(int(frac*n),n-1)
        ts = times[pos]
        return int(np.searchsorted(times,ts,side="left"))

    b50,b60,b70,b85 = [boundary(f) for f in (0.50,0.60,0.70,0.85)]
    # Never split identical purchase timestamps between training and validation.
    folds = [
        ("fold_1",0,b50,b60),
        ("fold_2",0,b60,b70),
        ("fold_3",0,b70,b85),
    ]

    cat_bundle = joblib.load(ROOT/"models"/"selected_fraud_model.joblib")
    cat_params = cat_bundle["estimator"].get_params()
    lgb_params = joblib.load(ROOT/"models"/"experiments"/"phase6"/"lightgbm_tuned_candidate_leaves15_lr02.joblib").get_params()
        # Recreate the Phase 6 Step 5 depth6_slow XGBoost configuration.
    # This avoids loading a legacy serialized estimator just to retrieve parameters.
    xgb_params = XGBClassifier(
        n_estimators=900,
        max_depth=6,
        learning_rate=0.02,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=10,
        reg_alpha=1,
        gamma=0.1,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=1.0,
        n_jobs=4,
        random_state=42,
        early_stopping_rounds=70
    ).get_params(deep=False)
            
    hgb_params = joblib.load(ROOT/"models"/"experiments"/"phase6"/"histgb_tuned_candidate_leaves15_slow.joblib").get_params()

    results, metadata, drift = [], [], []
    for fold_name,start,train_end,val_end in folds:
        train = data.iloc[start:train_end].copy()
        valid = data.iloc[train_end:val_end].copy()
        y_train = train[TARGET].astype(int).to_numpy()
        y_valid = valid[TARGET].astype(int).to_numpy()

        prep = preprocessor()
        X_train_arr = prep.fit_transform(train[FEATURES])
        X_valid_arr = prep.transform(valid[FEATURES])
        names = prep.get_feature_names_out()
        X_train = pd.DataFrame(X_train_arr,columns=names)
        X_valid = pd.DataFrame(X_valid_arr,columns=names)

        metadata.append({
            "fold":fold_name,"train_records":len(train),"validation_records":len(valid),
            "train_fraud_records":int(y_train.sum()),"validation_fraud_records":int(y_valid.sum()),
            "train_fraud_prevalence":float(y_train.mean()),"validation_fraud_prevalence":float(y_valid.mean()),
            "train_start":str(train.purchase_time.min()),"train_end":str(train.purchase_time.max()),
            "validation_start":str(valid.purchase_time.min()),"validation_end":str(valid.purchase_time.max()),
        })
        drift.append({
            "fold":fold_name,
            "account_age_psi":psi_numeric(train.account_age_hours,valid.account_age_hours),
            "device_prior_discrete_psi":psi_discrete(train.device_prior_transaction_count,valid.device_prior_transaction_count),
            "ip_prior_discrete_psi":psi_discrete(train.ip_prior_transaction_count,valid.ip_prior_transaction_count),
        })

        fold_xgb_params = dict(xgb_params)
        fold_xgb_params["scale_pos_weight"] = (len(y_train)-int(y_train.sum()))/int(y_train.sum())
        estimators = {
            "CatBoost_primary":CatBoostClassifier(**cat_params),
            "LightGBM_tuned":LGBMClassifier(**lgb_params),
            "XGBoost_tuned":XGBClassifier(**fold_xgb_params),
            "HistGradientBoosting_tuned":HistGradientBoostingClassifier(**hgb_params),
        }
        for model_name, model in estimators.items():
            started = time.time()
            if model_name == "CatBoost_primary":
                model.fit(X_train,y_train,eval_set=(X_valid,y_valid),
                          early_stopping_rounds=45,verbose=False)
                best_iter = int(model.tree_count_)
            elif model_name == "LightGBM_tuned":
                model.fit(X_train,y_train,eval_set=[(X_valid,y_valid)],
                          eval_metric="average_precision",
                          callbacks=[early_stopping(80,verbose=False),log_evaluation(0)])
                best_iter = int(model.best_iteration_)
            elif model_name == "XGBoost_tuned":
                model.fit(X_train,y_train,eval_set=[(X_valid,y_valid)],verbose=False)
                best_iter = int(model.best_iteration)
            else:
                model.fit(X_train,y_train)
                best_iter = int(model.n_iter_)

            score = model.predict_proba(X_valid)[:,1]
            th1,th2 = threshold_pair(y_valid,score)
            m1,m2 = evaluate(y_valid,score,th1),evaluate(y_valid,score,th2)
            ap = float(average_precision_score(y_valid,score))
            results.append({
                "fold":fold_name,"model":model_name,"best_iteration":best_iter,
                "fit_seconds":round(time.time()-started,2),
                "validation_records":len(y_valid),"validation_fraud_records":int(y_valid.sum()),
                "validation_fraud_prevalence":float(y_valid.mean()),
                "validation_pr_auc":ap,"validation_pr_auc_lift":ap/float(y_valid.mean()),
                "validation_roc_auc":float(roc_auc_score(y_valid,score)),
                "f1_threshold":th1,"precision_at_f1":m1["precision"],"recall_at_f1":m1["recall"],"f1":m1["f1"],
                "f2_threshold":th2,"precision_at_f2":m2["precision"],"recall_at_f2":m2["recall"],"f2":m2["f2"],
            })
            print(fold_name,model_name,"AP",round(ap,5),"iteration",best_iter)

    result_df = pd.DataFrame(results)
    aggregate = result_df.groupby("model").agg(
        mean_pr_auc=("validation_pr_auc","mean"),
        std_pr_auc=("validation_pr_auc","std"),
        min_pr_auc=("validation_pr_auc","min"),
        max_pr_auc=("validation_pr_auc","max"),
        mean_pr_auc_lift=("validation_pr_auc_lift","mean"),
        mean_roc_auc=("validation_roc_auc","mean"),
        mean_f1=("f1","mean"),mean_f2=("f2","mean"),
    ).reset_index().sort_values(["mean_pr_auc","min_pr_auc"],ascending=False)

    result_df.to_csv(OUT/"phase6_step7_temporal_validation_fold_results.csv",index=False)
    pd.DataFrame(metadata).to_csv(OUT/"phase6_step7_temporal_validation_fold_metadata.csv",index=False)
    pd.DataFrame(drift).to_csv(OUT/"phase6_step7_temporal_drift_by_fold.csv",index=False)
    aggregate.to_csv(OUT/"phase6_step7_temporal_validation_aggregate.csv",index=False)
    (OUT/"phase6_step7_temporal_validation_summary.json").write_text(json.dumps({
        "phase":6,"step":7,"method":"three expanding-window chronological validation folds",
        "folds":[{"fold":x[0],"train_end_index":x[2],"validation_end_index":x[3]} for x in folds],
        "final_15_percent_test_period_used":False,
        "preprocessor_fit_scope":"fit independently on each fold training subset only",
        "model_selection_metric":"mean validation average precision across folds",
        "model_results":aggregate.to_dict("records"),
        "note":"These are temporal validation results, not final test results."
    },indent=2),encoding="utf-8")
    print("Temporal validation complete. Final 15% test period was not used.")


if __name__=="__main__":
    main()
