"""Phase 6 Step 5: XGBoost hyperparameter optimisation.

Run from project root:
    python src/phase6_step5_xgboost_optimization.py

Candidates are ranked on validation PR-AUC. Test is evaluated only for the
validation-selected candidate and the reproduced Phase 4 baseline.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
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
 {"name":"baseline_depth5","n_estimators":300,"max_depth":5,"learning_rate":0.035,"min_child_weight":5,"subsample":0.85,"colsample_bytree":0.85,"reg_lambda":2,"reg_alpha":0,"gamma":0},
 {"name":"depth3_slow","n_estimators":800,"max_depth":3,"learning_rate":0.025,"min_child_weight":5,"subsample":0.8,"colsample_bytree":0.8,"reg_lambda":5,"reg_alpha":0.1,"gamma":0},
 {"name":"depth4_slow","n_estimators":800,"max_depth":4,"learning_rate":0.025,"min_child_weight":10,"subsample":0.85,"colsample_bytree":0.85,"reg_lambda":5,"reg_alpha":0.1,"gamma":0},
 {"name":"depth5_slow","n_estimators":900,"max_depth":5,"learning_rate":0.02,"min_child_weight":10,"subsample":0.85,"colsample_bytree":0.85,"reg_lambda":5,"reg_alpha":0.5,"gamma":0},
 {"name":"depth6_slow","n_estimators":900,"max_depth":6,"learning_rate":0.02,"min_child_weight":10,"subsample":0.8,"colsample_bytree":0.8,"reg_lambda":10,"reg_alpha":1,"gamma":0.1},
 {"name":"depth4_fast","n_estimators":600,"max_depth":4,"learning_rate":0.05,"min_child_weight":5,"subsample":0.8,"colsample_bytree":0.9,"reg_lambda":2,"reg_alpha":0,"gamma":0},
 {"name":"depth3_fast","n_estimators":600,"max_depth":3,"learning_rate":0.05,"min_child_weight":1,"subsample":0.9,"colsample_bytree":0.9,"reg_lambda":2,"reg_alpha":0,"gamma":0},
 {"name":"depth5_regularized","n_estimators":700,"max_depth":5,"learning_rate":0.04,"min_child_weight":10,"subsample":0.8,"colsample_bytree":0.8,"reg_lambda":10,"reg_alpha":1,"gamma":0.1},
 {"name":"depth6_regularized","n_estimators":700,"max_depth":6,"learning_rate":0.03,"min_child_weight":20,"subsample":0.85,"colsample_bytree":0.8,"reg_lambda":10,"reg_alpha":1,"gamma":0.2},
 {"name":"depth4_more_samples","n_estimators":900,"max_depth":4,"learning_rate":0.02,"min_child_weight":20,"subsample":0.9,"colsample_bytree":0.9,"reg_lambda":1,"reg_alpha":0,"gamma":0},
]


def thresholds(y, score):
    p,r,t = precision_recall_curve(y,score)
    f1=2*p*r/np.maximum(p+r,1e-12)
    f2=5*p*r/np.maximum(4*p+r,1e-12)
    return float(t[int(np.nanargmax(f1[:-1]))]),float(t[int(np.nanargmax(f2[:-1]))])


def evaluate(y,score,threshold):
    pred=score>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    p=precision_score(y,pred,zero_division=0); r=recall_score(y,pred,zero_division=0)
    f1=f1_score(y,pred,zero_division=0); f2=5*p*r/(4*p+r) if 4*p+r else 0
    return {"precision":float(p),"recall":float(r),"f1":float(f1),"f2":float(f2),
            "alerts":int(pred.sum()),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn)}


def main():
    Xtr=pd.read_csv(SPLIT/"X_train.csv"); Xv=pd.read_csv(SPLIT/"X_validation.csv"); Xt=pd.read_csv(SPLIT/"X_test.csv")
    ytr=pd.read_csv(SPLIT/"y_train.csv")["class"].astype(int).to_numpy()
    yv=pd.read_csv(SPLIT/"y_validation.csv")["class"].astype(int).to_numpy()
    yt=pd.read_csv(SPLIT/"y_test.csv")["class"].astype(int).to_numpy()
    ratio=(len(ytr)-int(ytr.sum()))/int(ytr.sum())
    fitted={}; rows=[]
    for cfg in CONFIGS:
        name=cfg["name"]; params={k:v for k,v in cfg.items() if k!="name"}
        params.update({"objective":"binary:logistic","eval_metric":"aucpr","tree_method":"hist",
                       "scale_pos_weight":ratio,"n_jobs":4,"random_state":42,
                       "early_stopping_rounds":70})
        model=XGBClassifier(**params)
        model.fit(Xtr,ytr,eval_set=[(Xv,yv)],verbose=False)
        score=model.predict_proba(Xv)[:,1]
        th1,th2=thresholds(yv,score)
        m1,m2=evaluate(yv,score,th1),evaluate(yv,score,th2)
        rows.append({"model":name,"best_iteration":int(model.best_iteration),
                     "validation_pr_auc":float(average_precision_score(yv,score)),
                     "validation_roc_auc":float(roc_auc_score(yv,score)),
                     "f1_threshold":th1,"validation_f1":m1["f1"],
                     "validation_precision_f1":m1["precision"],"validation_recall_f1":m1["recall"],
                     "f2_threshold":th2,"validation_f2":m2["f2"],
                     "validation_precision_f2":m2["precision"],"validation_recall_f2":m2["recall"]})
        fitted[name]=model
    search=pd.DataFrame(rows).sort_values(["validation_pr_auc","validation_f1"],ascending=False).reset_index(drop=True)
    search.to_csv(OUT/"phase6_step5_xgboost_search_validation_reproduced.csv",index=False)
    chosen=str(search.iloc[0]["model"]); candidate=fitted[chosen]
    joblib.dump(candidate,MODEL_OUT/f"xgboost_tuned_candidate_{chosen}.joblib")

    # Reproduce the original Phase 4 XGBoost settings as the comparison baseline.
    baseline=XGBClassifier(n_estimators=300,max_depth=5,learning_rate=0.035,
        subsample=0.85,colsample_bytree=0.85,min_child_weight=5,reg_lambda=2,
        scale_pos_weight=ratio,objective="binary:logistic",eval_metric="aucpr",
        tree_method="hist",n_jobs=4,random_state=42)
    baseline.fit(Xtr,ytr,eval_set=[(Xv,yv)],verbose=False)

    compare=[]
    for name,model in [("phase4_baseline",baseline),(f"tuned_{chosen}",candidate)]:
        vs=model.predict_proba(Xv)[:,1]; ts=model.predict_proba(Xt)[:,1]
        th1,th2=thresholds(yv,vs)
        for policy,th in [("validation_f1_max",th1),("validation_f2_max",th2)]:
            vm,tm=evaluate(yv,vs,th),evaluate(yt,ts,th)
            compare.append({"model":name,"threshold_policy":policy,"threshold":th,
                "validation_pr_auc":float(average_precision_score(yv,vs)),
                "validation_roc_auc":float(roc_auc_score(yv,vs)),
                **{f"validation_{k}":v for k,v in vm.items()},
                "test_pr_auc_descriptive":float(average_precision_score(yt,ts)),
                "test_roc_auc_descriptive":float(roc_auc_score(yt,ts)),
                **{f"test_descriptive_{k}":v for k,v in tm.items()}})
    pd.DataFrame(compare).to_csv(OUT/"phase6_step5_xgboost_test_descriptive_reproduced.csv",index=False)
    (OUT/"phase6_step5_reproduction_summary.json").write_text(json.dumps({
        "phase":6,"step":5,"selected_candidate":chosen,
        "selection_metric":"validation average precision",
        "test_used_for_candidate_selection":False,
        "official_model_register_changed":False
    },indent=2),encoding="utf-8")
    print("Selected XGBoost candidate:",chosen)


if __name__=="__main__":
    main()
