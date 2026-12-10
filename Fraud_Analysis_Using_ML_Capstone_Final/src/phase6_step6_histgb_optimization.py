"""Phase 6 Step 6: HistGradientBoosting optimisation.

Run from project root:
    python src/phase6_step6_histgb_optimization.py

Candidates are trained without internal random early stopping and ranked on the
chronological validation split. Test is evaluated only for the selected
candidate and reproduced Phase 4 baseline.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix
)

ROOT=Path(__file__).resolve().parents[1]
SPLIT=ROOT/"data"/"processed"/"fraud_splits"
OUT=ROOT/"outputs"/"phase6"
MODEL_OUT=ROOT/"models"/"experiments"/"phase6"
OUT.mkdir(parents=True,exist_ok=True); MODEL_OUT.mkdir(parents=True,exist_ok=True)

CONFIGS=[
 {"name":"baseline_fixed160","max_iter":160,"learning_rate":0.08,"max_leaf_nodes":31,"min_samples_leaf":30,"l2_regularization":1.0},
 {"name":"leaves15_slow","max_iter":300,"learning_rate":0.03,"max_leaf_nodes":15,"min_samples_leaf":50,"l2_regularization":5.0},
 {"name":"leaves31_slow","max_iter":300,"learning_rate":0.03,"max_leaf_nodes":31,"min_samples_leaf":50,"l2_regularization":5.0},
 {"name":"leaves15_mid","max_iter":250,"learning_rate":0.05,"max_leaf_nodes":15,"min_samples_leaf":30,"l2_regularization":1.0},
 {"name":"leaves31_regularized","max_iter":300,"learning_rate":0.05,"max_leaf_nodes":31,"min_samples_leaf":50,"l2_regularization":10.0},
 {"name":"leaves63_regularized","max_iter":400,"learning_rate":0.03,"max_leaf_nodes":63,"min_samples_leaf":50,"l2_regularization":10.0},
 {"name":"leaves15_conservative","max_iter":250,"learning_rate":0.08,"max_leaf_nodes":15,"min_samples_leaf":100,"l2_regularization":5.0},
 {"name":"leaves31_large_leaf","max_iter":350,"learning_rate":0.05,"max_leaf_nodes":31,"min_samples_leaf":100,"l2_regularization":5.0},
 {"name":"leaves63_mid","max_iter":300,"learning_rate":0.04,"max_leaf_nodes":63,"min_samples_leaf":30,"l2_regularization":5.0},
 {"name":"leaves15_fast","max_iter":200,"learning_rate":0.10,"max_leaf_nodes":15,"min_samples_leaf":50,"l2_regularization":1.0},
 {"name":"leaves31_very_slow","max_iter":400,"learning_rate":0.02,"max_leaf_nodes":31,"min_samples_leaf":75,"l2_regularization":10.0},
]


def thresholds(y,s):
 p,r,t=precision_recall_curve(y,s)
 f1=2*p*r/np.maximum(p+r,1e-12); f2=5*p*r/np.maximum(4*p+r,1e-12)
 return float(t[int(np.nanargmax(f1[:-1]))]),float(t[int(np.nanargmax(f2[:-1]))])


def evaluate(y,s,t):
 pred=s>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 p=precision_score(y,pred,zero_division=0); r=recall_score(y,pred,zero_division=0)
 f1=f1_score(y,pred,zero_division=0); f2=5*p*r/(4*p+r) if 4*p+r else 0
 return {"precision":float(p),"recall":float(r),"f1":float(f1),"f2":float(f2),
         "alerts":int(pred.sum()),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn)}


def main():
 Xtr=pd.read_csv(SPLIT/"X_train.csv"); Xv=pd.read_csv(SPLIT/"X_validation.csv"); Xt=pd.read_csv(SPLIT/"X_test.csv")
 ytr=pd.read_csv(SPLIT/"y_train.csv")["class"].astype(int).to_numpy()
 yv=pd.read_csv(SPLIT/"y_validation.csv")["class"].astype(int).to_numpy()
 yt=pd.read_csv(SPLIT/"y_test.csv")["class"].astype(int).to_numpy()
 fitted={}; rows=[]
 for cfg in CONFIGS:
  name=cfg["name"]; params={k:v for k,v in cfg.items() if k!="name"}
  params.update({"class_weight":"balanced","early_stopping":False,"random_state":42})
  model=HistGradientBoostingClassifier(**params); model.fit(Xtr,ytr)
  vs=model.predict_proba(Xv)[:,1]; th1,th2=thresholds(yv,vs)
  m1,m2=evaluate(yv,vs,th1),evaluate(yv,vs,th2)
  rows.append({"model":name,"iterations":int(model.n_iter_),
   "validation_pr_auc":float(average_precision_score(yv,vs)),
   "validation_roc_auc":float(roc_auc_score(yv,vs)),
   "f1_threshold":th1,"validation_f1":m1["f1"],
   "validation_precision_f1":m1["precision"],"validation_recall_f1":m1["recall"],
   "f2_threshold":th2,"validation_f2":m2["f2"],
   "validation_precision_f2":m2["precision"],"validation_recall_f2":m2["recall"]})
  fitted[name]=model
 search=pd.DataFrame(rows).sort_values(["validation_pr_auc","validation_f1"],ascending=False).reset_index(drop=True)
 search.to_csv(OUT/"phase6_step6_histgb_search_validation_reproduced.csv",index=False)
 chosen=str(search.iloc[0]["model"]); candidate=fitted[chosen]
 joblib.dump(candidate,MODEL_OUT/f"histgb_tuned_candidate_{chosen}.joblib")

 baseline=HistGradientBoostingClassifier(max_iter=160,learning_rate=0.08,max_leaf_nodes=31,
  min_samples_leaf=30,l2_regularization=1.0,class_weight="balanced",
  early_stopping=True,random_state=42)
 baseline.fit(Xtr,ytr)
 compare=[]
 for name,model in [("phase4_baseline",baseline),(f"tuned_{chosen}",candidate)]:
  vs=model.predict_proba(Xv)[:,1]; ts=model.predict_proba(Xt)[:,1]
  th1,th2=thresholds(yv,vs)
  for pol,t in [("validation_f1_max",th1),("validation_f2_max",th2)]:
   vm,tm=evaluate(yv,vs,t),evaluate(yt,ts,t)
   compare.append({"model":name,"threshold_policy":pol,"threshold":t,
    "validation_pr_auc":float(average_precision_score(yv,vs)),
    "validation_roc_auc":float(roc_auc_score(yv,vs)),
    **{f"validation_{k}":v for k,v in vm.items()},
    "test_pr_auc_descriptive":float(average_precision_score(yt,ts)),
    "test_roc_auc_descriptive":float(roc_auc_score(yt,ts)),
    **{f"test_descriptive_{k}":v for k,v in tm.items()}})
 pd.DataFrame(compare).to_csv(OUT/"phase6_step6_histgb_test_descriptive_reproduced.csv",index=False)
 (OUT/"phase6_step6_reproduction_summary.json").write_text(json.dumps({
  "phase":6,"step":6,"selected_candidate":chosen,
  "selection_metric":"validation average precision",
  "candidate_internal_early_stopping":False,
  "test_used_for_candidate_selection":False,
  "official_model_register_changed":False
 },indent=2),encoding="utf-8")
 print("Selected HistGradientBoosting candidate:",chosen)


if __name__=="__main__":
 main()
