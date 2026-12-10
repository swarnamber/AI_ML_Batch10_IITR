"""Phase 6 Step 8: probability calibration for the frozen CatBoost primary.

Run from project root:
    python src/phase6_step8_probability_calibration.py

Calibrator choice is made on a later chronological validation holdout.
The chosen calibrator is refit on all validation scores, then evaluated once on
the final test period. The original selected classifier is never overwritten.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss, log_loss, average_precision_score, roc_auc_score
)

ROOT=Path(__file__).resolve().parents[1]
SPLIT=ROOT/"data"/"processed"/"fraud_splits"
OUT=ROOT/"outputs"/"phase6"
MODEL_OUT=ROOT/"models"/"experiments"/"phase6"
OUT.mkdir(parents=True,exist_ok=True); MODEL_OUT.mkdir(parents=True,exist_ok=True)
EPS=1e-6


def logit(p):
    p=np.clip(np.asarray(p),EPS,1-EPS)
    return np.log(p/(1-p)).reshape(-1,1)


def ece_quantile(y,prob,n_bins=10):
    d=pd.DataFrame({"y":np.asarray(y),"p":np.asarray(prob)})
    d["rank"]=d["p"].rank(method="first")
    d["bin"]=pd.qcut(d["rank"],q=min(n_bins,len(d)),labels=False,duplicates="drop")
    bins=d.groupby("bin",observed=True).agg(
        records=("y","size"),mean_predicted_probability=("p","mean"),
        observed_fraud_rate=("y","mean"),fraud_records=("y","sum")
    ).reset_index()
    ece=float(np.sum(bins.records/len(d)*np.abs(
        bins.mean_predicted_probability-bins.observed_fraud_rate)))
    return bins,ece


def metrics(y,p):
    p=np.clip(np.asarray(p),EPS,1-EPS)
    return {
        "brier":float(brier_score_loss(y,p)),
        "log_loss":float(log_loss(y,p)),
        "mean_predicted_probability":float(np.mean(p)),
        "observed_prevalence":float(np.mean(y)),
        "pr_auc":float(average_precision_score(y,p)),
        "roc_auc":float(roc_auc_score(y,p)),
    }


def main():
    bundle=joblib.load(ROOT/"models"/"selected_fraud_model.joblib")
    model=bundle["estimator"]
    X_val=pd.read_csv(SPLIT/"X_validation.csv")
    y_val=pd.read_csv(SPLIT/"y_validation.csv")["class"].astype(int).to_numpy()
    val_detail=pd.read_csv(SPLIT/"validation_engineered.csv",parse_dates=["purchase_time"])
    val_score=model.predict_proba(X_val)[:,1]

    # Chronological 70/30 calibration-fit/holdout split within validation.
    pos=int(0.70*len(val_detail))
    cut_time=val_detail.purchase_time.iloc[pos]
    cut=int(np.searchsorted(val_detail.purchase_time.to_numpy(),cut_time.to_datetime64(),side="left"))
    fit_idx=np.arange(cut); hold_idx=np.arange(cut,len(val_detail))
    y_fit,y_hold=y_val[fit_idx],y_val[hold_idx]
    s_fit,s_hold=val_score[fit_idx],val_score[hold_idx]

    platt=LogisticRegression(solver="lbfgs",max_iter=2000)
    platt.fit(logit(s_fit),y_fit)
    isotonic=IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(s_fit,y_fit)

    hold_predictions={
        "raw":s_hold,
        "platt":platt.predict_proba(logit(s_hold))[:,1],
        "isotonic":isotonic.predict(s_hold),
    }
    hold_rows=[]
    hold_bins={}
    for name,pred in hold_predictions.items():
        row={"method":name,**metrics(y_hold,pred)}
        bins,ece=ece_quantile(y_hold,pred)
        row["ece_quantile_bins"]=ece
        hold_rows.append(row); hold_bins[name]=bins
    hold_table=pd.DataFrame(hold_rows)
    hold_prev=float(np.mean(y_fit))
    hold_table["constant_fit_prevalence_brier_baseline"]=brier_score_loss(
        y_hold,np.full(len(y_hold),hold_prev))
    hold_table["constant_fit_prevalence_logloss_baseline"]=log_loss(
        y_hold,np.full(len(y_hold),hold_prev))
    hold_table.to_csv(OUT/"phase6_step8_validation_calibration_holdout_reproduced.csv",index=False)

    # Select calibration type using only the later validation holdout.
    selected=str(hold_table.sort_values(["brier","log_loss"]).iloc[0]["method"])
    if selected=="platt":
        calibrator=LogisticRegression(solver="lbfgs",max_iter=2000)
        calibrator.fit(logit(val_score),y_val)
        def apply(p): return calibrator.predict_proba(logit(p))[:,1]
        artifact={"method":"platt_sigmoid","calibrator":calibrator}
    elif selected=="isotonic":
        calibrator=IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(val_score,y_val)
        def apply(p): return calibrator.predict(p)
        artifact={"method":"isotonic","calibrator":calibrator}
    else:
        raise RuntimeError("Raw scores cannot be selected as a calibration method.")

    # Test is accessed only after calibration method selection and refitting.
    X_test=pd.read_csv(SPLIT/"X_test.csv")
    y_test=pd.read_csv(SPLIT/"y_test.csv")["class"].astype(int).to_numpy()
    test_score=model.predict_proba(X_test)[:,1]
    calibrated_test=apply(test_score)
    test_rows=[]
    for name,pred in [("raw",test_score),(f"{selected}_full_validation_fit",calibrated_test)]:
        row={"method":name,**metrics(y_test,pred)}
        bins,ece=ece_quantile(y_test,pred)
        row["ece_quantile_bins"]=ece
        bins["method"]=name
        bins.to_csv(OUT/f"phase6_step8_test_calibration_bins_{name}.csv",index=False)
        test_rows.append(row)
    test_table=pd.DataFrame(test_rows)
    validation_prevalence=float(np.mean(y_val))
    test_table["constant_validation_prevalence_brier_baseline"]=brier_score_loss(
        y_test,np.full(len(y_test),validation_prevalence))
    test_table["constant_validation_prevalence_logloss_baseline"]=log_loss(
        y_test,np.full(len(y_test),validation_prevalence))
    test_table.to_csv(OUT/"phase6_step8_test_calibration_comparison_reproduced.csv",index=False)

    raw_bins, _ = ece_quantile(y_test,test_score)
    calibrated_bins, _ = ece_quantile(y_test,calibrated_test)
    fig, ax = plt.subplots(figsize=(6.5,6))
    ax.plot([0,1],[0,1],linestyle="--",label="Perfect calibration")
    ax.plot(raw_bins["mean_predicted_probability"],raw_bins["observed_fraud_rate"],marker="o",label="Raw CatBoost")
    ax.plot(calibrated_bins["mean_predicted_probability"],calibrated_bins["observed_fraud_rate"],marker="o",label="Calibrated")
    ax.set_xlabel("Mean predicted fraud probability")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Test-period calibration")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/"phase6_step8_test_reliability_curve.png",dpi=160)
    plt.close(fig)

    artifact.update({
        "input_transform":"logit of clipped raw CatBoost probability scores" if selected=="platt" else "raw CatBoost probability score",
        "clip_epsilon":EPS,"base_model_artifact":"models/selected_fraud_model.joblib",
        "calibration_fit_scope":"full chronological validation split",
        "classification_threshold":"not set; must be selected separately after calibration"
    })
    joblib.dump(artifact,MODEL_OUT/"catboost_probability_calibrator_experimental.joblib")
    (OUT/"phase6_step8_reproduction_summary.json").write_text(json.dumps({
        "phase":6,"step":8,"calibration_holdout":"last 30% of chronological validation",
        "calibration_method_selected":selected,
        "test_used_to_select_calibrator":False,
        "test_used_only_for_final_descriptive_evaluation":True,
        "base_model_artifact_overwritten":False,
    },indent=2),encoding="utf-8")
    print("Selected calibration method:",selected)


if __name__=="__main__":
    main()
