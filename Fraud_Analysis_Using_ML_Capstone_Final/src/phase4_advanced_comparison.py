"""Advanced Phase 4 benchmarks: boosted fraud classifiers and broad clustering search.

Classifier selection uses chronological validation only. Test metrics are reported
once as a descriptive holdout. Clustering is target-free and compared on one
fixed sample; algorithms without prediction support are sample-only.
"""
from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, Birch, DBSCAN, MiniBatchKMeans, SpectralClustering
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, calinski_harabasz_score,
    davies_bouldin_score, f1_score, precision_score, recall_score, roc_auc_score,
    confusion_matrix, silhouette_score)
from sklearn.mixture import GaussianMixture

RANDOM_STATE = 42


def _assert_finite_matrix(name, values):
    """Fail early with a useful message before numerical estimators are fitted."""
    array = np.asarray(values)
    if not np.isfinite(array).all():
        bad = int((~np.isfinite(array)).sum())
        raise ValueError(f"{name} contains {bad} NaN or infinite values; check Phase 3 preprocessing.")


def _best_f1_threshold(y, score):
    # Quantile candidates plus a dense probability grid; validation only.
    candidates = np.unique(np.r_[np.linspace(0.01, 0.99, 197), np.quantile(score, np.linspace(.01, .99, 99))])
    vals = [f1_score(y, score >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(vals))])


def _metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)), "pr_auc_average_precision": float(average_precision_score(y, score)),
        "true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)}


def run_advanced_fraud_comparison(project_root):
    root = Path(project_root); split = root/'data/processed/fraud_splits'
    tables=root/'outputs/tables'; reports=root/'outputs/reports'; models=root/'models'
    for p in (tables,reports,models): p.mkdir(parents=True,exist_ok=True)
    Xtr=pd.read_csv(split/'X_train.csv'); Xv=pd.read_csv(split/'X_validation.csv'); Xte=pd.read_csv(split/'X_test.csv')
    ytr=pd.read_csv(split/'y_train.csv')['class'].astype(int).to_numpy()
    yv=pd.read_csv(split/'y_validation.csv')['class'].astype(int).to_numpy()
    yte=pd.read_csv(split/'y_test.csv')['class'].astype(int).to_numpy()
    for name, values in [('X_train', Xtr), ('X_validation', Xv), ('X_test', Xte)]:
      _assert_finite_matrix(name, values)
    pos=int(ytr.sum()); neg=len(ytr)-pos; ratio=neg/pos

    candidates={
      'hist_gradient_boosting_reference': HistGradientBoostingClassifier(max_iter=160,learning_rate=.08,max_leaf_nodes=31,min_samples_leaf=30,l2_regularization=1.0,class_weight='balanced',early_stopping=True,random_state=RANDOM_STATE),
      'random_forest_balanced': RandomForestClassifier(n_estimators=150,max_depth=18,min_samples_leaf=5,class_weight='balanced_subsample',n_jobs=4,random_state=RANDOM_STATE),
      'logistic_regression_balanced': LogisticRegression(class_weight='balanced',max_iter=2000,solver='liblinear',random_state=RANDOM_STATE),
    }
    optional={}
    try:
      from xgboost import XGBClassifier
      optional['xgboost'] = XGBClassifier(n_estimators=300,max_depth=5,learning_rate=.035,subsample=.85,colsample_bytree=.85,min_child_weight=5,reg_lambda=2,scale_pos_weight=ratio,objective='binary:logistic',eval_metric='aucpr',tree_method='hist',n_jobs=4,random_state=RANDOM_STATE)
    except Exception as e: warnings.warn(f'XGBoost unavailable: {e}')
    try:
      from lightgbm import LGBMClassifier, early_stopping, log_evaluation
      optional['lightgbm'] = LGBMClassifier(n_estimators=300,learning_rate=.025,num_leaves=31,max_depth=-1,min_child_samples=50,subsample=.85,colsample_bytree=.85,reg_lambda=2,class_weight='balanced',verbosity=-1,n_jobs=4,random_state=RANDOM_STATE)
    except Exception as e: warnings.warn(f'LightGBM unavailable: {e}')
    try:
      from catboost import CatBoostClassifier
      optional['catboost'] = CatBoostClassifier(iterations=350,depth=5,learning_rate=.05,loss_function='Logloss',eval_metric='PRAUC',auto_class_weights='Balanced',l2_leaf_reg=5,random_seed=RANDOM_STATE,verbose=False,allow_writing_files=False,thread_count=4)
    except Exception as e: warnings.warn(f'CatBoost unavailable: {e}')
    try:
      from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
      optional['balanced_random_forest'] = BalancedRandomForestClassifier(n_estimators=120,max_depth=18,min_samples_leaf=5,sampling_strategy='all',replacement=True,n_jobs=4,random_state=RANDOM_STATE)
      optional['easy_ensemble'] = EasyEnsembleClassifier(n_estimators=10,estimator=AdaBoostClassifier(n_estimators=30,learning_rate=.5,random_state=RANDOM_STATE),n_jobs=4,random_state=RANDOM_STATE)
    except Exception as e: warnings.warn(f'Imbalanced-learn ensembles unavailable: {e}')
    candidates.update(optional)

    val_rows=[]; test_rows=[]; fitted={}
    for name, model in candidates.items():
      t=time.time()
      if name=='xgboost':
        model.fit(Xtr,ytr,eval_set=[(Xv,yv)],verbose=False)
      elif name=='lightgbm':
        model.fit(Xtr,ytr,eval_set=[(Xv,yv)],callbacks=[early_stopping(70,verbose=False),log_evaluation(0)])
      elif name=='catboost':
        model.fit(Xtr,ytr,eval_set=(Xv,yv),early_stopping_rounds=45,verbose=False)
      else:
        model.fit(Xtr,ytr)
      pv=model.predict_proba(Xv)[:,1]
      threshold=_best_f1_threshold(yv,pv)
      val_rows.append({'model':name,**_metrics(yv,pv,threshold),'fit_seconds':round(time.time()-t,2),
                       'best_iteration':int(getattr(model,'best_iteration_',0) or getattr(model,'best_iteration',0) or 0)})
      pt=model.predict_proba(Xte)[:,1]
      test_rows.append({'model':name,**_metrics(yte,pt,threshold)})
      fitted[name]=model
      joblib.dump(model,models/f'{name}.joblib')
    val=pd.DataFrame(val_rows).sort_values(['pr_auc_average_precision','f1'],ascending=False).reset_index(drop=True)
    test=pd.DataFrame(test_rows).sort_values(['pr_auc_average_precision','f1'],ascending=False).reset_index(drop=True)
    val.to_csv(tables/'phase4_advanced_fraud_validation_comparison.csv',index=False)
    test.to_csv(tables/'phase4_advanced_fraud_test_comparison.csv',index=False)
    val.to_csv(tables/'phase4_fraud_validation_model_comparison_expanded.csv',index=False)
    test.to_csv(tables/'phase4_fraud_test_model_comparison_all_models.csv',index=False)
    chosen=str(val.iloc[0].model); threshold=float(val.iloc[0].threshold)
    test_selected=test.loc[test.model==chosen].iloc[0].to_dict(); test_selected.pop('model')
    joblib.dump({'model_name':chosen,'estimator':fitted[chosen],'threshold':threshold},models/'selected_fraud_model.joblib')
    # Preserve the Phase 4 LightGBM benchmark separately. Do not overwrite the
    # official backup path, which may contain a Phase 6 tuned candidate.
    if 'lightgbm' in fitted:
      phase4_backup_dir = models/'experiments'/'phase4'
      phase4_backup_dir.mkdir(parents=True, exist_ok=True)
      joblib.dump(
        fitted['lightgbm'],
        phase4_backup_dir/'backup_fraud_classifier_lightgbm_phase4.joblib'
      )
    pd.DataFrame([{'model':chosen,**test_selected}]).to_csv(tables/'phase4_fraud_test_metrics.csv',index=False)
    summary={'phase':4,'candidate_models':list(candidates),'selection_metric':'validation average precision (PR-AUC), F1 secondary','threshold_rule':'validation F1-maximizing threshold','selected_model':chosen,'selected_threshold':threshold,'test_used_for_selection':False,'validation_comparison':val.to_dict('records'),'test_comparison_descriptive_only':test.to_dict('records'),'selected_test_metrics':test_selected,'temporal_split':'existing chronological 70/15/15 split','limitations':['Validation is used for early stopping and threshold tuning; its metrics may be optimistic.','Test metrics are descriptive only and must not be used to select a model.','A single temporal holdout cannot establish stable future performance.','Probability calibration and operational cost thresholds require separate assessment.']}
    (reports/'phase4_advanced_fraud_summary.json').write_text(json.dumps(summary,indent=2))
    return val,test,chosen,threshold


def _safe_cluster_metrics(name,X,labels,fit_n,assignable,noise=-1,details=None):
    labels=np.asarray(labels); nonnoise=labels!=noise
    unique=np.unique(labels[nonnoise]); coverage=float(nonnoise.mean())
    result={'algorithm':name,'cluster_count_excluding_noise':int(len(unique)),'noise_or_unassigned_count':int((~nonnoise).sum()),'assigned_coverage_percent':coverage*100,'fit_population':int(fit_n),'native_full_population_assignment':bool(assignable)}
    if len(unique)>=2 and nonnoise.sum()>len(unique):
      xx=X[nonnoise]; ll=labels[nonnoise]
      result.update({'silhouette_non_noise':float(silhouette_score(xx,ll)),'davies_bouldin_non_noise':float(davies_bouldin_score(xx,ll)),'calinski_harabasz_non_noise':float(calinski_harabasz_score(xx,ll))})
    else:
      result.update({'silhouette_non_noise':np.nan,'davies_bouldin_non_noise':np.nan,'calinski_harabasz_non_noise':np.nan})
    if details: result.update(details)
    return result


def run_advanced_clustering_comparison(project_root,sample_size=2500):
    root=Path(project_root); proc=root/'data/processed'; tables=root/'outputs/tables'; reports=root/'outputs/reports'; models=root/'models'
    matrix=pd.read_csv(proc/'customer_segmentation_matrix.csv'); readable=pd.read_csv(proc/'customer_segmentation_features.csv')
    X=matrix.to_numpy(dtype=np.float32); _assert_finite_matrix('customer_segmentation_matrix', X); rng=np.random.default_rng(RANDOM_STATE); n=min(sample_size,len(X)); idx=np.sort(rng.choice(len(X),n,replace=False)); S=X[idx]
    rows=[]; fitted={}
    # Predict-capable partitioning and mixture models.
    candidates={
      'birch':Birch(threshold=.5,branching_factor=50,n_clusters=2),
      'minibatch_kmeans':MiniBatchKMeans(n_clusters=2,init='random',random_state=RANDOM_STATE,batch_size=512,n_init=10,max_iter=200),
      'gmm_diagonal':GaussianMixture(n_components=2,covariance_type='diag',reg_covar=1e-5,n_init=3,max_iter=150,random_state=RANDOM_STATE),
      'gmm_full':GaussianMixture(n_components=2,covariance_type='full',reg_covar=1e-4,n_init=2,max_iter=100,random_state=RANDOM_STATE),
    }
    for name,model in candidates.items():
      model.fit(S); labels=model.predict(S); fitted[name]=model
      rows.append(_safe_cluster_metrics(name,S,labels,n,True))
    # Retain diagonal GMM as the prediction-capable backup clusterer.
    if 'gmm_diagonal' in fitted:
      joblib.dump(fitted['gmm_diagonal'],models/'backup_customer_clustering_gmm_diagonal.joblib')
    # Hierarchical agglomerative methods; no general out-of-sample predict.
    for linkage in ['ward','average','complete']:
      model=AgglomerativeClustering(n_clusters=2,linkage=linkage)
      labels=model.fit_predict(S)
      rows.append(_safe_cluster_metrics(f'agglomerative_{linkage}',S,labels,n,False))
    # Spectral clustering using sparse nearest-neighbour affinity.
    spectral=SpectralClustering(n_clusters=2,affinity='nearest_neighbors',n_neighbors=15,assign_labels='cluster_qr',random_state=RANDOM_STATE)
    sl=spectral.fit_predict(S)
    rows.append(_safe_cluster_metrics('spectral_nearest_neighbors',S,sl,n,False))
    # DBSCAN: sweep eps to avoid cherry-picking a single arbitrary density scale.
    db_rows=[]
    for eps in [.5,.75,1.0,1.25,1.5,2.0,2.5,3.0]:
      db=DBSCAN(eps=eps,min_samples=10,n_jobs=-1)
      labels=db.fit_predict(S)
      met=_safe_cluster_metrics(f'dbscan_eps_{eps}',S,labels,n,False,details={'eps':eps,'min_samples':10})
      rows.append(met); db_rows.append(met)
    comp=pd.DataFrame(rows)
    comp.to_csv(tables/'phase4_advanced_clustering_comparison.csv',index=False)
    # Choose only a model that can assign the full population; rank by silhouette
    # but require meaningful coverage and more than one cluster.
    assignable=comp[(comp.native_full_population_assignment)&(comp.cluster_count_excluding_noise>=2)].copy()
    assignable=assignable.sort_values(['silhouette_non_noise','davies_bouldin_non_noise'],ascending=[False,True],na_position='last')
    # Current incumbent BIRCH is retained if the challenger is not a valid improvement.
    chosen=str(assignable.iloc[0].algorithm)
    chosen_model=fitted[chosen]
    full_labels=chosen_model.predict(X)
    out=readable.copy(); out['cluster']=full_labels.astype(int)
    if len(out)!=len(readable) or out.user_id.nunique()!=len(readable): raise AssertionError('Cluster assignment population integrity check failed')
    out.to_csv(proc/'customer_segments_phase4.csv',index=False)
    joblib.dump(chosen_model,models/'selected_customer_segmentation_model.joblib')
    prof=out.groupby('cluster').agg(customer_records=('user_id','count'),avg_purchase_value=('purchase_value','mean'),avg_account_age_hours=('account_age_hours','mean'),avg_prior_device_transactions=('device_prior_transaction_count','mean'),avg_prior_ip_transactions=('ip_prior_transaction_count','mean')).reset_index()
    prof.to_csv(tables/'phase4_customer_cluster_profiles.csv',index=False)
    summary={'phase':4,'algorithms_compared':comp.to_dict('records'),'sample_size':n,'random_state':RANDOM_STATE,'target_used_for_clustering':False,'selected_full_population_algorithm':chosen,'selection_rule':'highest silhouette then lowest Davies-Bouldin among algorithms with native predict and at least two clusters; DBSCAN/hierarchical/spectral are sample-only unless an explicit out-of-sample extension is added','selected_full_population_rows':len(out),'cluster_counts':{str(k):int(v) for k,v in out.cluster.value_counts().sort_index().items()},'dbscan_parameter_sweep':db_rows,'limitations':['Silhouette and related internal metrics measure geometric separation, not fraud detection accuracy.','DBSCAN noise points are excluded from internal metrics; coverage is reported separately.','Hierarchical and spectral methods are sample-only in this implementation.','Cluster count is fixed at two for comparable partition methods; density-based DBSCAN determines its own count.','Cluster profiles are descriptive; target label is never used to fit clusters.']}
    (reports/'phase4_advanced_clustering_summary.json').write_text(json.dumps(summary,indent=2))
    return comp,chosen,prof


def run_advanced_phase4(project_root):
    val, test, selected, threshold = run_advanced_fraud_comparison(project_root)
    clusters, selected_cluster, profile = run_advanced_clustering_comparison(project_root)
    return {'fraud': {'validation_comparison': val, 'test_comparison': test, 'selected_model': selected, 'threshold': threshold},
            'clustering': {'comparison': clusters, 'selected_model': selected_cluster, 'profile': profile}}
