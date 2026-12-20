#!/usr/bin/env python3
"""RespiraDx exploratory modeling. Run: python 04_model.py RespiraDx_STEP03.zip --out results/step04"""
import argparse, json, zipfile, pathlib, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

SEED=2026
GRID=[(k,c) for k in (25,100,300) for c in (.01,.1,1.)]
def load(path):
    data={}
    with zipfile.ZipFile(path) as z:
        genes=pd.read_csv(z.open('common_genes.csv'))
        for cohort in ('predict','GSE60244','GSE261482'):
            x=pd.read_csv(z.open(cohort+'_ranks.csv.gz'),compression='gzip').set_index('gsm')
            m=pd.read_csv(z.open(cohort+'_metadata.csv')).set_index('gsm')
            assert x.index.is_unique and m.index.is_unique and set(x.index)==set(m.index)
            assert x.columns.tolist()==genes.ensembl.tolist()
            assert np.isfinite(x.values).all() and not x.duplicated().any()
            data[cohort]=(x.astype('float32'),m.loc[x.index])
    assert data['predict'][1].patient_id.is_unique
    return data,genes

def feature_score(A,b):
    a0=A[b==0]; a1=A[b==1]
    d=np.abs(a1.mean(0)-a0.mean(0))/np.sqrt(a1.var(0)/len(a1)+a0.var(0)/len(a0)+1e-10)
    return np.argsort(-d,kind='stable')
def fit_lr(A,b,order,k,c):
    j=order[:k]
    scaler=StandardScaler().fit(A[:,j])
    model=LogisticRegression(C=c,solver='lbfgs',max_iter=1000).fit(scaler.transform(A[:,j]),b)
    return (j,scaler,model)
def score_lr(model,A):
    j,s,l=model
    return l.decision_function(s.transform(A[:,j]))
def select(A,b,seed):
    folds=StratifiedKFold(4,shuffle=True,random_state=seed)
    oof=np.empty((len(GRID),len(b)))
    fold_ap=np.empty((len(GRID),4))
    for f,(tr,va) in enumerate(folds.split(A,b)):
        order=feature_score(A[tr],b[tr])
        for h,(k,c) in enumerate(GRID):
            md=fit_lr(A[tr],b[tr],order,k,c)
            oof[h,va]=score_lr(md,A[va])
            fold_ap[h,f]=average_precision_score(b[va],oof[h,va])
    ix=int(np.argmax(fold_ap.mean(1)))
    k,c=GRID[ix]
    md=fit_lr(A,b,feature_score(A,b),k,c)
    # Platt calibration is fitted using inner cross-fitted training scores only.
    cal=LogisticRegression(C=100,solver='lbfgs').fit(oof[ix,:,None],b)
    p=cal.predict_proba(oof[ix,:,None])[:,1]
    # Largest training OOF probability threshold retaining at least 90% sensitivity.
    positives=np.sort(p[b==1])
    threshold=float(positives[int(np.floor(.1*len(positives)))])
    return md,cal,threshold,k,c,float(fold_ap[ix].mean())
def predict_fit(fit,A):
    md,cal,t,*_=fit
    return cal.predict_proba(score_lr(md,A)[:,None])[:,1]
def metrics(b,p,t):
    b=np.asarray(b); p=np.asarray(p); t=np.broadcast_to(t,b.shape)
    pred=p>=t
    tp=int(np.sum((b==1)&pred)); fn=int(np.sum((b==1)&~pred))
    tn=int(np.sum((b==0)&~pred)); fp=int(np.sum((b==0)&pred))
    both=len(np.unique(b))==2
    return dict(n=len(b),positive=int(b.sum()),prevalence=float(b.mean()),
                AUROC=roc_auc_score(b,p) if both else np.nan,
                AUPRC=average_precision_score(b,p) if both else np.nan,
                Brier=brier_score_loss(b,p),
                sensitivity=tp/(tp+fn) if tp+fn else np.nan,
                specificity=tn/(tn+fp) if tn+fp else np.nan,
                PPV=tp/(tp+fp) if tp+fp else np.nan,
                NPV=tn/(tn+fn) if tn+fn else np.nan,
                tp=tp,fn=fn,tn=tn,fp=fp)
def main(path,out):
    out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=True)
    data,genes=load(path)
    x,m=data['predict']; mask=m.diagnostic_group.isin(['viral','bacterial_viral'])
    A=x.loc[mask].values; M=m.loc[mask].copy()
    y=(M.diagnostic_group=='bacterial_viral').astype(int).values
    results=[]; predictions=[]; selections=[]; fold_results=[]
    def record(name,model,meta,b,p,t,fold=None):
        rr=metrics(b,p,t); rr.update(experiment=name,model=model)
        if fold is None: results.append(rr)
        else: fold_results.append(dict(rr,fold=fold))
        q=pd.DataFrame(dict(gsm=meta.index,diagnostic_group=meta.diagnostic_group.values,
                           y=b,probability=p,threshold=np.broadcast_to(t,len(b)),
                           experiment=name,model=model,fold=fold if fold is not None else ''))
        if 'site' in meta: q['site']=meta.site.values
        if 'gse' in meta: q['gse']=meta.gse.values
        predictions.append(q)
    # Internal nested cross-validation; primary model and fixed RF comparator.
    skf=StratifiedKFold(5,shuffle=True,random_state=SEED)
    pp=np.empty(len(y)); tt=np.empty(len(y)); prf=np.empty(len(y)); ps=np.empty(len(y))
    for fold,(tr,va) in enumerate(skf.split(A,y),1):
        fit=select(A[tr],y[tr],SEED+fold)
        pp[va]=predict_fit(fit,A[va]); tt[va]=fit[2]
        order=feature_score(A[tr],y[tr]); j=order[:100]
        rf=RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=5,
                                  random_state=SEED+fold,n_jobs=2)
        rf.fit(A[tr][:,j],y[tr]); prf[va]=rf.predict_proba(A[va][:,j])[:,1]
        # Country/accession-only confounding comparator.
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        S=enc.fit_transform(M.iloc[tr][['site','gse']])
        sm=LogisticRegression(C=1,solver='lbfgs').fit(S,y[tr])
        ps[va]=sm.predict_proba(enc.transform(M.iloc[va][['site','gse']]))[:,1]
        selections.append(dict(experiment='nested',fold=fold,k=fit[3],C=fit[4],
                               inner_mean_AUPRC=fit[5],threshold=fit[2]))
        record('nested_fold','rank_logistic',M.iloc[va],y[va],pp[va],tt[va],fold)
    record('nested_5fold','rank_logistic',M,y,pp,tt)
    record('nested_5fold','random_forest_fixed',M,y,prf,.5)
    record('nested_5fold','site_accession_only',M,y,ps,.5)
    # Country-held-out analyses with both classes present.
    for i,site in enumerate(sorted(M.site.unique())):
        va=np.flatnonzero(M.site.values==site); tr=np.flatnonzero(M.site.values!=site)
        if len(np.unique(y[va]))<2: continue
        fit=select(A[tr],y[tr],SEED+100+i)
        record('heldout_country_'+site,'rank_logistic',M.iloc[va],y[va],predict_fit(fit,A[va]),fit[2])
        selections.append(dict(experiment='heldout_country_'+site,fold='',k=fit[3],C=fit[4],
                               inner_mean_AUPRC=fit[5],threshold=fit[2]))
    for i,gse in enumerate(sorted(M.gse.unique())):
        va=np.flatnonzero(M.gse.values==gse); tr=np.flatnonzero(M.gse.values!=gse)
        fit=select(A[tr],y[tr],SEED+200+i)
        record('heldout_accession_'+gse,'rank_logistic',M.iloc[va],y[va],predict_fit(fit,A[va]),fit[2])
        selections.append(dict(experiment='heldout_accession_'+gse,fold='',k=fit[3],C=fit[4],
                               inner_mean_AUPRC=fit[5],threshold=fit[2]))
    # Final model: frozen before external performance is evaluated.
    fit=select(A,y,SEED+300)
    selections.append(dict(experiment='final',fold='',k=fit[3],C=fit[4],
                           inner_mean_AUPRC=fit[5],threshold=fit[2]))
    j,s,l=fit[0]
    fm=genes.iloc[j].copy(); fm['coefficient_standardized']=l.coef_[0]; fm['training_mean']=s.mean_; fm['training_scale']=s.scale_
    fm.to_csv(out/'final_model_genes.csv',index=False)
    (out/'final_model_parameters.json').write_text(json.dumps(dict(k=fit[3],C=fit[4],
         logistic_intercept=float(l.intercept_[0]),calibration_slope=float(fit[1].coef_[0,0]),
         calibration_intercept=float(fit[1].intercept_[0]),threshold=fit[2]),indent=2))
    for cohort,groups,name in [
      ('GSE60244',['viral','bacterial_viral'],'external_coinfection'),
      ('GSE60244',['viral','bacterial_viral','bacterial'],'external_any_bacterial'),
      ('GSE261482',['viral','bacterial'],'pediatric_definite'),
      ('GSE261482',['probable_viral','probable_bacterial'],'pediatric_probable')]:
        xx,mm=data[cohort]; keep=mm.diagnostic_group.isin(groups)
        yy=(mm.loc[keep].diagnostic_group!='viral') & (mm.loc[keep].diagnostic_group!='probable_viral')
        record(name,'rank_logistic',mm.loc[keep],yy.astype(int).values,predict_fit(fit,xx.loc[keep].values),fit[2])
    # Exploratory score distributions; no diagnostic labels forced on sepsis/fungal/control.
    score=[]
    for cohort,(xx,mm) in data.items():
        p=predict_fit(fit,xx.values)
        if cohort=='predict':
            keep=~mm.diagnostic_group.isin(['viral','bacterial_viral']).values
        else: keep=np.ones(len(mm),dtype=bool)
        score.append(pd.DataFrame(dict(cohort=cohort,gsm=mm.index[keep],group=mm.diagnostic_group.values[keep],score=p[keep])))
    pd.concat(score).to_csv(out/'exploratory_scores.csv',index=False)
    res=pd.DataFrame(results); res.to_csv(out/'performance.csv',index=False)
    pd.DataFrame(fold_results).to_csv(out/'fold_performance.csv',index=False)
    pred=pd.concat(predictions,ignore_index=True); pred.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(selections).to_csv(out/'model_selection.csv',index=False)
    # Risk–coverage using distance from the training-selected threshold.
    # Retrospective ranking by confidence within each test set, NOT a prospective abstention policy.
    rc=[]
    for name in ['nested_5fold','external_coinfection','external_any_bacterial','pediatric_definite']:
        d=pred[(pred.experiment==name)&(pred.model=='rank_logistic')].copy()
        d['confidence']=abs(d.probability-d.threshold)
        d=d.sort_values(['confidence','gsm'],ascending=[False,True])
        for cov in [1,.9,.8,.7,.6,.5]:
            a=d.iloc[:int(np.ceil(len(d)*cov))]
            rr=metrics(a.y.values,a.probability.values,a.threshold.values)
            rc.append(dict(experiment=name,coverage=len(a)/len(d),retained=len(a),
                           error=(rr['fp']+rr['fn'])/len(a),**rr))
    pd.DataFrame(rc).to_csv(out/'risk_coverage.csv',index=False)
    # Bootstrap intervals for frozen held-out predictions; internal OOF intervals conditional on fitted predictions.
    rng=np.random.default_rng(SEED); ci=[]
    for name in ['nested_5fold','external_coinfection','external_any_bacterial','pediatric_definite']:
        d=pred[(pred.experiment==name)&(pred.model=='rank_logistic')]
        b=d.y.values; p=d.probability.values; t=d.threshold.values
        i0=np.flatnonzero(b==0); i1=np.flatnonzero(b==1)
        vals=[]
        for _ in range(1000):
            ix=np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]
            vals.append(metrics(b[ix],p[ix],t[ix]))
        v=pd.DataFrame(vals)
        for k in ('AUROC','AUPRC','Brier','sensitivity','specificity'):
            ci.append(dict(experiment=name,metric=k,lower=v[k].quantile(.025),upper=v[k].quantile(.975)))
    pd.DataFrame(ci).to_csv(out/'bootstrap_intervals.csv',index=False)
    print(res[['experiment','model','n','positive','AUROC','AUPRC','Brier','sensitivity','specificity']].round(4).to_string(index=False),flush=True)
    print('Final model:',fit[3:],'threshold:',fit[2],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive'); ap.add_argument('--out',default='results/step04')
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        main(args.archive,args.out)
