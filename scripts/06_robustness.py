import sys, pathlib, importlib.util
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

def main(archive, step04, out):
    out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=True); step04=pathlib.Path(step04)
    spec=importlib.util.spec_from_file_location('step04',step04/'04_model.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    data,genes=m.load(archive); x,md=data['predict']; mask=md.diagnostic_group.isin(['viral','bacterial_viral']); X=x.loc[mask].values; M=md.loc[mask]; y=(M.diagnostic_group=='bacterial_viral').astype(int).values
    site=M[['site','gse']].astype(str).agg('|'.join,axis=1).values
    def adjusted_score(A,b,g):
        z=A.copy(); v=b.astype(float).copy()
        for s in np.unique(g):
            i=g==s; z[i]-=z[i].mean(0); v[i]-=v[i].mean()
        return (z.T@v)/np.sqrt((z*z).sum(0)*(v*v).sum()+1e-10)
    def fit(A,b,g,mode):
        if mode=='rank_pairs':
            d=A[b==1].mean(0)-A[b==0].mean(0); a=np.argsort(d)[-10:]; c=np.argsort(d)[:10]; j=np.repeat(a,10); k=np.tile(c,10)
            transform=lambda V:(V[:,j]>V[:,k]).astype(float)
        else:
            j=np.argsort(-abs(adjusted_score(A,b,g)),kind='stable')[:25]
            transform=lambda V:V[:,j]
        scaler=StandardScaler().fit(transform(A)); model=LogisticRegression(C=.1,max_iter=1000).fit(scaler.transform(transform(A)),b)
        return lambda V:model.decision_function(scaler.transform(transform(V)))
    results=[]; pred=[]
    def record(exp,model,meta,b,p):
        results.append(dict(experiment=exp,model=model,n=len(b),positive=int(b.sum()),prevalence=b.mean(),AUROC=roc_auc_score(b,p),AUPRC=average_precision_score(b,p)))
        pred.extend(dict(experiment=exp,model=model,gsm=g,y=int(i),score=float(v)) for g,i,v in zip(meta.index,b,p))
    ext=[]
    for co,groups,n in [('GSE60244',['viral','bacterial_viral'],'external_coinfection'),('GSE60244',['viral','bacterial_viral','bacterial'],'external_any_bacterial'),('GSE261482',['viral','bacterial'],'pediatric_definite')]:
        xx,mm=data[co]; keep=mm.diagnostic_group.isin(groups); ext.append((n,xx.loc[keep].values,mm.loc[keep],(mm.loc[keep].diagnostic_group!='viral').astype(int).values))
    for mode in ('rank_pairs','within_stratum_screen'):
        p=np.empty(len(y))
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=2026).split(X,y): p[va]=fit(X[tr],y[tr],site[tr],mode)(X[va])
        record('fivefold_fixed_model',mode,M,y,p)
        for s in sorted(M.site.unique()):
            tr=M.site.values!=s; va=~tr
            if np.unique(y[va]).size==2: record('heldout_country_'+s,mode,M.iloc[np.flatnonzero(va)],y[va],fit(X[tr],y[tr],site[tr],mode)(X[va]))
        fun=fit(X,y,site,mode)
        for n,A,meta,b in ext: record(n,mode,meta,b,fun(A))
    for sym in ['FAM89A','PI3']:
        idx=[]
        for gene in (sym,'IFI44L'):
            j=np.flatnonzero(genes.symbol.values==gene)
            if len(j)!=1: print('Unavailable or ambiguous',gene); break
            idx.append(j[0])
        if len(idx)!=2: continue
        score=lambda A:A[:,idx[0]]-A[:,idx[1]]
        name=sym+'_minus_IFI44L_rank_contrast'
        record('development_fixed_score',name,M,y,score(X))
        for n,A,meta,b in ext: record(n,name,meta,b,score(A))
    fm=pd.read_csv(step04/'final_model_genes.csv'); ix=x.columns.get_indexer(fm.ensembl); assert (ix>=0).all()
    mu=fm.training_mean.values; sd=fm.training_scale.values
    dist=lambda A:np.sqrt(np.mean(((A[:,ix]-mu)/sd)**2,axis=1))
    dd=dist(X); cut=np.quantile(dd,.95); ood=[]
    for name,A,meta,b in [('development_in_sample',X,M,y)]+ext:
        d=dist(A); flag=d>cut
        ood.append(dict(experiment=name,n=len(b),positive=int(b.sum()),median_distance=np.median(d),cutoff=cut,flagged=int(flag.sum()),flagged_positive=int((flag&(b==1)).sum()),flagged_negative=int((flag&(b==0)).sum())))
    old=pd.read_csv(step04/'predictions.csv'); old=old[old.experiment=='nested_5fold'].copy(); strata=[]
    for model,d in old.groupby('model'):
        for (s,g),a in d.groupby(['site','gse']):
            n1=int(a.y.sum()); n0=len(a)-n1
            strata.append(dict(model=model,site=s,gse=g,n=len(a),positive=n1,pairs=n0*n1,AUROC=roc_auc_score(a.y,a.probability) if n0*n1 else np.nan))
    st=pd.DataFrame(strata); pooled=[]
    for model,d in st.groupby('model'):
        a=d[d.pairs>0]; pooled.append(dict(model=model,strata=len(a),comparable_pairs=int(a.pairs.sum()),within_stratum_AUROC=np.average(a.AUROC,weights=a.pairs)))
    for name,rows in [('performance',results),('predictions',pred),('feature_shift',ood),('within_stratum_auc',strata),('within_stratum_summary',pooled)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    print(pd.DataFrame(results).round(3).to_string(index=False)); print('\nFEATURE SHIFT\n',pd.DataFrame(ood).round(3).to_string(index=False)); print('\nWITHIN STRATA\n',pd.DataFrame(pooled).round(3).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1): main(*sys.argv[1:])
