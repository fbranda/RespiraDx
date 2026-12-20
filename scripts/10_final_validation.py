import pathlib, argparse, importlib.util, zipfile, math, json, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEED=20261220

def boot(y,p,W):
    o=np.argsort(-p,kind='stable'); p=p[o]; y=y[o]; w=W[:,o]; ends=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1]
    tp=np.cumsum(w*y,axis=1)[:,ends]; fp=np.cumsum(w*(1-y),axis=1)[:,ends]; dt=np.diff(tp,axis=1,prepend=0); df=np.diff(fp,axis=1,prepend=0)
    auc=(dt*(fp[:,-1,None]-fp+.5*df)).sum(1)/(tp[:,-1]*fp[:,-1]); ap=(dt*np.divide(tp,tp+fp,out=np.zeros_like(tp,dtype=float),where=(tp+fp)>0)).sum(1)/tp[:,-1]
    return auc,ap

def main(root,out):
    root=pathlib.Path(root); out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=True)
    p4=root/'RespiraDx_STEP04'; p5=root/'RespiraDx_STEP05'
    spec=importlib.util.spec_from_file_location('step04',p4/'04_model.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    data,genes=m.load(root/'RespiraDx_STEP03.zip'); x,md=data['predict']; mask=md.diagnostic_group.isin(['viral','bacterial_viral']); X=x.loc[mask].values; M=md.loc[mask]; y=(M.diagnostic_group=='bacterial_viral').astype(int).values
    ext={}
    for co,groups,n in [('GSE60244',['viral','bacterial_viral'],'external_coinfection'),('GSE261482',['viral','bacterial'],'pediatric_definite')]:
        xx,mm=data[co]; keep=mm.diagnostic_group.isin(groups); ext[n]=(xx.loc[keep].values,mm.loc[keep],(mm.loc[keep].diagnostic_group!='viral').astype(int).values)
    rng=np.random.default_rng(SEED); a=pd.read_csv(p4/'predictions.csv'); b=pd.read_csv(p5/'predictions.csv'); pairs=[]
    for exp in ['nested_5fold','external_coinfection','pediatric_definite']:
        ref=a[(a.experiment==exp)&(a.model=='rank_logistic')].set_index('gsm'); yy=ref.y.values; W=np.zeros((2000,len(yy)),dtype=np.int16)
        for k in (0,1):
            ix=np.flatnonzero(yy==k); W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(W))
        base=boot(yy,ref.probability.values,W); comps=[]
        if exp=='nested_5fold':
            comps += [(name,d.set_index('gsm').probability) for name,d in a[(a.experiment==exp)&(a.model!='rank_logistic')].groupby('model')]; sub=b[b.experiment.isin(['fivefold_fixed_model','development_fixed_score'])]
        else: sub=b[b.experiment==exp]
        comps += [(name,d.set_index('gsm').score) for name,d in sub.groupby('model')]
        for name,s in comps:
            assert s.index.is_unique and set(s.index)==set(ref.index); z=s.loc[ref.index].values; bs=boot(yy,z,W)
            for i,(metric,fun) in enumerate([('AUROC',roc_auc_score),('AUPRC',average_precision_score)]):
                delta=bs[i]-base[i]; pairs.append(dict(experiment=exp,comparator=name,metric=metric,delta_comparator_minus_original=fun(yy,z)-fun(yy,ref.probability),lower=np.quantile(delta,.025),upper=np.quantile(delta,.975),replicates=len(W)))
    pd.DataFrame(pairs).to_csv(out/'paired_bootstrap.csv',index=False); print('paired comparisons complete',flush=True)
    freq=np.zeros(X.shape[1],int); pos=freq.copy(); neg=freq.copy(); jac=[]; fm=pd.read_csv(p4/'final_model_genes.csv'); original=set(x.columns.get_indexer(fm.ensembl)); group=M[['site','gse']].astype(str).agg('|'.join,axis=1).values; strata=np.array([f'{g}|{v}' for g,v in zip(group,y)])
    for rep in range(100):
        ix=np.concatenate([rng.choice(np.flatnonzero(strata==s),max(1,int(np.floor(.8*(strata==s).sum()))),replace=False) for s in np.unique(strata)])
        j,sc,lr=m.fit_lr(X[ix],y[ix],m.feature_score(X[ix],y[ix]),25,.1); freq[j]+=1; pos[j]+=lr.coef_[0]>0; neg[j]+=lr.coef_[0]<0
        jac.append(dict(replicate=rep+1,overlap=len(set(j)&original),jaccard=len(set(j)&original)/len(set(j)|original)))
    st=genes.copy(); st['selection_count']=freq; st['selection_frequency']=freq/100; st['positive_count']=pos; st['negative_count']=neg; st['original_25']=np.isin(np.arange(len(freq)),list(original)); st=st[(st.selection_count>0)|st.original_25].sort_values(['selection_count','ensembl'],ascending=[False,True]); st.to_csv(out/'gene_stability.csv',index=False); pd.DataFrame(jac).to_csv(out/'selection_overlap.csv',index=False); print('stability complete',flush=True)
    with zipfile.ZipFile(root/'RespiraDx_STEP07.zip') as z: lines=z.read('h.all.v2025.1.Hs.symbols.gmt').decode().splitlines()
    unique=genes.symbol.value_counts(); lookup={s:i for i,s in enumerate(genes.symbol) if isinstance(s,str) and unique.get(s,0)==1}; sets=[]
    for line in lines:
        name,desc,*symbols=line.split('\t'); j=sorted({lookup[s] for s in symbols if s in lookup});
        if 15<=len(j)<=500: sets.append((name,j))
    def path(A): return np.column_stack([A[:,j].mean(1) for _,j in sets])
    P=path(X); rows=[]; preds=[]
    def record(exp,model,meta,b,p,t):
        rows.append(dict(experiment=exp,model=model,**m.metrics(b,p,t))); preds.extend(dict(experiment=exp,model=model,gsm=g,y=int(v),probability=float(w),threshold=float(t0)) for g,v,w,t0 in zip(meta.index,b,p,np.broadcast_to(t,len(b))))
    def fitpath(A,b):
        o=np.empty(len(b))
        for tr,va in StratifiedKFold(4,shuffle=True,random_state=SEED).split(A,b):
            sc=StandardScaler().fit(A[tr]); lr=LogisticRegression(C=.1,max_iter=1000).fit(sc.transform(A[tr]),b[tr]); o[va]=lr.decision_function(sc.transform(A[va]))
        cal=LogisticRegression(C=100,max_iter=1000).fit(o[:,None],b); pp=cal.predict_proba(o[:,None])[:,1]; t=np.sort(pp[b==1])[int(np.floor(.1*b.sum()))]; sc=StandardScaler().fit(A); lr=LogisticRegression(C=.1,max_iter=1000).fit(sc.transform(A),b)
        return lambda V:cal.predict_proba(lr.decision_function(sc.transform(V))[:,None])[:,1],t
    pp=np.empty(len(y)); tt=pp.copy()
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=2026).split(P,y):
        f,t=fitpath(P[tr],y[tr]); pp[va]=f(P[va]); tt[va]=t
    record('fivefold_fixed_model','hallmark_mean_rank',M,y,pp,tt)
    for site in sorted(M.site.unique()):
        va=M.site.values==site; tr=~va
        if len(np.unique(y[va]))==2:
            f,t=fitpath(P[tr],y[tr]); record('heldout_country_'+site,'hallmark_mean_rank',M.loc[va],y[va],f(P[va]),t)
    f,t=fitpath(P,y)
    for exp,(A,meta,b) in ext.items(): record(exp,'hallmark_mean_rank',meta,b,f(path(A)),t)
    pd.DataFrame({'pathway':[s for s,j in sets],'genes':[len(j) for s,j in sets]}).to_csv(out/'hallmark_model_sets.csv',index=False); print('pathway model complete',flush=True)
    for mode in ('demographics','demographics_site_accession','molecular_plus_demographics_site_accession'):
        p=np.empty(len(y))
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=2026).split(X,y):
            cols=['Gender'] if mode=='demographics' else ['Gender','site','gse']; enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(M.iloc[tr][cols].fillna('Unknown').astype(str)); age=pd.to_numeric(M.age_years,errors='coerce').values; med=np.nanmedian(age[tr]); age=np.where(np.isfinite(age),age,med); age=StandardScaler().fit(age[tr,None]).transform(age[:,None]); Z=np.column_stack([age,enc.transform(M[cols].fillna('Unknown').astype(str))]);
            if mode.startswith('molecular'):
                j=m.feature_score(X[tr],y[tr])[:25]; sc=StandardScaler().fit(X[tr][:,j]); Z=np.column_stack([Z,sc.transform(X[:,j])])
            lr=LogisticRegression(C=.1,max_iter=1000).fit(Z[tr],y[tr]); p[va]=lr.predict_proba(Z[va])[:,1]
        record('fivefold_fixed_covariate_sensitivity',mode,M,y,p,.5)
    pd.DataFrame(rows).to_csv(out/'additional_model_performance.csv',index=False); pd.DataFrame(preds).to_csv(out/'additional_predictions.csv',index=False); print('covariate sensitivity complete',flush=True)
    def domain_fit(tr,seed):
        proper,cal=train_test_split(tr,test_size=.25,stratify=y[tr],random_state=seed); fit=m.select(X[proper],y[proper],seed+1); j,sc,lr=fit[0]; dist=lambda A:np.sqrt(np.mean(sc.transform(A[:,j])**2,axis=1)); dc=np.sort(dist(X[cal])); cuts={q:dc[min(len(dc),math.ceil((len(dc)+1)*q))-1] for q in (.90,.95)}; return fit,dist,cuts,len(proper),len(cal)
    domain=[]
    def domain_record(exp,meta,b,A,fit,dist,cuts,ntr,ncal,fold):
        p=m.predict_fit(fit,A); d=dist(A); t=fit[2]
        for q,cut in cuts.items():
            domain.extend(dict(experiment=exp,fold=fold,gsm=g,y=int(yy),probability=float(pp),threshold=t,distance=float(dd),cutoff=float(cut),quantile=q,accepted=bool(dd<=cut),proper_train_n=ntr,calibration_n=ncal) for g,yy,pp,dd in zip(meta.index,b,p,d))
    for f,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026).split(X,y),1):
        fit,dist,cuts,nt,nc=domain_fit(tr,SEED+f*10); domain_record('internal_split_calibrated',M.iloc[va],y[va],X[va],fit,dist,cuts,nt,nc,f)
    fit,dist,cuts,nt,nc=domain_fit(np.arange(len(y)),SEED+100)
    for exp,(A,meta,b) in ext.items(): domain_record(exp,meta,b,A,fit,dist,cuts,nt,nc,0)
    d=pd.DataFrame(domain); d.to_csv(out/'domain_predictions.csv',index=False); summary=[]
    for (exp,q),v in d.groupby(['experiment','quantile']):
        dec=v.probability>=v.threshold; err=dec!=v.y; accept=v.accepted; pos=v.y==1
        summary.append(dict(experiment=exp,quantile=q,n=len(v),positive=int(pos.sum()),accepted=int(accept.sum()),coverage=accept.mean(),positive_accepted=int((pos&accept).sum()),positive_abstained=int((pos&~accept).sum()),false_negative_without_gate=int((pos&~dec).sum()),false_negative_accepted=int((pos&~dec&accept).sum()),error_without_gate=err.mean(),error_accepted=err[accept].mean() if accept.any() else np.nan,sensitivity_accepted=(dec&pos&accept).sum()/(pos&accept).sum() if (pos&accept).any() else np.nan))
    pd.DataFrame(summary).to_csv(out/'domain_summary.csv',index=False); print('domain calibration complete',flush=True)
    dc=[]
    for exp in ['nested_5fold','external_coinfection']:
        sub=a[a.experiment==exp]; ref=sub[sub.model=='rank_logistic']; prevalence=ref.y.mean()
        for t in np.arange(.01,.401,.01):
            for model,v in sub.groupby('model'):
                pred=v.probability>=t; tp=(pred&(v.y==1)).sum(); fp=(pred&(v.y==0)).sum(); dc.append(dict(experiment=exp,model=model,threshold=t,net_benefit=(tp-fp*t/(1-t))/len(v)))
            dc.extend([dict(experiment=exp,model='all',threshold=t,net_benefit=prevalence-(1-prevalence)*t/(1-t)),dict(experiment=exp,model='none',threshold=t,net_benefit=0)])
    dca=pd.DataFrame(dc); dca.to_csv(out/'decision_curve.csv',index=False)
    for exp,df in dca.groupby('experiment'):
        fig,ax=plt.subplots(figsize=(7,4.5))
        for name,v in df.groupby('model'): ax.plot(v.threshold,v.net_benefit,label=name)
        ax.set(xlabel='Threshold probability',ylabel='Net benefit',title=exp.replace('_',' ')); ax.set_ylim(-.15,.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'decision_curve_{exp}.png',dpi=300); plt.close(fig)
    (out/'provenance.json').write_text(json.dumps({'seed':SEED,'bootstrap_replicates':2000,'stability_replicates':100,'numpy':np.__version__,'pandas':pd.__version__,'python':sys.version,'post_hoc':True},indent=2)); print(pd.DataFrame(rows)[['experiment','model','AUROC','AUPRC','sensitivity','specificity']].round(3).to_string(index=False)); print(pd.DataFrame(summary).round(3).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--out',required=True); args=ap.parse_args()
    with threadpool_limits(limits=1): main(args.root,args.out)
