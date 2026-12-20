"""RespiraDx post hoc differential expression and cross-cohort rank association.
Usage: python 07_differential_expression.py RespiraDx_STEP06.zip output_dir
Requires numpy, pandas, scipy, matplotlib. No external reference or internet.
"""
import sys, zipfile, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib.metadata import version

src=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(src)
def read(name,**kw):
    with z.open(name) as f:
        return pd.read_csv(f,compression="gzip" if name.endswith(".gz") else None,**kw)
def load_pair(expr,meta):
    m=read(meta).set_index("gsm")
    x=read(expr).set_index("gsm")
    assert m.index.is_unique and x.index.is_unique and x.columns.is_unique
    assert set(m.index)==set(x.index)
    return x.loc[m.index],m
def bh(p):
    p=np.asarray(p); order=np.argsort(p); n=len(p)
    q=np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1]
    result=np.empty(n); result[order]=np.minimum(q,1)
    return result
def fit(Y,m,genes,adjust=[], continuous=[]):
    # Coefficient of bacterial component, robust HC3 standard errors.
    # All transformations and tests are association analyses, not classifier fitting.
    y=m["y"].to_numpy(float)
    cols=[np.ones(len(m)),y]
    names=["intercept","bacterial_component"]
    for v in adjust:
        d=pd.get_dummies(m[v].astype(str),drop_first=True,dtype=float)
        for k in d:
            cols.append(d[k].to_numpy()); names.append(v+":"+str(k))
    for v in continuous:
        a=m[v].to_numpy(float); cols.append((a-a.mean())/a.std()); names.append(v)
    X=np.column_stack(cols)
    if np.linalg.matrix_rank(X)!=X.shape[1]: raise ValueError(f"Rank-deficient design: {names}")
    A=np.linalg.pinv(X)
    b=A@Y
    resid=Y-X@b
    leverage=np.sum(X*A.T,axis=1)
    se=np.sqrt(((A[1]/(1-leverage))**2)@resid**2)
    beta=b[1]
    t=np.divide(beta,se,out=np.zeros_like(beta),where=se>0)
    df=len(m)-X.shape[1]
    p=2*stats.t.sf(np.abs(t),df)
    p[se==0]=1.
    ci=stats.t.ppf(.975,df)*se
    return pd.DataFrame({"ensembl":genes,"effect":beta,"se_hc3":se,"t":t,"p":p,"q_bh":bh(p),"ci_low":beta-ci,"ci_high":beta+ci}),{"n":len(m),"positive":int(y.sum()),"df":df,"design":names}
def label(m,positive,negative):
    m=m[m.diagnostic_group.isin([positive,negative])].copy()
    m["y"]=(m.diagnostic_group==positive).astype(int)
    return m
def keep_overlap(m,stratum):
    ok=m.groupby(stratum)["y"].nunique(); return m[m[stratum].isin(ok[ok==2].index)].copy()
def ranks(x,genes):
    a=x.loc[:,genes].to_numpy(dtype=float)
    assert np.isfinite(a).all()
    return (stats.rankdata(a,axis=1,method="average")-.5)/a.shape[1]
def add_symbols(d):
    return d.merge(mapping,on="ensembl",how="left",validate="one_to_one")
def write(d,name):
    add_symbols(d).sort_values("p").to_csv(out/name,index=False)

mapping=read("common_genes.csv")
assert mapping.ensembl.is_unique
common=mapping.ensembl.tolist()
x,m=load_pair("predict_counts.csv.gz","predict_metadata.csv")
e,em=load_pair("GSE60244_gene_expression.csv.gz","GSE60244_metadata.csv")
p,pm=load_pair("GSE261482_counts.csv.gz","GSE261482_metadata.csv")
for a in [x,e,p]:
    assert set(common).issubset(a.columns)
for a in [x,p]:
    # Check count properties across complete expression matrix.
    ar=a.to_numpy()
    assert np.isfinite(ar).all() and (ar>=0).all() and np.equal(ar,np.floor(ar)).all()
assert m.patient_id.is_unique and em.subject_id.is_unique
sizes=x.sum(axis=1).to_numpy(float)
assert (sizes>0).all()
cpm=x[common].to_numpy(float)/sizes[:,None]*1e6
logcpm=np.log2(cpm+.5)
m0=label(m,"bacterial_viral","viral")
m0["stratum"]=m0.site+"|"+m0.gse
m1=keep_overlap(m0,"stratum")
idx=m.index.get_indexer(m1.index)
# Unsupervised abundance filter within primary population.
mask=(cpm[idx]>=1).sum(axis=0)>=int(np.ceil(.10*len(idx)))
genes=np.asarray(common)[mask]
Y=logcpm[:,mask]
results={}; designs={}
def pred_de(name,meta,adjust=[],continuous=[]):
    d,design=fit(Y[m.index.get_indexer(meta.index)],meta,genes,adjust,continuous)
    results[name]=d; designs[name]=design
    write(d,name+".csv")
    return d
unadj=pred_de("predict_unadjusted_all",m0)
primary=pred_de("predict_stratified_primary",m1,["stratum"])
within_unadj=pred_de("predict_unadjusted_overlap",m1)
cc=m1.dropna(subset=["age_years","Gender"])
cc=keep_overlap(cc,"stratum")
pred_de("predict_stratified_demographic",cc,["stratum","Gender"],["age_years"])
hq=keep_overlap(m1[~m1.qc_flag_lt50.astype(bool)],"stratum")
pred_de("predict_stratified_qc",hq,["stratum"])
# Per-stratum sensitivity: estimates within each overlapping stratum.
by=[]
for s,mm in m1.groupby("stratum"):
    d,dd=fit(Y[m.index.get_indexer(mm.index)],mm,genes)
    d["stratum"]=s; d["n"]=len(mm); d["positive"]=int(mm.y.sum()); by.append(d)
pd.concat(by,ignore_index=True).merge(mapping,on="ensembl",how="left").to_csv(out/"predict_stratum_effects.csv.gz",index=False,compression="gzip")
# Rank-based associations use common gene space across platforms, then retain
# the identical primary abundance-filtered gene universe. Microarray and
# pediatric outcomes are analyzed separately; pediatric is a different endpoint.
for name,a,mm,positive,negative,adj,cont in [
    ("rank_predict_stratified",x,m1,"bacterial_viral","viral",["stratum"],[]),
    ("rank_GSE60244_coinfection",e,label(em,"bacterial_viral","viral"),"bacterial_viral","viral",["gender"],["age"]),
    ("rank_GSE261482_definite",p,label(pm,"bacterial","viral"),"bacterial","viral",[],[])
]:
    assert len(mm)>0,(name,mm.diagnostic_group.value_counts())
    rank=ranks(a.loc[mm.index],common)[:,mask]
    d,design=fit(rank,mm,genes,adj,cont)
    results[name]=d; designs[name]=design; write(d,name+".csv")
# Summary
summ=[]
for name,d in results.items():
    des=designs[name]
    summ.append({"analysis":name,"n":des["n"],"positive":des["positive"],"genes":len(d),"fdr_005":int((d.q_bh<.05).sum()),"up_fdr_005":int(((d.q_bh<.05)&(d.effect>0)).sum()),"down_fdr_005":int(((d.q_bh<.05)&(d.effect<0)).sum()),"min_q":d.q_bh.min()})
pd.DataFrame(summ).to_csv(out/"analysis_summary.csv",index=False)
# Concordance: descriptive, genes are correlated (no naive binomial inference).
comp=[]; base=results["rank_predict_stratified"].set_index("ensembl")
for name in ["rank_GSE60244_coinfection","rank_GSE261482_definite"]:
    ext=results[name].set_index("ensembl").loc[base.index]
    for subset,sel in [("all",np.ones(len(base),dtype=bool)),("primary_rank_top100",base.p.rank(method="first")<=100),("primary_rank_fdr005",base.q_bh<.05)]:
        a=base.effect[sel]; b=ext.effect[sel]
        comp.append({"comparison":name,"subset":subset,"genes":len(a),"spearman_effect":stats.spearmanr(a,b).statistic if len(a)>1 else np.nan,"sign_agreement":(np.sign(a)==np.sign(b)).mean() if len(a) else np.nan})
pd.DataFrame(comp).to_csv(out/"rank_concordance.csv",index=False)
# Compare primary DE with sensitivity analyses, based on fixed gene universe.
b=primary.set_index("ensembl")
sens=[]
for name in ["predict_unadjusted_all","predict_unadjusted_overlap","predict_stratified_demographic","predict_stratified_qc"]:
    d=results[name].set_index("ensembl").loc[b.index]
    sel=b.q_bh<.05
    sens.append({"comparison":name,"spearman_all":stats.spearmanr(b.effect,d.effect).statistic,"primary_fdr_genes":int(sel.sum()),"same_sign_among_primary_fdr":int((np.sign(b.effect[sel])==np.sign(d.effect[sel])).sum()),"also_fdr005":int((d.q_bh[sel]<.05).sum())})
pd.DataFrame(sens).to_csv(out/"sensitivity_concordance.csv",index=False)
# Candidate list with estimates from independent rank association and sensitivity.
cand=add_symbols(primary).sort_values("p")
for name in ["predict_stratified_demographic","predict_stratified_qc","rank_predict_stratified","rank_GSE60244_coinfection","rank_GSE261482_definite"]:
    dd=results[name].set_index("ensembl")
    cand[name+"_effect"]=cand.ensembl.map(dd.effect)
    cand[name+"_q"]=cand.ensembl.map(dd.q_bh)
cand.to_csv(out/"candidate_genes_all.csv",index=False)
m0.groupby(["stratum","diagnostic_group"]).size().unstack(fill_value=0).to_csv(out/"stratum_counts.csv")
# Publication-oriented figures; association analysis remains exploratory.
fig,ax=plt.subplots(figsize=(7,5))
sig=primary.q_bh<.05
ax.scatter(primary.effect[~sig],-np.log10(primary.p[~sig].clip(1e-300)),s=5,alpha=.25,label="BH q ≥ 0.05")
ax.scatter(primary.effect[sig],-np.log10(primary.p[sig].clip(1e-300)),s=10,alpha=.7,label="BH q < 0.05")
for _,r in cand.head(8).iterrows():
    ax.annotate(r.symbol,(r.effect,-np.log10(max(r.p,1e-300))),fontsize=8,xytext=(3,3),textcoords="offset points")
ax.axvline(0,linestyle="--",linewidth=.7)
ax.set(xlabel="Adjusted difference in log2(CPM + 0.5)",ylabel="−log10 nominal p",title="PREDICT-19: within-stratum differential expression")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/"volcano.png",dpi=300); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5))
ax.scatter(within_unadj.effect,primary.effect,s=5,alpha=.25)
lo=min(within_unadj.effect.min(),primary.effect.min()); hi=max(within_unadj.effect.max(),primary.effect.max())
ax.plot([lo,hi],[lo,hi],linestyle="--",linewidth=1)
ax.set(xlabel="Unadjusted effect (same 376 subjects)",ylabel="Country–accession adjusted effect",title="Sensitivity to geographical and technical adjustment")
fig.tight_layout(); fig.savefig(out/"confounding_effects.png",dpi=300); plt.close(fig)
for name in ["rank_GSE60244_coinfection","rank_GSE261482_definite"]:
    ext=results[name].set_index("ensembl").loc[base.index]
    fig,ax=plt.subplots(figsize=(6,5))
    ax.scatter(base.effect,ext.effect,s=5,alpha=.25,label="All tested genes")
    sel=base.p.rank(method="first")<=100
    ax.scatter(base.effect[sel],ext.effect[sel],s=12,alpha=.7,label="Development top 100")
    ax.axhline(0,linewidth=.7); ax.axvline(0,linewidth=.7)
    ax.set(xlabel="PREDICT-19 adjusted rank effect",ylabel="External rank effect",title=name.replace("rank_","").replace("_"," "))
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/(name+"_concordance.png"),dpi=300); plt.close(fig)
with open(out/"designs.json","w") as f: json.dump(designs,f,indent=2)
with open(out/"provenance.json","w") as f:
    json.dump({"input":src.name,"sha256":hashlib.file_digest(open(src,"rb"),"sha256").hexdigest(),"versions":{i:version(i) for i in ["numpy","pandas","scipy","matplotlib"]},"common_genes":len(common),"tested_genes":len(genes),"library_sizes":{"min":float(sizes.min()),"max":float(sizes.max())}},f,indent=2)
print(pd.DataFrame(summ).to_string(index=False))
print(cand[["symbol","effect","q_bh"]].head(15).to_string(index=False))
print(pd.DataFrame(comp).to_string(index=False))
