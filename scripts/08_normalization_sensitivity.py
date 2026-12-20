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
common=mapping.ensembl.tolist()
m=read("predict_metadata.csv").set_index("gsm")
m0=label(m,"bacterial_viral","viral"); m0["stratum"]=m0.site+"|"+m0.gse
m1=keep_overlap(m0,"stratum")
primary=pd.read_csv(out/"predict_stratified_primary.csv").set_index("ensembl")
genes=primary.index.tolist()
x=read("predict_counts.csv.gz",usecols=["gsm"]+common).set_index("gsm").loc[m1.index]
a=x.to_numpy(float)
# Median-of-ratios size factors, reference genes with positive count in all subjects.
ref=(a>0).all(axis=0)
gm=np.exp(np.log(a[:,ref]).mean(axis=0))
sf=np.median(a[:,ref]/gm,axis=1); sf=sf/np.exp(np.mean(np.log(sf)))
assert (sf>0).all() and np.isfinite(sf).all()
Y=np.log2(x[genes].to_numpy(float)/sf[:,None]+.5)
d,design=fit(Y,m1,genes,["stratum"])
write(d,"predict_stratified_median_ratio.csv")
dd=d.set_index("ensembl").loc[primary.index]
sel=primary.q_bh<.05
summary={"n":len(m1),"reference_genes":int(ref.sum()),"tested_genes":len(d),"fdr_005":int((d.q_bh<.05).sum()),"up_fdr_005":int(((d.q_bh<.05)&(d.effect>0)).sum()),"down_fdr_005":int(((d.q_bh<.05)&(d.effect<0)).sum()),"spearman_effect_vs_cpm":stats.spearmanr(primary.effect,dd.effect).statistic,"same_sign_among_primary_fdr":int((np.sign(primary.effect[sel])==np.sign(dd.effect[sel])).sum()),"also_fdr005":int((dd.q_bh[sel]<.05).sum())}
pd.DataFrame([summary]).to_csv(out/"normalization_sensitivity.csv",index=False)
pd.DataFrame({"gsm":m1.index,"median_ratio_size_factor":sf}).to_csv(out/"median_ratio_size_factors.csv",index=False)
print(summary)

fig,ax=plt.subplots(figsize=(6,5))
ax.scatter(primary.effect,dd.effect,s=5,alpha=.25)
ax.axhline(0,linewidth=.7);ax.axvline(0,linewidth=.7)
ax.set(xlabel="Library-size log-CPM effect",ylabel="Median-of-ratios log-count effect",title="Sensitivity to RNA-seq normalization")
fig.tight_layout();fig.savefig(out/"normalization_effects.png",dpi=300);plt.close(fig)
