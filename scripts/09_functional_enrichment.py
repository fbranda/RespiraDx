
import argparse, gzip, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def bh(p):
    p=np.asarray(p); order=np.argsort(p); n=len(p)
    q=np.empty(n); q[order]=np.minimum(1,np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1])
    return q

def hc3(Y, X):
    inv=np.linalg.inv(X.T@X); P=inv@X.T
    beta=P@Y; h=np.sum(X*P.T,axis=1)
    res=(Y-X@beta)/(1-h[:,None])
    se=np.sqrt((P[1]**2)@res**2)
    t=np.divide(beta[1],se,out=np.zeros_like(se),where=se>0)
    p=2*stats.t.sf(abs(t),len(X)-X.shape[1])
    return beta[1],se,t,p

def gsea_es(positions, weights, n):
    k=positions.shape[-1]
    w=weights[positions]
    total=w.sum(axis=-1,keepdims=True)
    w=np.divide(w,total,out=np.full_like(w,1/k),where=total>0)
    hit=np.cumsum(w,axis=-1)
    miss=(positions-np.arange(k))/(n-k)
    a=np.max(hit-miss,axis=-1)
    b=np.min(hit-w-miss,axis=-1)
    return np.where(a>=-b,a,b)

def hallmark_gsea(table, sets, contrast, rng, permutations):
    ranked=table.sort_values(["t","symbol"],ascending=[False,True])
    symbols=ranked.symbol.to_numpy(); ix={s:i for i,s in enumerate(symbols)}
    w=abs(ranked.t.to_numpy()); n=len(w); rows=[]; cache={}
    for name,collection,members in sets:
        if collection!="Hallmark": continue
        pos=np.array(sorted(ix[s] for s in members if s in ix),dtype=int); k=len(pos)
        if not 15<=k<=500: continue
        es=float(gsea_es(pos,w,n))
        if k not in cache:
            rand=np.array([np.sort(rng.choice(n,k,replace=False)) for _ in range(permutations)])
            cache[k]=gsea_es(rand,w,n)
        null=cache[k]; side=abs(null)
        nes=es/side.mean(); p=(1+np.sum(side>=abs(es)))/(1+len(side))
        rows.append(dict(contrast=contrast,pathway=name,size=k,ES=es,NES=nes,p=p,permutations=permutations,null_type="two_sided_absolute_ES"))
    df=pd.DataFrame(rows); df["q_bh"]=bh(df.p)
    return df.sort_values("p")

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("gmt_zip"); pa.add_argument("step03_zip"); pa.add_argument("step06_zip"); pa.add_argument("out")
    pa.add_argument("--permutations",type=int,default=3000); args=pa.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.gmt_zip) as z:
        sets=[]
        for n in sorted(z.namelist()):
            if not n.endswith(".gmt"): continue
            c="Hallmark" if n.startswith("h.") else ("Reactome" if "reactome" in n else "GO_BP")
            for line in z.read(n).decode().splitlines():
                p=line.split("\t"); sets.append((p[0],c,set(p[2:])))
    files={"PREDICT_logCPM":"predict_stratified_primary.csv",
           "PREDICT_median_ratio":"predict_stratified_median_ratio.csv",
           "PREDICT_rank":"rank_predict_stratified.csv",
           "adult_rank":"rank_GSE60244_coinfection.csv",
           "pediatric_rank":"rank_GSE261482_definite.csv"}
    with zipfile.ZipFile(args.step06_zip) as z:
        tables={c:pd.read_csv(z.open(next(n for n in z.namelist() if n.split("/")[-1]==f))) for c,f in files.items()}
    base=tables["PREDICT_logCPM"].sort_values("ensembl")
    assert base.symbol.is_unique and base.ensembl.is_unique
    for t in tables.values(): assert set(t.ensembl)==set(base.ensembl)
    symbols=base.symbol.to_numpy(); genes=base.ensembl.to_numpy()
    idx={s:i for i,s in enumerate(symbols)}
    records=[]; ri=[]; ci=[]; vals=[]
    for name,collection,members in sets:
        indices=sorted(idx[s] for s in members if s in idx)
        k=len(indices)
        if not 15<=k<=500: continue
        j=len(records)
        records.append(dict(pathway=name,collection=collection,size=k,original_size=len(members)))
        ri.extend(indices); ci.extend([j]*k); vals.extend([1/k]*k)
    W=sparse.csc_matrix((vals,(ri,ci)),shape=(len(genes),len(records)))
    info=pd.DataFrame(records)
    info.to_csv(out/"pathway_universe.csv",index=False)
    # Pathway-level sample scores: arithmetic mean of within-sample fractional ranks of member genes.
    results=[]; sample_counts={}
    with zipfile.ZipFile(args.step03_zip) as z:
        for cohort,contrast in [("predict","PREDICT_rank"),("GSE60244","adult_rank"),("GSE261482","pediatric_rank")]:
            m=pd.read_csv(z.open(cohort+"_metadata.csv")).set_index("gsm")
            with z.open(cohort+"_ranks.csv.gz") as f:
                R=pd.read_csv(f,compression="gzip",index_col="gsm",usecols=["gsm",*genes]).loc[:,genes]
            assert m.index.is_unique and R.index.is_unique and set(m.index)==set(R.index)
            positive="bacterial" if cohort=="GSE261482" else "bacterial_viral"
            m=m[m.diagnostic_group.isin(["viral",positive])].copy()
            if cohort=="predict":
                m["stratum"]=m.site+"|"+m.gse
                eligible=m.groupby("stratum").diagnostic_group.nunique()
                m=m[m.stratum.isin(eligible[eligible==2].index)]
            if cohort=="GSE60244": m=m.dropna(subset=["age","gender"])
            y=(m.diagnostic_group==positive).astype(float).to_numpy()
            X=[np.ones(len(m)),y]
            if cohort=="predict":
                X.extend(pd.get_dummies(m.stratum,drop_first=True,dtype=float).to_numpy().T)
            if cohort=="GSE60244":
                X.extend([(m.age-m.age.mean()).to_numpy(),(m.gender=="M").astype(float).to_numpy()])
            X=np.column_stack(X)
            Y=R.loc[m.index].to_numpy(dtype=float)@W
            eff,se,t,p=hc3(Y,X)
            tab=info.copy(); tab["contrast"]=contrast; tab["n"]=len(m); tab["positive"]=int(y.sum())
            tab["effect"]=eff; tab["se_hc3"]=se; tab["t"]=t; tab["p"]=p
            tab["q_collection"]=tab.groupby("collection").p.transform(bh)
            tab["q_all"]=bh(tab.p)
            tab["ci_low"]=eff-stats.t.ppf(.975,len(m)-X.shape[1])*se
            tab["ci_high"]=eff+stats.t.ppf(.975,len(m)-X.shape[1])*se
            results.append(tab); sample_counts[contrast]=[len(m),int(y.sum())]
    scores=pd.concat(results,ignore_index=True); scores.to_csv(out/"pathway_sample_scores.csv",index=False)
    # Competitive gene-rank analysis: Mann-Whitney normal approximation on signed gene-level t.
    # This ignores intergene dependence; p/q are exploratory, not confirmatory.
    ranks=[]
    k=info["size"].to_numpy(); N=len(genes)
    for contrast,table in tables.items():
        v=table.set_index("ensembl").loc[genes,"t"].to_numpy()
        r=stats.rankdata(v)
        mean=np.asarray(r@W).ravel()
        tie_counts=np.unique(v,return_counts=True)[1].astype(float)
        tie=1-np.sum(tie_counts**3-tie_counts)/(N**3-N)
        u=k*(mean-(k+1)/2)
        sd=np.sqrt(k*(N-k)*(N+1)*tie/12)
        z=(u-k*(N-k)/2)/sd
        p=2*stats.norm.sf(abs(z))
        tab=info.copy(); tab["contrast"]=contrast; tab["rank_auc"]=u/(k*(N-k)); tab["z"]=z; tab["p"]=p
        tab["q_collection"]=tab.groupby("collection").p.transform(bh); tab["q_all"]=bh(tab.p)
        ranks.append(tab)
    comp=pd.concat(ranks,ignore_index=True); comp.to_csv(out/"competitive_rank_enrichment.csv",index=False)
    rng=np.random.default_rng(20261220)
    gsea=pd.concat([hallmark_gsea(t,sets,c,rng,args.permutations) for c,t in tables.items()],ignore_index=True)
    gsea.to_csv(out/"hallmark_preranked_gsea.csv",index=False)
    # Compact outputs
    summary=scores.groupby(["contrast","collection"]).agg(tested=("pathway","size"),significant_collection=("q_collection",lambda x:(x<.05).sum()),significant_all=("q_all",lambda x:(x<.05).sum())).reset_index()
    summary.to_csv(out/"pathway_summary.csv",index=False)
    a=scores.pivot(index=["collection","pathway"],columns="contrast",values="effect")
    q=scores.pivot(index=["collection","pathway"],columns="contrast",values="q_collection")
    a.columns=[c+"_effect" for c in a]; q.columns=[c+"_q" for c in q]
    joined=a.join(q).reset_index(); joined.to_csv(out/"pathway_cross_cohort.csv",index=False)
    rows=[]
    for col in ["Hallmark","Reactome","GO_BP"]:
        v=joined[joined.collection==col]
        for c in ["adult_rank","pediatric_rank"]:
            for name,subset in [("all",v),("development_q_lt_0.05",v[v.PREDICT_rank_q<.05])]:
                x=subset.PREDICT_rank_effect; y=subset[c+"_effect"]
                rho=stats.spearmanr(x,y).statistic if len(x)>1 else np.nan
                rows.append(dict(collection=col,external=c,subset=name,n=len(x),spearman=rho,direction_agreement=float(np.mean(np.sign(x)==np.sign(y))) if len(x) else np.nan,both_q_lt_0_05=int(((subset.PREDICT_rank_q<.05)&(subset[c+"_q"]<.05)).sum())))
    pd.DataFrame(rows).to_csv(out/"pathway_concordance.csv",index=False)
    # figures
    hp=gsea.pivot(index="pathway",columns="contrast",values="NES")
    order=hp.PREDICT_median_ratio.sort_values().index
    cols=["PREDICT_logCPM","PREDICT_median_ratio","PREDICT_rank","adult_rank","pediatric_rank"]
    fig,ax=plt.subplots(figsize=(8,12))
    im=ax.imshow(hp.loc[order,cols],aspect="auto",cmap="RdBu_r",vmin=-3,vmax=3)
    ax.set_yticks(range(len(order)),[x.replace("HALLMARK_","").replace("_"," ").title() for x in order],fontsize=7)
    ax.set_xticks(range(len(cols)),["Log-CPM","Median ratio","Development rank","Adult rank","Pediatric rank"],rotation=35,ha="right")
    fig.colorbar(im,ax=ax,label="Signed normalized ES (absolute gene-set null)",shrink=.6)
    fig.tight_layout(); fig.savefig(out/"hallmark_gsea_heatmap.png",dpi=300); plt.close(fig)
    v=joined[joined.collection=="Hallmark"]
    fig,ax=plt.subplots(figsize=(7,5))
    for c,label,marker in [("adult_rank","Adult coinfection","o"),("pediatric_rank","Pediatric bacterial vs viral","^")]:
        ax.scatter(v.PREDICT_rank_effect,v[c+"_effect"],label=label,marker=marker,alpha=.7)
    ax.axhline(0,color="grey",lw=.8); ax.axvline(0,color="grey",lw=.8)
    ax.set(xlabel="Development adjusted mean-rank difference",ylabel="External mean-rank difference")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/"hallmark_cross_cohort.png",dpi=300); plt.close(fig)
    prov={"sample_counts":sample_counts,"input_sha256":{Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [args.gmt_zip,args.step03_zip,args.step06_zip]},"versions":{"numpy":np.__version__,"pandas":pd.__version__,"scipy":__import__("scipy").__version__},"seed":20261220,"permutations":args.permutations}
    (out/"provenance.json").write_text(json.dumps(prov,indent=2))
    print(summary.to_string(index=False))
if __name__=="__main__": main()
