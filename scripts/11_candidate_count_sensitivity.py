"""Targeted post-hoc NB2 regression for the 25 selected genes, not genome-wide DE."""
import argparse, pathlib, zipfile, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

def main(root,out):
    root=pathlib.Path(root); out=pathlib.Path(out)
    fm=pd.read_csv(root/'RespiraDx_STEP04/final_model_genes.csv'); sf=pd.read_csv(root/'RespiraDx_STEP06_results/median_ratio_size_factors.csv').set_index('gsm')
    with zipfile.ZipFile(root/'RespiraDx_STEP06.zip') as z:
        m=pd.read_csv(z.open('predict_metadata.csv')).set_index('gsm').loc[sf.index]; x=pd.read_csv(z.open('predict_counts.csv.gz'),compression='gzip',usecols=['gsm']+fm.ensembl.tolist()).set_index('gsm').loc[sf.index]
    y=(m.diagnostic_group=='bacterial_viral').astype(int); strata=m.site+'|'+m.gse; design=pd.concat([pd.Series(1.,index=m.index,name='intercept'),y.rename('coinfection'),pd.get_dummies(strata,drop_first=True,dtype=float)],axis=1).astype(float); offset=np.log(sf.median_ratio_size_factor.values)
    assert np.linalg.matrix_rank(design)==design.shape[1]
    rows=[]
    for r in fm.itertuples():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                res=sm.NegativeBinomial(x[r.ensembl].values,design,offset=offset,loglike_method='nb2').fit(disp=0,maxiter=300,cov_type='HC0')
                ci=res.conf_int().loc['coinfection']/np.log(2)
                rows.append(dict(ensembl=r.ensembl,symbol=r.symbol,n=len(m),positive=int(y.sum()),log2_rate_ratio=res.params['coinfection']/np.log(2),ci_low=ci.iloc[0],ci_high=ci.iloc[1],p=res.pvalues['coinfection'],dispersion=res.params['alpha'],converged=res.mle_retvals.get('converged',False),warnings='; '.join(str(v.message) for v in w)))
            except Exception as e: rows.append(dict(ensembl=r.ensembl,symbol=r.symbol,n=len(m),positive=int(y.sum()),converged=False,warnings=str(e)))
    d=pd.DataFrame(rows); d['q_targeted_25']=np.nan; ok=d.converged & np.isfinite(d.p); d.loc[ok,'q_targeted_25']=multipletests(d.p.where(ok,1).fillna(1),method='fdr_bh')[1][ok]; d.to_csv(out/'candidate_nb2.csv',index=False); print(d[['symbol','log2_rate_ratio','p','q_targeted_25','converged']].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--out',required=True); a=p.parse_args()
    with threadpool_limits(limits=1): main(a.root,a.out)
