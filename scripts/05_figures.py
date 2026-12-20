import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from scipy.stats import beta
out=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'results/step04')
pred=pd.read_csv(out/'predictions.csv')
res=pd.read_csv(out/'performance.csv')
rc=pd.read_csv(out/'risk_coverage.csv')
figdir=out/'figures';figdir.mkdir(exist_ok=True)
names={'nested_5fold':'Internal nested CV','external_coinfection':'External microarray (coinfection)','external_any_bacterial':'External microarray (any bacterial)','pediatric_definite':'Pediatric definite'}
def save(fig,name):
    fig.tight_layout()
    fig.savefig(figdir/(name+'.png'),dpi=300,bbox_inches='tight')
    plt.close(fig)
for kind in ['roc','pr','calibration','score_distribution']:
    fig,ax=plt.subplots(figsize=(7.5,5))
    for j,(name,label) in enumerate(names.items()):
        q=pred[(pred.experiment==name)&(pred.model=='rank_logistic')]
        r=res[(res.experiment==name)&(res.model=='rank_logistic')].iloc[0]
        if kind=='roc':
            a,b,_=roc_curve(q.y,q.probability);ax.plot(a,b,label=f'{label} ({r.AUROC:.3f})')
        elif kind=='pr':
            a,b,_=precision_recall_curve(q.y,q.probability);ax.plot(b,a,label=f'{label} ({r.AUPRC:.3f}; prev. {r.prevalence:.2f})')
        elif kind=='calibration':
            a,b=calibration_curve(q.y,q.probability,n_bins=5,strategy='quantile');ax.plot(b,a,'o-',label=label)
        else:
            for yy in [0,1]:
                v=q.loc[q.y==yy,'probability'].to_numpy()
                rng=np.random.default_rng(2026+j*2+yy)
                ax.scatter(j+(yy-.5)*.24+rng.uniform(-.07,.07,len(v)),v,s=8,alpha=.45,label=('Reference negative' if yy==0 else 'Reference positive') if j==0 else None,color=f'C{yy}')
    if kind=='roc':
        ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='Sensitivity',title='Discrimination across validation settings')
    elif kind=='pr':
        ax.set(xlabel='Recall',ylabel='Precision',title='Precision–recall performance')
    elif kind=='calibration':
        ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='Mean predicted probability',ylabel='Observed positive fraction',title='Calibration across validation settings',xlim=(0,1),ylim=(0,1))
    else:
        ax.set_xticks(range(len(names)),['Internal CV','Microarray\ncoinfection','Microarray\nany bacterial','Pediatric\ndefinite']);ax.set(ylabel='Predicted probability',title='Predicted score distributions')
    ax.legend(fontsize=8,loc='best');save(fig,kind)
fig,ax=plt.subplots(figsize=(7.5,5))
for name,label in names.items():
    q=rc[rc.experiment==name].sort_values('coverage')
    ax.plot(q.coverage,q.error,'o-',label=label)
ax.set(xlabel='Coverage (retained fraction)',ylabel='Observed misclassification rate',title='Retrospective risk–coverage analysis');ax.legend(fontsize=8);save(fig,'risk_coverage')
fig,ax=plt.subplots(figsize=(8,4.7))
r=res[res.model=='rank_logistic'].copy()
r=r[~r.experiment.str.startswith('heldout_accession') & (r.experiment!='pediatric_probable')]
labels={'nested_5fold':'Internal nested CV','heldout_country_Australia':'Australia held out','heldout_country_Czech Republic':'Czech Republic held out','heldout_country_France':'France held out',**names}
ax.barh([labels.get(v,v) for v in r.experiment],r.AUROC)
ax.axvline(.5,linestyle='--',color='gray');ax.set(xlim=(0,1),xlabel='AUROC',title='Diagnostic discrimination under distribution shift');ax.invert_yaxis();save(fig,'transportability')
def cp(k,n):
    if n==0:return (np.nan,np.nan)
    return (0 if k==0 else beta.ppf(.025,k,n-k+1),1 if k==n else beta.ppf(.975,k+1,n-k))
rows=[]
for _,r in res.iterrows():
    for name,k,n in [('sensitivity',r.tp,r.tp+r.fn),('specificity',r.tn,r.tn+r.fp)]:
        lo,hi=cp(int(k),int(n))
        rows.append(dict(experiment=r.experiment,model=r.model,metric=name,successes=k,denominator=n,lower=lo,upper=hi))
pd.DataFrame(rows).to_csv(out/'threshold_exact_intervals.csv',index=False)
