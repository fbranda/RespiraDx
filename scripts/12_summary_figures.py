import pathlib, argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();d=pathlib.Path(a.out)
g=pd.read_csv(d/'gene_stability.csv');g=g[g.original_25].sort_values('selection_frequency');fig,ax=plt.subplots(figsize=(6,8));ax.barh(g.symbol,g.selection_frequency);ax.set(xlim=(0,1.05),xlabel='Selection frequency',title='Stability of original 25 genes');fig.tight_layout();fig.savefig(d/'gene_stability.png',dpi=300);plt.close(fig)
b=pd.read_csv(d/'paired_bootstrap.csv');b=b[(b.experiment=='external_coinfection')&(b.metric=='AUROC')].sort_values('delta_comparator_minus_original');fig,ax=plt.subplots(figsize=(7,3.8));y=np.arange(len(b));x=b.delta_comparator_minus_original;ax.errorbar(x,y,xerr=[x-b.lower,b.upper-x],fmt='o',capsize=3);ax.axvline(0,linestyle='--',linewidth=1);ax.set_yticks(y,['Gene pairs','Within-stratum screen','FAM89A–IFI44L','PI3–IFI44L']);ax.set(xlabel='AUROC difference (alternative minus original)',title='Adult external validation: paired bootstrap');fig.tight_layout();fig.savefig(d/'paired_external_auc.png',dpi=300);plt.close(fig)
s=pd.read_csv(d/'domain_summary.csv');s=s[s['quantile']==.95].set_index('experiment').loc[['internal_split_calibrated','external_coinfection','pediatric_definite']];fig,ax=plt.subplots(figsize=(6,4));x=np.arange(3);ax.bar(x,s.coverage,label='Accepted');ax.bar(x,1-s.coverage,bottom=s.coverage,label='Abstained');ax.set_xticks(x,['Development OOF','Adult external','Pediatric']);ax.set(ylabel='Fraction of samples',ylim=(0,1.05),title='Split-calibrated domain compatibility');ax.legend();fig.tight_layout();fig.savefig(d/'domain_coverage.png',dpi=300);plt.close(fig)
