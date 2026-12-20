#!/usr/bin/env python3
"""RespiraDx: reconcile GEO count files and PREDICT-19 clinical/QC metadata.
Run from the project root: python scripts/02_build_manifest.py
No model training; unresolved links are excluded, not imputed.
"""
from pathlib import Path
import argparse, csv, gzip, re
import pandas as pd


def clean(x):
    return str(x).strip() if pd.notna(x) else ''


def read_geo(path):
    rows = {}
    with gzip.open(path, 'rt', encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith('!Sample_'):
                a = next(csv.reader([line.rstrip('\r\n')], delimiter='\t'))
                k = a[0][8:]
                while k in rows:
                    k += '_2'
                rows[k] = a[1:]
    return pd.DataFrame(rows)


def label(status):
    s = clean(status).lower()
    if 'fung' in s: return 'fungal_mixed'
    if s == 'control': return 'healthy_control'
    if s in {'sepsis', 'septic_shock'}: return 'sepsis_proxy'
    if 'co-infection' in s and 'bac' in s and 'viral' in s: return 'bacterial_viral'
    if s in {'covid-19','influenza_a','influenza_b','coronavirus'} or ('co-infection' in s and 'viral' in s): return 'viral'
    return 'unresolved'


def file_ids(path):
    m = re.fullmatch(r'(GSM\d+)_(.+?)\.counts(?:\.txt)?\.gz', path.name, re.I)
    return (m.group(1).upper(),m.group(2)) if m else ('','')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path.cwd())
    a = p.parse_args(); raw = a.root/'data/raw'; out = a.root/'results/cohort_audit'; out.mkdir(parents=True, exist_ok=True)
    clinical = pd.read_excel(raw/'GSE217948_1_PREDICT-19_clinical_data.xlsx')
    clinical['patient_id'] = clinical.Patient_ID.map(clean)
    assert clinical.patient_id.ne('').all() and clinical.patient_id.is_unique
    clinical['status_raw'] = clinical.Status.map(clean)
    clinical['diagnostic_group'] = clinical.status_raw.map(label)
    clinical['site'] = clinical.RecruitmentSite.map(clean).replace({'Melbourne':'Australia','Singapoure':'Singapore'})
    clinical['age_years'] = pd.to_numeric(clinical.Age, errors='coerce')
    q = pd.read_excel(raw/'GSE217948_2_PREDICT-19_RNA_samples_and_data_quality.xlsx')
    q = q[q['GEO accession'].notna()].copy()
    q['gsm_excel'] = q['GEO accession'].map(clean).str.upper()
    q['sample_id'] = q['Sample identifier'].map(clean)
    q['patient_id'] = q['Patient Identifier'].map(clean)
    q['unique_mapping_fraction'] = pd.to_numeric(q['Uniquely mapped reads (%)'],errors='coerce')
    q['raw_reads'] = pd.to_numeric(q['Number of raw reads'],errors='coerce')
    assert q.sample_id.is_unique
    assert set(q.patient_id) == set(clinical.patient_id)
    q[q.gsm_excel.duplicated(False)].to_csv(out/'duplicate_gsm_excel.csv',index=False)
    q = q.merge(clinical[['patient_id','status_raw','diagnostic_group','site','age_years','Gender']],on='patient_id',validate='many_to_one')
    q['day_suffix'] = [int(m.group(1)) if (m:=re.fullmatch(re.escape(pid)+r'd(\d+)',sid)) else pd.NA for sid,pid in zip(q.sample_id,q.patient_id)]
    q['day_suffix'] = q.day_suffix.astype('Int64')
    q['unsuffixed'] = q.sample_id.eq(q.patient_id)
    by_sid = q.set_index('sample_id')
    geo_tables=[]; files=[]
    for gse in ('GSE217948','GSE282464'):
        g=read_geo(raw/f'{gse}_series_matrix.txt.gz'); g['gse']=gse; geo_tables.append(g)
        folder=raw/f'{gse}_counts'
        if not folder.is_dir(): raise FileNotFoundError(folder)
        for f in sorted(folder.rglob('*.gz')):
            gsm,sid=file_ids(f)
            files.append({'gse':gse,'gsm':gsm,'file_sample_id':sid,'count_path':str(f.relative_to(a.root))})
    geo=pd.concat(geo_tables,ignore_index=True); geo['gsm']=geo.geo_accession.map(clean)
    assert geo.gsm.is_unique, 'Duplicate GEO accessions across series'
    geo.to_csv(out/'predict_geo_metadata.csv',index=False)
    f=pd.DataFrame(files)
    f['duplicate_file_gsm']=f.gsm.duplicated(False)
    f['duplicate_file_sid']=f.file_sample_id.duplicated(False)
    f=f.merge(geo[['gsm','gse']],on=['gsm','gse'],how='left',indicator='geo_match',validate='many_to_one')
    rows=[]
    for r in f.to_dict('records'):
        sid=r['file_sample_id']; gsm=r['gsm']
        if not sid or not gsm: status='unparsed_filename'
        elif r['geo_match']!='both': status='missing_geo_metadata'
        elif r['duplicate_file_gsm'] or r['duplicate_file_sid']: status='duplicate_file_identifier'
        elif sid not in by_sid.index: status='sample_id_not_in_excel'
        else:
            record=by_sid.loc[sid].to_dict(); r.update(record)
            status='exact' if record['gsm_excel']==gsm else 'gsm_conflict'
            if status=='exact' and (q.gsm_excel==gsm).sum()>1: status='duplicate_excel_gsm'
        r['link_status']=status; rows.append(r)
    manifest=pd.DataFrame(rows)
    manifest['eligible_link']=manifest.link_status.eq('exact')
    manifest['qc_flag_lt50']=manifest.unique_mapping_fraction.lt(.5)
    # Conservative primary cohort: do not use ambiguous links; among verified samples
    # select the earliest observed explicit day, or a sole undated sample. Do not
    # assume that an unsuffixed sample and a dated sample have known temporal order.
    candidates=manifest[manifest.eligible_link].copy()
    selected=[]; exclusions=[]
    for pid, original in q.groupby('patient_id'):
        group=candidates[candidates.patient_id.eq(pid)]
        if len(original)==1:
            target=original.iloc[0].sample_id
        elif original.day_suffix.isna().any():
            exclusions.append({'patient_id':pid,'reason':'multiple_samples_with_unknown_temporal_order'}); continue
        else:
            earliest=original[original.day_suffix.eq(original.day_suffix.min())]
            if len(earliest)!=1:
                exclusions.append({'patient_id':pid,'reason':'tied_earliest_day'}); continue
            target=earliest.iloc[0].sample_id
        match=group[group.file_sample_id.eq(target)]
        if len(match)!=1:
            exclusions.append({'patient_id':pid,'reason':'earliest_or_sole_sample_link_unresolved'}); continue
        selected.append(match.index[0])
    manifest['selected_patient_sample']=manifest.index.isin(selected)
    manifest.to_csv(out/'predict_sample_manifest.csv',index=False)
    primary=manifest.loc[selected].copy()
    primary.to_csv(out/'predict_patient_manifest.csv',index=False)
    pd.DataFrame(exclusions,columns=['patient_id','reason']).to_csv(out/'patient_selection_exclusions.csv',index=False)
    clinical.to_csv(out/'clinical_curated.csv',index=False)
    q.to_csv(out/'qc_curated.csv',index=False)
    # A missing original earliest sample can bias selection; report it explicitly.
    print('CLINICAL SUBJECTS:',len(clinical),'QC ROWS:',len(q),'UNIQUE QC GSM:',q.gsm_excel.nunique())
    print('GEO RECORDS:',len(geo),'COUNT FILES:',len(f))
    print('\nLINK STATUS\n',manifest.link_status.value_counts().to_string())
    print('\nCLINICAL CLASS COUNTS\n',clinical.diagnostic_group.value_counts().to_string())
    print('\nPATIENT-LEVEL VERIFIED SELECTION\n',primary.diagnostic_group.value_counts().to_string())
    print('\nCLASS BY RECRUITMENT SITE\n',pd.crosstab(primary.diagnostic_group,primary.site).to_string())
    print('\nQC <50% mapping (flag only)\n',primary.qc_flag_lt50.value_counts().to_string())
    print('\nPATIENT SELECTION EXCLUSIONS:',len(exclusions))
    if exclusions: print(pd.DataFrame(exclusions).reason.value_counts().to_string())
    print('\nEXTERNAL COHORTS:')
    for gse in ('GSE60244','GSE261482'):
        g=read_geo(raw/f'{gse}_series_matrix.txt.gz'); g.to_csv(out/f'{gse}_metadata.csv',index=False)
        if gse=='GSE60244': print(gse,g.source_name_ch1.value_counts().to_string())
        else:
            for col in g.columns:
                if col.startswith('characteristics_ch1') and g[col].str.startswith('etiology:',na=False).any(): print(gse,g[col].value_counts().to_string())
    print('\nPLATFORM ANNOTATION EXISTS:',(raw/'GPL10558_family.soft.gz').exists())
    print('OUTPUT:',out)

if __name__=='__main__': main()
