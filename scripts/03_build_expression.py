#!/usr/bin/env python3
"""RespiraDx step 03: label-independent gene mapping and expression matrices.

Input: verified patient manifest, per-sample HTSeq counts, adult GEO matrix,
pediatric raw counts, GPL10558 annotation and pinned GENCODE v44 GTF.
No model fitting, outcome-driven filtering, or cross-cohort batch correction.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gene_ids(values):
    return pd.Index(values).astype(str).str.strip().str.replace(
        r"\.\d+$", "", regex=True
    )


def numeric_matrix(df, context, counts=False):
    df = df.apply(pd.to_numeric, errors="raise")
    v = df.to_numpy(dtype=float)
    require(np.isfinite(v).all(), f"{context}: nonfinite expression values")
    if counts:
        require((v >= 0).all() and (v == np.floor(v)).all(),
                f"{context}: negative or noninteger counts")
    return df


def gencode_map(path):
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = dict(re.findall(r'(\w+) "([^"]+)"', fields[8]))
            if attrs.get("gene_id") and attrs.get("gene_name"):
                rows.append((attrs["gene_id"], attrs["gene_name"],
                             attrs.get("gene_type", "")))
    g = pd.DataFrame(rows, columns=["ensembl", "symbol", "gene_type"])
    g["ensembl"] = gene_ids(g["ensembl"])
    g = g[g.ensembl.str.fullmatch(r"ENSG\d+")].drop_duplicates()
    # Do not silently resolve one-to-many mappings.
    g = g[~g.ensembl.duplicated(keep=False) & ~g.symbol.duplicated(keep=False)]
    require(len(g) > 0, "GENCODE gene mapping is empty")
    return g


def platform_map(path, g):
    with gzip.open(path, "rt") as f:
        header = next((line for line in f if line.startswith("ID\t")), None)
        require(header is not None, "GPL10558 annotation header not found")
        lines = [header]
        for line in f:
            if line.startswith("!platform_table_end"):
                break
            lines.append(line)
    a = pd.read_csv(io.StringIO("".join(lines)), sep="\t", dtype=str,
                    usecols=["ID", "Gene symbol"])
    a = a.rename(columns={"ID": "probe", "Gene symbol": "symbol"})
    a = a.dropna().copy()
    a["symbol"] = a.symbol.str.strip()
    a = a[a.probe.str.fullmatch(r"ILMN_\d+")]
    a = a[~a.probe.duplicated(keep=False)]
    # Conservative exact symbol matching to a unique Ensembl ID.
    a = a.merge(g, on="symbol", how="inner", validate="many_to_one")
    return a


def geo_series(path, expression=False):
    meta = {}
    table = []
    inside = False
    with gzip.open(path, "rt", errors="strict") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                inside = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if line.startswith("!Sample_"):
                row = next(csv.reader([line], delimiter="\t"))
                key = row[0][8:]
                meta.setdefault(key, []).append(row[1:])
            elif inside and expression:
                table.append(line)
    require("geo_accession" in meta, f"{path}: missing GSM metadata")
    ids = meta["geo_accession"][0]
    require(len(set(ids)) == len(ids), f"{path}: duplicate GSM")
    out = pd.DataFrame(index=pd.Index(ids, name="gsm"))
    for field in ("title", "source_name_ch1"):
        if field in meta:
            out[field] = meta[field][0]
    for vals in meta.get("characteristics_ch1", []):
        for gsm, val in zip(ids, vals):
            key, sep, value = val.partition(":")
            if sep:
                col = key.strip().lower().replace(" ", "_")
                if col not in out.columns:
                    out[col] = None
                old = out.at[gsm, col]
                require(old is None or pd.isna(old) or old == value.strip(),
                        f"{path}: conflicting {col} for {gsm}")
                out.at[gsm, col] = value.strip()
    if not expression:
        return out, None
    require(bool(table), f"{path}: missing expression table")
    x = pd.read_csv(io.StringIO("".join(table)), sep="\t", index_col=0)
    require(x.index.is_unique and x.columns.is_unique,
            f"{path}: duplicate expression identifiers")
    require(set(x.columns) == set(ids), f"{path}: matrix/GSM mismatch")
    x = numeric_matrix(x.loc[:, ids], str(path))
    return out, x


def read_htseq(path):
    x = pd.read_csv(path, sep="\t", header=None, names=["gene", "count"],
                    dtype={"gene": str})
    x = x[x.gene.str.match(r"^ENSG\d+(?:\.\d+)?$", na=False)].copy()
    x["gene"] = gene_ids(x.gene)
    require(x.gene.is_unique and len(x) > 0, f"{path}: invalid gene IDs")
    x = numeric_matrix(x.set_index("gene"), str(path), counts=True)
    require(x["count"].sum() > 0, f"{path}: zero count library")
    return x["count"].astype("int64")


def write_expr(x, path):
    # Output samples x genes for scikit-learn, with explicit sample IDs.
    x.T.rename_axis("gsm").to_csv(path, compression="gzip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument("--min-common-genes", type=int, default=1000)
    args = parser.parse_args()
    root = args.root.resolve()
    raw = root / "data/raw"
    out = root / "data/processed"
    audit = root / "results/expression_audit"
    out.mkdir(parents=True, exist_ok=True)
    audit.mkdir(parents=True, exist_ok=True)

    manifest_path = root / "results/cohort_audit/predict_patient_manifest.csv"
    m = pd.read_csv(manifest_path, dtype={"gsm": str, "patient_id": str})
    for k in ("gsm", "patient_id", "count_path"):
        require(m[k].notna().all() and m[k].is_unique, f"Manifest: invalid {k}")
    require(m.link_status.eq("exact").all(), "Manifest: unresolved links")
    require(m.selected_patient_sample.astype(str).str.lower().eq("true").all(),
            "Manifest: nonselected sample included")
    m = m.set_index("gsm")
    gtf = raw / "gencode.v44.annotation.gtf.gz"
    annot = raw / "GPL10558.annot.gz"
    g = gencode_map(gtf)
    a = platform_map(annot, g)
    a.to_csv(audit / "probe_gene_mapping.csv", index=False)
    print("GENCODE unique gene-symbol pairs:", len(g), flush=True)
    print("GPL10558 mapped probes:", len(a), "genes:", a.ensembl.nunique(),
          flush=True)

    counts = {}
    qc = []
    for i, (gsm, row) in enumerate(m.iterrows(), 1):
        path = root / row.count_path
        require(path.is_file() and path.name.startswith(gsm + "_"),
                f"Count file missing or GSM mismatch: {path}")
        y = read_htseq(path)
        counts[gsm] = y
        qc.append({"gsm": gsm, "library_size": int(y.sum()),
                   "detected_genes": int((y > 0).sum()),
                   "gene_rows": len(y)})
        if i % 100 == 0:
            print("Read PREDICT-19 samples:", i, flush=True)
    qc = pd.DataFrame(qc)
    qc.to_csv(audit / "predict_count_qc.csv", index=False)
    # Inner join is based on gene identifiers, not expression or class labels.
    pred = pd.concat(counts, axis=1, join="inner")
    require(pred.columns.equals(m.index), "PREDICT sample order mismatch")
    require(len(pred) > 0, "No shared count IDs in PREDICT samples")
    print("PREDICT common count matrix:", pred.shape, flush=True)

    adult_path = raw / "GSE60244_series_matrix.txt.gz"
    adult_m, probes = geo_series(adult_path, expression=True)
    label = adult_m["condition"].str.upper().map({
        "VIRUS": "viral", "BACTERIA": "bacterial",
        "COINFECTION": "bacterial_viral", "HEALTHY CONTROL": "healthy_control"})
    require(label.notna().all(), "GSE60244: unknown condition")
    adult_m["diagnostic_group"] = label
    require(adult_m["subject_id"].is_unique and adult_m.subject_id.notna().all(),
            "GSE60244: nonunique or missing subject identifiers")
    a_used = a[a.probe.isin(probes.index)].set_index("probe")
    adult = probes.loc[a_used.index].copy()
    adult.index = a_used.ensembl
    # Fixed median across mapped probes, without looking at outcomes.
    adult = adult.groupby(level=0).median()
    print("GSE60244 mapped expression:", adult.shape, flush=True)

    ped_path = raw / "GSE261482_Counts_raw_data.csv.gz"
    ped_m, _ = geo_series(raw / "GSE261482_series_matrix.txt.gz")
    numbers = ped_m.title.str.extract(r"^Sample\s+(\d+)_", expand=False)
    require(numbers.notna().all() and numbers.is_unique,
            "GSE261482: ambiguous sample numbers in GEO titles")
    ped_m["sample_number"] = numbers
    ped = pd.read_csv(ped_path, sep=";", index_col=0)
    ped.index = gene_ids(ped.index)
    ped.columns = ped.columns.astype(str).str.strip()
    require(ped.index.is_unique and ped.columns.is_unique,
            "GSE261482: duplicate gene or sample IDs")
    require(set(ped.columns) == set(numbers),
            "GSE261482: sample number mismatch between counts and metadata")
    ped = ped.loc[:, numbers.tolist()]
    ped.columns = ped_m.index
    ped = ped[ped.index.str.fullmatch(r"ENSG\d+")]
    ped = numeric_matrix(ped, "GSE261482 counts", counts=True)
    require((ped.sum(axis=0) > 0).all(), "GSE261482: zero count library")
    ped_m["diagnostic_group"] = ped_m.etiology.str.upper().map({
        "DB": "bacterial", "DV": "viral", "PB": "probable_bacterial",
        "PV": "probable_viral", "U": "unknown", "C": "healthy_control"})
    require(ped_m.diagnostic_group.notna().all(), "GSE261482: unknown label")
    print("GSE261482 count matrix:", ped.shape, flush=True)

    # Freeze the feature universe by shared structural availability only.
    # Pediatric data are included only in the common-ID intersection; no
    # expression values/labels are used to choose shared genes.
    common = sorted(set(pred.index) & set(adult.index) & set(ped.index) &
                    set(g.loc[g.gene_type.eq("protein_coding"), "ensembl"]))
    require(len(common) >= args.min_common_genes,
            f"Only {len(common)} common protein-coding genes; inspect mapping")
    g.set_index("ensembl").loc[common].to_csv(audit / "common_genes.csv")
    print("Common protein-coding genes:", len(common), flush=True)

    # Preserve native measurements for downstream differential expression/QC.
    write_expr(pred, out / "predict_counts.csv.gz")
    write_expr(adult, out / "GSE60244_gene_expression.csv.gz")
    write_expr(ped, out / "GSE261482_counts.csv.gz")
    datasets = {"predict": (pred, m), "GSE60244": (adult, adult_m),
                "GSE261482": (ped, ped_m)}
    rows = []
    for name, (x, meta) in datasets.items():
        require(x.columns.equals(meta.index), f"{name}: metadata order mismatch")
        aligned = x.loc[common]
        # Midranks in [0,1] per sample over the same frozen gene universe.
        # Rank representation is not assumed to eliminate platform effects.
        ranks = (aligned.rank(axis=0, method="average") - 0.5) / len(common)
        write_expr(ranks.astype("float32"), out / f"{name}_ranks.csv.gz")
        cols = [c for c in ("patient_id", "gse", "diagnostic_group", "site",
                "age_years", "Gender", "qc_flag_lt50", "day_suffix",
                "subject_id", "age", "gender", "sex", "etiology", "batch",
                "collection_tube", "sample_number", "title") if c in meta]
        meta[cols].to_csv(out / f"{name}_metadata.csv")
        rows.append({"cohort": name, "samples": x.shape[1],
                     "native_genes": x.shape[0], "shared_genes": len(common),
                     "shared_zero_fraction": float((aligned == 0).mean().mean()),
                     "shared_negative_fraction": float((aligned < 0).mean().mean())})
        print(name, "label counts:\n", meta.diagnostic_group.value_counts().to_string(),
              flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(audit / "expression_summary.csv", index=False)
    files = [manifest_path, gtf, annot, adult_path, ped_path,
             raw / "GSE261482_series_matrix.txt.gz"]
    provenance = {"reference": "GENCODE v44 GRCh38",
                  "mapping": "unique exact gene symbol, median probe aggregation",
                  "feature_universe": "shared protein-coding gene IDs",
                  "rank_method": "(average rank - 0.5) / number of genes",
                  "sha256": {str(f.relative_to(root)): checksum(f) for f in files}}
    (audit / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print("\n", summary.to_string(index=False), flush=True)
    print("EXPRESSION HARMONIZATION COMPLETED", flush=True)


if __name__ == "__main__":
    main()
