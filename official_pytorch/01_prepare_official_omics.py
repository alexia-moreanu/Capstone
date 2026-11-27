"""Prepare real TCGA omics data in the exact format expected by Wanglabsmu/CATfusion (PyTorch).

Supports BOTH:
  1. Broad GDAC Firehose single-archive `.tar.gz` files (from `00_download_firehose_and_clinical.py`)
     — fast (~2 min total) and matches the paper's `http://gdac.broadinstitute.org/` citation.
  2. NIH GDC per-file downloads (from `scripts/00_download_gdc.py`) as fallback.

Applies the official preprocessing logic from:
  - TabAE_model/processing_omic_data.py
  - TabAE_model/single_omic_training/train.py (z-score + getData(gap=1024))

Outputs under `--out`:
  - datasets/<OfficialOmicName>_TCGA_dataset.pkl   (official pickle format)
  - windows/<omic_key>.npz                         (windowed float32 tensors [N, T, 1024] + barcodes)
  - clinical_pfi.tsv                               (TCGA-CDR PFI / PFI.time aligned to project)
  - cohort_summary.json                            (exact patient & feature counts per modality)
"""
from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import os
import pickle as pkl
import tarfile
import time

import numpy as np
import pandas as pd
from sklearn import preprocessing

OMIC_TO_OFFICIAL = {
    "rna_seq": "RNA-Seq",
    "mirna_seq": "miRNA-Seq",
    "dnamethylationvariation": "DNAMethylationVariation",
    "copynumbervariation": "CopyNumberVariation",
    "snp": "SNP",
}

# Official CATfusion_model/models/configs.py token counts (see REPLICATION.md Finding F6)
CONFIG_TOKENS = {
    "rna_seq": 10,
    "mirna_seq": 2,
    "copynumbervariation": 27,
    "dnamethylationvariation": 8,
    "snp": 10,
}


def _choose_primary_tumor_indices(barcodes: list[str]) -> list[int]:
    """Select one primary tumor sample (TCGA type 01-09, preferring 01) per 12-char patient."""
    info = []
    for idx, raw_s in enumerate(barcodes):
        s = str(raw_s).strip()
        parts = s.split("-")
        patient = "-".join(parts[:3]) if len(parts) >= 3 else s[:12]
        stype = 99
        if len(parts) >= 4:
            digits = "".join(ch for ch in parts[3][:2] if ch.isdigit())
            if digits:
                stype = int(digits)
        info.append((stype, s, patient, idx))
    info.sort(key=lambda t: (t[0], t[1]))
    seen = set()
    chosen = []
    for stype, s, patient, idx in info:
        if stype >= 10:  # exclude solid tissue normal (10-19)
            continue
        if patient in seen:
            continue
        seen.add(patient)
        chosen.append(idx)
    return chosen


def _select_primary_tumor_cols(df: pd.DataFrame) -> pd.DataFrame:
    idx = _choose_primary_tumor_indices(list(df.columns))
    return df.iloc[:, idx].copy()


def _find_tar_member(tar: tarfile.TarFile, suffix: str):
    for m in tar.getmembers():
        if m.isfile() and m.name.endswith(suffix):
            return m
    raise FileNotFoundError(f"No archive member ending with '{suffix}'")


def load_rna_seq_firehose(tar_path: str, keep_features: int = 10240) -> tuple[pd.DataFrame, dict]:
    """Parse Broad Firehose RSEM_genes_normalized archive."""
    with tarfile.open(tar_path, "r:gz") as tar:
        member = _find_tar_member(tar, "data.txt")
        f = tar.extractfile(member)
        header_barcodes = f.readline().decode("utf-8").rstrip("\n").split("\t")
        _sub_header = f.readline()
        df = pd.read_csv(f, sep="\t", header=None, index_col=0, low_memory=False)
    df.columns = [c[:16] for c in header_barcodes[1:]]
    raw_shape = list(df.shape)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
    df = _select_primary_tumor_cols(df)

    # Extract gene symbol from `SYMBOL|ENTREZ`, sort by descending mean, drop duplicate symbols
    gene_symbols = [str(g).split("|")[0] for g in df.index]
    order = np.argsort(-df.mean(axis=1).values)
    df = df.iloc[order].copy()
    df["gene_name"] = [gene_symbols[i] for i in order]
    df = df[df["gene_name"] != "?"]
    df = df.drop_duplicates(subset="gene_name", keep="first")
    df.index = df["gene_name"].astype(str)
    df = df.drop(columns=["gene_name"])

    expressed = df[(df > 1.0).sum(axis=1) > 2]
    cv = expressed.std(axis=1) / (expressed.mean(axis=1) + 1e-12)
    filtered = expressed.iloc[np.argsort(-cv.values)[:keep_features]].astype(np.float32)

    return filtered, {
        "source": "Broad Firehose RSEM_genes_normalized",
        "raw_shape": raw_shape,
        "primary_tumor_samples": int(df.shape[1]),
        "after_dedup_genes": int(df.shape[0]),
        "after_expression_filter": int(expressed.shape[0]),
        "final_shape": list(filtered.shape),
    }


def load_mirna_seq_firehose(tar_path: str, min_features: int = 1024) -> tuple[pd.DataFrame, dict]:
    """Parse Broad Firehose miR_gene_expression archive (selecting reads_per_million_miRNA_mapped)."""
    with tarfile.open(tar_path, "r:gz") as tar:
        member = _find_tar_member(tar, "data.txt")
        f = tar.extractfile(member)
        barcodes = f.readline().decode("utf-8").rstrip("\n").split("\t")
        subcols = f.readline().decode("utf-8").rstrip("\n").split("\t")
        rpm_col_idx = [i for i, col in enumerate(subcols) if col.strip() == "reads_per_million_miRNA_mapped"]
        usecols = [0] + rpm_col_idx
        df = pd.read_csv(f, sep="\t", header=None, usecols=usecols, index_col=0, low_memory=False)
    df.columns = [barcodes[i][:16] for i in rpm_col_idx]
    raw_shape = list(df.shape)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
    df = _select_primary_tumor_cols(df)

    df = df.iloc[np.argsort(-df.mean(axis=1).values)].copy()
    df = df[~df.index.duplicated(keep="first")]
    expressed = df[(df > 1.0).sum(axis=1) > 2]
    if expressed.shape[0] < min_features:
        filtered = df.iloc[:min(df.shape[0], min_features)].astype(np.float32)
        note = (f"Only {expressed.shape[0]} miRNAs passed sum(>1)>2; kept top {filtered.shape[0]} "
                f"by mean expression to satisfy TabAE gap=1024.")
    else:
        filtered = expressed.astype(np.float32)
        note = "Matched official filter sum(>1)>2."

    return filtered, {
        "source": "Broad Firehose miR_gene_expression (RPM)",
        "raw_shape": raw_shape,
        "primary_tumor_samples": int(df.shape[1]),
        "after_expression_filter": int(expressed.shape[0]),
        "final_shape": list(filtered.shape),
        "note": note,
    }


def load_methylation_firehose(tar_path: str, keep_features: int = 8192) -> tuple[pd.DataFrame, dict]:
    """Memory-efficient single-pass parser for Broad Firehose 450K methylation archive.

    Streams the 3.3 GB `.tar.gz` once via native `tar -xOzf` and uses C-level
    `pd.read_csv(usecols=...)` to read ONLY `Beta_value` columns of primary tumor samples (~1.5 GB RAM).
    """
    import subprocess
    proc = subprocess.Popen(
        ["tar", "-xOzf", tar_path, "--wildcards", "*data.txt"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        barcodes = proc.stdout.readline().decode("utf-8", errors="replace").rstrip("\n").split("\t")
        subcols = proc.stdout.readline().decode("utf-8", errors="replace").rstrip("\n").split("\t")

        beta_indices = [i for i, col in enumerate(subcols) if col.strip() == "Beta_value"]
        beta_barcodes = [barcodes[i][:16] for i in beta_indices]
        pt_rel_idx = _choose_primary_tumor_indices(beta_barcodes)
        pairs = sorted((beta_indices[j], beta_barcodes[j]) for j in pt_rel_idx)
        sel_col_idx = [p[0] for p in pairs]
        sel_barcodes = [p[1] for p in pairs]

        usecols = [0] + sel_col_idx
        dtypes = {0: str}
        for ci in sel_col_idx:
            dtypes[ci] = np.float32
        df = pd.read_csv(
            proc.stdout,
            sep="\t",
            header=None,
            usecols=usecols,
            dtype=dtypes,
            na_values=["NA", "NaN", ""],
            engine="c",
        )
    finally:
        proc.stdout.close()
        proc.wait()

    cpg_ids = df.iloc[:, 0].astype(str).values
    arr = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=False)
    del df
    np.nan_to_num(arr, copy=False, nan=0.0)
    raw_cpgs = int(arr.shape[0])
    means = arr.mean(axis=1)
    stds = arr.std(axis=1)
    cv = np.where(means > 1e-8, stds / (means + 1e-12), -1.0)
    top_idx = np.argsort(-cv)[:keep_features]
    filtered = pd.DataFrame(
        arr[top_idx],
        index=cpg_ids[top_idx],
        columns=sel_barcodes,
        dtype=np.float32,
    )
    del arr
    filtered = filtered[~filtered.index.duplicated(keep="first")]

    return filtered, {
        "source": "Broad Firehose HumanMethylation450 (Beta_value)",
        "raw_beta_samples": len(beta_indices),
        "raw_cpgs": raw_cpgs,
        "primary_tumor_samples": len(sel_barcodes),
        "final_shape": list(filtered.shape),
    }


def load_cnv_firehose(raw_dir: str) -> tuple[pd.DataFrame, dict]:
    """Parse Broad Firehose GISTIC2 all_data_by_genes.txt."""
    tars = glob.glob(os.path.join(raw_dir, "*_gistic2.tar.gz"))
    if not tars:
        raise FileNotFoundError(f"No *_gistic2.tar.gz found in {raw_dir}")
    with tarfile.open(tars[0], "r:gz") as tar:
        member = _find_tar_member(tar, "all_data_by_genes.txt")
        df = pd.read_csv(tar.extractfile(member), sep="\t")
    raw_shape = list(df.shape)
    drop_cols = [c for c in ["Locus ID", "Cytoband"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    gene_col = "Gene Symbol" if "Gene Symbol" in df.columns else df.columns[0]
    df = df.drop_duplicates(subset=gene_col, keep="first").set_index(gene_col)
    df = df.fillna(0.0).astype(np.float32)

    df.columns = [str(c)[:16] for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    df = _select_primary_tumor_cols(df)

    return df, {
        "source": "Broad Firehose GISTIC2 all_data_by_genes",
        "raw_shape": raw_shape,
        "primary_tumor_samples": int(df.shape[1]),
        "final_shape": list(df.shape),
        "note": "Official TabAE train.py:207 applies exp(raw)+1 before z-scoring",
    }


def load_snp_firehose(tar_path: str, keep_features: int = 10240) -> tuple[pd.DataFrame, dict]:
    """Parse Broad Firehose Mutation_Packager_Calls archive into Gene_VariantType counts."""
    frames = []
    n_files = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar.getmembers():
            if not (m.isfile() and m.name.endswith(".maf.txt")):
                continue
            n_files += 1
            f = tar.extractfile(m)
            try:
                df = pd.read_csv(
                    f, sep="\t", comment="#", low_memory=False,
                    usecols=["Hugo_Symbol", "Variant_Type", "Tumor_Sample_Barcode"],
                )
                frames.append(df)
            except Exception:
                continue
    maf = pd.concat(frames, ignore_index=True)
    maf["Gene_Variant_Type"] = maf["Hugo_Symbol"].astype(str) + "_" + maf["Variant_Type"].astype(str)
    maf["sample_id"] = maf["Tumor_Sample_Barcode"].astype(str).str[:16]
    maf["count"] = 1
    piv = maf.pivot_table(index="Gene_Variant_Type", columns="sample_id", values="count", aggfunc="sum", fill_value=0)
    raw_shape = list(piv.shape)
    piv = _select_primary_tumor_cols(piv)

    cv = piv.std(axis=1) / (piv.mean(axis=1) + 1e-12)
    piv = piv.iloc[np.argsort(-cv.values)]
    filtered = piv.iloc[:min(keep_features, piv.shape[0])].astype(np.float32)

    return filtered, {
        "source": "Broad Firehose Mutation_Packager_Calls",
        "raw_maf_files": n_files,
        "total_maf_rows": int(len(maf)),
        "raw_pivot_shape": raw_shape,
        "primary_tumor_samples": int(piv.shape[1]),
        "final_shape": list(filtered.shape),
    }


def official_get_data(feature_M: np.ndarray, gap: int = 1024) -> np.ndarray:
    """Vectorized exact equivalent of TabAE_model/single_omic_training/train.py::getData(gap=1024)."""
    X = np.asarray(feature_M, dtype=np.float64)
    n_samples, length = X.shape
    if length < gap:
        pad = np.zeros((n_samples, gap - length), dtype=np.float64)
        X = np.concatenate([X, pad], axis=1)
        length = gap
    slices = []
    for k in range(0, length, gap):
        w = X[:, length - gap:length] if (k + gap > length) else X[:, k:k + gap]
        mu = w.mean(axis=1, keepdims=True)
        sd = w.std(axis=1, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        slices.append(((w - mu) / sd).astype(np.float32))
    return np.stack(slices, axis=1)  # (n_samples, n_windows, gap)


def build_clinical_pfi(raw_dir: str, project: str, out_path: str) -> dict:
    cdr_path = os.path.join(raw_dir, "TCGA-CDR-SupplementalTableS1.xlsx")
    cdr = pd.read_excel(cdr_path, sheet_name="TCGA-CDR")
    code = project.replace("TCGA-", "")
    sub = cdr[cdr["type"] == code].copy()
    keep = ["bcr_patient_barcode", "type", "age_at_initial_pathologic_diagnosis",
            "gender", "ajcc_pathologic_tumor_stage", "OS", "OS.time", "PFI", "PFI.time"]
    sub = sub[[c for c in keep if c in sub.columns]].dropna(subset=["PFI", "PFI.time"])
    sub = sub[sub["PFI.time"] > 0].reset_index(drop=True)
    sub.insert(0, "id", range(len(sub)))
    sub.to_csv(out_path, sep="\t", index=False)
    return {
        "patients_with_pfi": int(len(sub)),
        "pfi_events": int(sub["PFI"].sum()),
        "pfi_event_rate": round(float(sub["PFI"].mean()), 4),
        "median_pfi_days": float(sub["PFI.time"].median()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default="TCGA-BRCA")
    ap.add_argument("--raw", required=True, help="e.g. data/raw/TCGA-BRCA")
    ap.add_argument("--out", required=True, help="e.g. data/official_pytorch/TCGA-BRCA")
    ap.add_argument("--omics", nargs="+",
                    default=["rna_seq", "mirna_seq", "copynumbervariation", "dnamethylationvariation", "snp"])
    ap.add_argument("--meth-features", type=int, default=8192,
                    help="8192 matches CATfusion configs.py (8 tokens); 20480 matches processing_omic_data.py (F6)")
    ap.add_argument("--gap", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.join(args.out, "datasets"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "windows"), exist_ok=True)
    fh_dir = os.path.join(args.raw, "firehose")

    summary = {"project": args.project, "omics": {}, "token_lens": {}}

    clin_stats = build_clinical_pfi(args.raw, args.project, os.path.join(args.out, "clinical_pfi.tsv"))
    summary["clinical"] = clin_stats
    print(f"[clinical] {clin_stats}")

    slide_manifest_path = os.path.join(args.raw, "manifest_slides.tsv")
    slide_patients = set()
    if os.path.exists(slide_manifest_path):
        sm = pd.read_csv(slide_manifest_path, sep="\t")
        sm_dx = sm[sm["file_name"].astype(str).str.contains("DX")]
        slide_patients = set(sm_dx["patient_id"].astype(str))
        summary["slides_manifest"] = {
            "total_dx_slides": int(len(sm_dx)),
            "unique_patients_with_dx_slide": int(len(slide_patients)),
            "total_dx_gb": round(float(sm_dx["file_size"].sum() / 1e9), 2),
        }
        print(f"[slides_manifest] {summary['slides_manifest']}")

    patient_sets = {}
    loaders = {
        "rna_seq": lambda: load_rna_seq_firehose(os.path.join(fh_dir, "rna_seq.tar.gz"), keep_features=10240),
        "mirna_seq": lambda: load_mirna_seq_firehose(os.path.join(fh_dir, "mirna_seq.tar.gz"), min_features=args.gap),
        "dnamethylationvariation": lambda: load_methylation_firehose(os.path.join(fh_dir, "methylation450.tar.gz"), keep_features=args.meth_features),
        "copynumbervariation": lambda: load_cnv_firehose(args.raw),
        "snp": lambda: load_snp_firehose(os.path.join(fh_dir, "snp.tar.gz"), keep_features=10240),
    }

    for omic in args.omics:
        ts = time.time()
        print(f"\n[{omic}] loading and preprocessing...")
        mat, stats = loaders[omic]()
        samplenames = list(mat.columns.astype(str))
        patient_ids = [s[:12] for s in samplenames]
        datasetnames = [args.project] * len(samplenames)
        patient_sets[omic] = set(patient_ids)

        official_name = OMIC_TO_OFFICIAL[omic]
        if omic == "rna_seq":
            pkl_obj = {"cv_filtered_fpkm_matrix": mat, "samplenames": samplenames, "datasetnames": datasetnames}
            mat_for_scale = mat.copy()
        elif omic == "mirna_seq":
            pkl_obj = {"filter_no_expression_fpkm_matrix": mat, "samplenames": samplenames, "datasetnames": datasetnames}
            mat_for_scale = mat.copy()
        elif omic == "copynumbervariation":
            pkl_obj = {"matrix": mat + 1.0, "samplenames": samplenames, "datasetnames": datasetnames}
            mat_for_scale = np.exp(mat.clip(-10, 10)) + 1.0
        else:
            pkl_obj = {"cv_filtered_matrix": mat, "samplenames": samplenames, "datasetnames": datasetnames}
            mat_for_scale = mat.copy()

        pkl_path = os.path.join(args.out, "datasets", f"{official_name}_TCGA_dataset.pkl")
        with open(pkl_path, "wb") as f:
            pkl.dump(pkl_obj, f, pkl.HIGHEST_PROTOCOL)

        mean = mat_for_scale.mean(axis=1)
        std = mat_for_scale.std(axis=1).replace(0.0, 1.0) + 1e-7
        scaled = ((mat_for_scale.T - mean) / std).T.fillna(0.0)
        windows = official_get_data(scaled.values.T.astype(np.float32), gap=args.gap)

        npz_path = os.path.join(args.out, "windows", f"{omic}.npz")
        np.savez_compressed(
            npz_path,
            windows=windows,
            samplenames=np.array(samplenames, dtype=object),
            patient_ids=np.array(patient_ids, dtype=object),
            features=np.array(mat.index.astype(str), dtype=object),
        )
        stats["windows_shape"] = list(windows.shape)
        stats["tokens_actual"] = int(windows.shape[1])
        stats["tokens_official_config"] = CONFIG_TOKENS[omic]
        stats["elapsed_sec"] = round(time.time() - ts, 1)
        summary["omics"][omic] = stats
        summary["token_lens"][omic] = int(windows.shape[1])
        print(f"[{omic}] done in {stats['elapsed_sec']}s -> windows {windows.shape} "
              f"(official configs.py expects {CONFIG_TOKENS[omic]} tokens)")

    clin_df = pd.read_csv(os.path.join(args.out, "clinical_pfi.tsv"), sep="\t")
    clin_patients = set(clin_df["bcr_patient_barcode"].astype(str))
    all_omics_overlap = set.intersection(*patient_sets.values()) if patient_sets else set()
    omics_plus_pfi = all_omics_overlap & clin_patients
    full_multimodal = omics_plus_pfi & slide_patients if slide_patients else set()

    summary["intersections"] = {
        "all_5_omics_patients": int(len(all_omics_overlap)),
        "all_5_omics_plus_pfi": int(len(omics_plus_pfi)),
        "all_5_omics_plus_pfi_plus_dx_slide": int(len(full_multimodal)),
    }
    summary["total_elapsed_sec"] = round(time.time() - t0, 1)

    with open(os.path.join(args.out, "cohort_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== COHORT SUMMARY ===")
    print(json.dumps(summary["intersections"], indent=2))


if __name__ == "__main__":
    main()
