"""Build the full 31-cancer pan-cancer TCGA dataset for official PyTorch CATfusion.

Data sources (all open-access, verified live):
  1. Clinical survival (PFI / PFI.time): NIH GDC PanCanAtlas TCGA-CDR-SupplementalTableS1.xlsx (2.95 MB)
  2. mRNA-seq:   NIH GDC PanCanAtlas EBPlusPlusAdjustPANCAN (1.88 GB) -> top 10,240 CV genes (10 tokens)
  3. miRNA-seq:  NIH GDC PanCanAtlas pancanMiRs (0.07 GB)             -> expressed miRNAs
  4. CNV:        UCSC Xena PanCan GISTIC2 all_data_by_genes (0.47 GB) -> all genes, exp(raw)+1
  5. Mutations:  NIH GDC PanCanAtlas MC3 MAF (0.75 GB)                -> top 10,240 CV Gene_VariantType (10 tokens)
  6. Methylation 450K: NIH GDC PanCanAtlas jhu-usc.edu (41.54 GB)     -> streamed line-by-line via size-8192 min-heap
     (NO 41.5 GB file saved to disk; peak RAM < 1.5 GB!)
  7. Histopathology WSIs: HuggingFace IUCompPath/TRACE ctranspath/5x (30.36 GB across 31/31 TCGA cancers,
     streamed cancer-by-cancer -> compact ~2.5 GB `.h5` slide files with 768-d CTransPath embeddings + coords).

Every stage skips already-completed files, making it 100% resumable across Google Colab Free sessions.
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import io
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

# Exact 31 TCGA cancers used in CATfusion (all 32 minus TCGA-GBM due to limited miRNA-seq)
PANCAN_31 = [
    "TCGA-ACC", "TCGA-BLCA", "TCGA-BRCA", "TCGA-CESC", "TCGA-CHOL", "TCGA-COAD",
    "TCGA-DLBC", "TCGA-ESCA", "TCGA-HNSC", "TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP",
    "TCGA-LGG", "TCGA-LIHC", "TCGA-LUAD", "TCGA-LUSC", "TCGA-MESO", "TCGA-OV",
    "TCGA-PAAD", "TCGA-PCPG", "TCGA-PRAD", "TCGA-READ", "TCGA-SARC", "TCGA-SKCM",
    "TCGA-STAD", "TCGA-TGCT", "TCGA-THCA", "TCGA-THYM", "TCGA-UCEC", "TCGA-UCS",
    "TCGA-UVM",
]

URLS = {
    "cdr": "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
    "rna_seq": "https://api.gdc.cancer.gov/data/3586c0da-64d0-4b74-a449-5ff4d9136611",
    "mirna_seq": "https://api.gdc.cancer.gov/data/1c6174d9-8ffb-466e-b5ee-07b204c15cf8",
    "copynumbervariation": "https://tcga.xenahubs.net/download/TCGA.PANCAN.sampleMap/Gistic2_CopyNumber_Gistic2_all_data_by_genes.gz",
    "snp": "https://api.gdc.cancer.gov/data/1c8cfe5f-e52d-41ba-94da-f15ea1337efc",
    "dnamethylationvariation": "https://api.gdc.cancer.gov/data/99b0c493-9e94-4d99-af9f-151e46bab989",
}


def download_file(url: str, path: str, chunk: int = 4 << 20):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"  [cached] {path} ({os.path.getsize(path)/1e6:.1f} MB)")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"  [download] {url} -> {path}")
    t0 = time.time()
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                if block:
                    f.write(block)
    os.replace(tmp, path)
    print(f"  [done] {os.path.getsize(path)/1e6:.1f} MB in {time.time()-t0:.1f}s")
    return path


def choose_primary_tumor_cols(barcodes: list[str], allowed_patients: set[str] | None = None) -> tuple[list[int], list[str], list[str]]:
    """Keep one primary tumor sample (type 01-09, preferring 01) per 12-char TCGA patient."""
    info = []
    for idx, raw_s in enumerate(barcodes):
        s = str(raw_s).strip().strip('"')
        parts = s.split("-")
        if len(parts) < 3 or not s.startswith("TCGA-"):
            continue
        patient = "-".join(parts[:3])
        if allowed_patients is not None and patient not in allowed_patients:
            continue
        stype = 99
        if len(parts) >= 4:
            digits = "".join(ch for ch in parts[3][:2] if ch.isdigit())
            if digits:
                stype = int(digits)
        info.append((stype, s, patient, idx))
    info.sort(key=lambda t: (t[0], t[1]))
    seen = set()
    chosen_idx, chosen_samples, chosen_patients = [], [], []
    for stype, s, patient, idx in info:
        if stype >= 10:
            continue
        if patient in seen:
            continue
        seen.add(patient)
        chosen_idx.append(idx)
        chosen_samples.append(s[:16])
        chosen_patients.append(patient)
    return chosen_idx, chosen_samples, chosen_patients


def official_window_scale(mat_feat_by_sample: np.ndarray, gap: int = 1024) -> np.ndarray:
    """Per-feature z-score across samples, then exact TabAE sliding windows of length `gap`."""
    # mat_feat_by_sample: [F, N]
    X = np.asarray(mat_feat_by_sample, dtype=np.float64)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    f_mu = X.mean(axis=1, keepdims=True)
    f_sd = X.std(axis=1, keepdims=True)
    f_sd = np.where(f_sd < 1e-8, 1.0, f_sd)
    X = ((X - f_mu) / f_sd).T  # [N, F]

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
    return np.stack(slices, axis=1)  # [N, T, gap]


def save_windows_npz(out_path: str, windows: np.ndarray, samplenames: list[str],
                     patient_ids: list[str], project_map: dict[str, str], features: list[str]):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    projects = [project_map.get(p, "UNKNOWN") for p in patient_ids]
    np.savez_compressed(
        out_path,
        windows=windows.astype(np.float32),
        samplenames=np.array(samplenames, dtype=object),
        patient_ids=np.array(patient_ids, dtype=object),
        project_ids=np.array(projects, dtype=object),
        features=np.array(features, dtype=object),
    )


def build_clinical(cache_dir: str, out_dir: str, projects: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    out_tsv = os.path.join(out_dir, "clinical_pfi.tsv")
    cdr_xlsx = download_file(URLS["cdr"], os.path.join(cache_dir, "TCGA-CDR-SupplementalTableS1.xlsx"))
    cdr = pd.read_excel(cdr_xlsx, sheet_name="TCGA-CDR")
    cdr["project_id"] = "TCGA-" + cdr["type"].astype(str)
    cdr = cdr[cdr["project_id"].isin(set(projects))].copy()
    keep = ["bcr_patient_barcode", "project_id", "type", "age_at_initial_pathologic_diagnosis",
            "gender", "ajcc_pathologic_tumor_stage", "OS", "OS.time", "PFI", "PFI.time"]
    cdr = cdr[[c for c in keep if c in cdr.columns]].dropna(subset=["PFI", "PFI.time"])
    cdr = cdr[cdr["PFI.time"] > 0].drop_duplicates(subset="bcr_patient_barcode", keep="first").reset_index(drop=True)
    cdr.insert(0, "id", range(len(cdr)))
    cdr.to_csv(out_tsv, sep="\t", index=False)
    pmap = dict(zip(cdr["bcr_patient_barcode"].astype(str), cdr["project_id"].astype(str)))
    print(f"[clinical] {len(cdr)} patients across {cdr['project_id'].nunique()} cancers | "
          f"PFI events={int(cdr['PFI'].sum())} ({cdr['PFI'].mean():.1%})")
    return cdr, pmap


def process_rna_pancan(cache_dir: str, out_dir: str, allowed_patients: set[str], project_map: dict[str, str]):
    out_npz = os.path.join(out_dir, "windows", "rna_seq.npz")
    if os.path.exists(out_npz):
        print(f"[rna_seq] already exists: {out_npz}")
        return
    raw_path = download_file(URLS["rna_seq"], os.path.join(cache_dir, "EBPlusPlus_RNA.tsv"))
    print("[rna_seq] parsing PanCanAtlas RNA matrix...")
    with open(raw_path, "r", encoding="utf-8", errors="replace") as f:
        header = [c.strip().strip('"') for c in f.readline().rstrip("\n").split("\t")]
    rel_idx, samples, pids = choose_primary_tumor_cols(header[1:], allowed_patients)
    col_pairs = sorted((i + 1, samples[j], pids[j]) for j, i in enumerate(rel_idx))
    usecols = [0] + [p[0] for p in col_pairs]
    sel_samples = [p[1] for p in col_pairs]
    sel_pids = [p[2] for p in col_pairs]

    df = pd.read_csv(raw_path, sep="\t", usecols=usecols, na_values=["NA", "NaN", ""], low_memory=False)
    genes = [str(g).strip('"').split("|")[0] for g in df.iloc[:, 0]]
    arr = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=False)
    del df
    np.nan_to_num(arr, copy=False, nan=0.0)

    # Sort by descending mean, drop '?' and duplicate symbols, filter sum(>1)>2, top 10240 by CV
    order = np.argsort(-arr.mean(axis=1))
    seen_g, keep_rows, keep_names = set(), [], []
    for idx in order:
        g = genes[idx]
        if g == "?" or g in seen_g:
            continue
        seen_g.add(g)
        keep_rows.append(idx)
        keep_names.append(g)
    arr = arr[keep_rows]
    mask = (arr > 1.0).sum(axis=1) > 2
    arr = arr[mask]
    keep_names = [keep_names[i] for i, m in enumerate(mask) if m]
    cv = arr.std(axis=1) / (arr.mean(axis=1) + 1e-12)
    top_idx = np.argsort(-cv)[:10240]
    arr = arr[top_idx]
    keep_names = [keep_names[i] for i in top_idx]

    windows = official_window_scale(arr, gap=1024)
    save_windows_npz(out_npz, windows, sel_samples, sel_pids, project_map, keep_names)
    print(f"[rna_seq] saved {windows.shape} -> {out_npz}")


def process_mirna_pancan(cache_dir: str, out_dir: str, allowed_patients: set[str], project_map: dict[str, str]):
    out_npz = os.path.join(out_dir, "windows", "mirna_seq.npz")
    if os.path.exists(out_npz):
        print(f"[mirna_seq] already exists: {out_npz}")
        return
    raw_path = download_file(URLS["mirna_seq"], os.path.join(cache_dir, "pancanMiRs.csv"))
    print("[mirna_seq] parsing PanCanAtlas miRNA CSV...")
    with open(raw_path, "r", encoding="utf-8", errors="replace") as f:
        header = [c.strip().strip('"') for c in f.readline().rstrip("\n").split(",")]
    # Column 0 = Genes, Column 1 = Correction, Columns 2+ = sample barcodes
    rel_idx, samples, pids = choose_primary_tumor_cols(header[2:], allowed_patients)
    col_pairs = sorted((i + 2, samples[j], pids[j]) for j, i in enumerate(rel_idx))
    usecols = [0] + [p[0] for p in col_pairs]
    sel_samples = [p[1] for p in col_pairs]
    sel_pids = [p[2] for p in col_pairs]

    df = pd.read_csv(raw_path, sep=",", usecols=usecols, na_values=["NA", "NaN", ""], low_memory=False)
    names = [str(g).strip('"') for g in df.iloc[:, 0]]
    arr = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=False)
    del df
    np.nan_to_num(arr, copy=False, nan=0.0)

    order = np.argsort(-arr.mean(axis=1))
    arr = arr[order]
    names = [names[i] for i in order]
    mask = (arr > 1.0).sum(axis=1) > 2
    if mask.sum() >= 1024:
        arr = arr[mask]
        names = [names[i] for i, m in enumerate(mask) if m]
    windows = official_window_scale(arr, gap=1024)
    save_windows_npz(out_npz, windows, sel_samples, sel_pids, project_map, names)
    print(f"[mirna_seq] saved {windows.shape} -> {out_npz}")


def process_cnv_pancan(cache_dir: str, out_dir: str, allowed_patients: set[str], project_map: dict[str, str]):
    out_npz = os.path.join(out_dir, "windows", "copynumbervariation.npz")
    if os.path.exists(out_npz):
        print(f"[copynumbervariation] already exists: {out_npz}")
        return
    raw_path = download_file(URLS["copynumbervariation"], os.path.join(cache_dir, "pancan_gistic2_all_data_by_genes.gz"))
    print("[copynumbervariation] parsing PanCan GISTIC2 gene-level CNV...")
    with gzip.open(raw_path, "rt", encoding="utf-8", errors="replace") as f:
        header = [c.strip().strip('"') for c in f.readline().rstrip("\n").split("\t")]
    rel_idx, samples, pids = choose_primary_tumor_cols(header[1:], allowed_patients)
    col_pairs = sorted((i + 1, samples[j], pids[j]) for j, i in enumerate(rel_idx))
    usecols = [0] + [p[0] for p in col_pairs]
    sel_samples = [p[1] for p in col_pairs]
    sel_pids = [p[2] for p in col_pairs]

    df = pd.read_csv(raw_path, sep="\t", compression="gzip", usecols=usecols, na_values=["NA", "NaN", ""], low_memory=False)
    names = [str(g).strip('"') for g in df.iloc[:, 0]]
    arr = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=False)
    del df
    np.nan_to_num(arr, copy=False, nan=0.0)
    # Official TabAE train.py:207 transform: exp(raw) + 1
    arr = np.exp(np.clip(arr, -10.0, 10.0)) + 1.0
    windows = official_window_scale(arr, gap=1024)
    save_windows_npz(out_npz, windows, sel_samples, sel_pids, project_map, names)
    print(f"[copynumbervariation] saved {windows.shape} -> {out_npz}")


def process_snp_pancan(cache_dir: str, out_dir: str, allowed_patients: set[str], project_map: dict[str, str]):
    out_npz = os.path.join(out_dir, "windows", "snp.npz")
    if os.path.exists(out_npz):
        print(f"[snp] already exists: {out_npz}")
        return
    raw_path = download_file(URLS["snp"], os.path.join(cache_dir, "mc3.v0.2.8.PUBLIC.maf.gz"))
    print("[snp] streaming PanCanAtlas MC3 MAF in 200k-row chunks...")
    t0 = time.time()

    # Pass 1: stream chunks and count (gvt, sample_id) for allowed patients without loading 5.5 GB MAF into RAM
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    seen_samples: set[str] = set()
    reader = pd.read_csv(
        raw_path, sep="\t", compression="gzip", comment="#", chunksize=200_000, low_memory=False,
        usecols=["Hugo_Symbol", "Variant_Type", "Tumor_Sample_Barcode"],
    )
    total_rows = 0
    for chunk in reader:
        total_rows += len(chunk)
        bc = chunk["Tumor_Sample_Barcode"].astype(str)
        pids = bc.str[:12]
        mask = pids.isin(allowed_patients)
        if not mask.any():
            continue
        sub = chunk.loc[mask]
        sids = bc.loc[mask].str[:16]
        gvts = sub["Hugo_Symbol"].astype(str) + "_" + sub["Variant_Type"].astype(str)
        seen_samples.update(sids.unique())
        grp = pd.DataFrame({"gvt": gvts.values, "sid": sids.values}).groupby(["gvt", "sid"]).size()
        for (g, s), cnt in grp.items():
            pair_counts[(g, s)] += int(cnt)
    print(f"  streamed {total_rows:,} MAF rows in {time.time()-t0:.1f}s -> {len(seen_samples)} tumor samples")

    # Keep one primary tumor sample per patient
    uniq_samples = sorted(seen_samples)
    _, sel_samples, sel_pids = choose_primary_tumor_cols(uniq_samples, allowed_patients)
    sample_to_col = {s: i for i, s in enumerate(sel_samples)}

    # Sum per-gvt counts across selected primary tumor samples, pre-filter top 30k before dense CV ranking
    gvt_totals: dict[str, int] = defaultdict(int)
    filtered_pairs = []
    for (g, s), cnt in pair_counts.items():
        if s in sample_to_col:
            gvt_totals[g] += cnt
            filtered_pairs.append((g, sample_to_col[s], cnt))
    del pair_counts

    top_gvts = [g for g, _ in sorted(gvt_totals.items(), key=lambda x: -x[1])[:30000]]
    gvt_to_row = {g: i for i, g in enumerate(top_gvts)}

    arr = np.zeros((len(top_gvts), len(sel_samples)), dtype=np.float32)
    for g, col_i, cnt in filtered_pairs:
        row_i = gvt_to_row.get(g)
        if row_i is not None:
            arr[row_i, col_i] = float(cnt)

    cv = arr.std(axis=1) / (arr.mean(axis=1) + 1e-12)
    top_idx = np.argsort(-cv)[:10240]
    arr = arr[top_idx]
    keep_names = [top_gvts[i] for i in top_idx]

    windows = official_window_scale(arr, gap=1024)
    save_windows_npz(out_npz, windows, sel_samples, sel_pids, project_map, keep_names)
    print(f"[snp] saved {windows.shape} -> {out_npz}")


def process_methylation_pancan_stream(out_dir: str, allowed_patients: set[str], project_map: dict[str, str],
                                      keep_cpgs: int = 8192, max_rows: int | None = None,
                                      chunk_rows: int = 2000):
    """Stream the 41.54 GB PanCanAtlas 450K methylation TSV in C-parsed chunks over HTTP.

    Uses a bounded min-heap of size `keep_cpgs` (default 8,192 -> 8 tokens matching CATfusion configs.py)
    so the 41.54 GB file is NEVER saved to disk and peak RAM stays < 1.5 GB while running at network speed.
    """
    out_npz = os.path.join(out_dir, "windows", "dnamethylationvariation.npz")
    if os.path.exists(out_npz):
        print(f"[dnamethylationvariation] already exists: {out_npz}")
        return
    print(f"[dnamethylationvariation] streaming 41.54 GB PanCanAtlas 450K over HTTP (top {keep_cpgs} CV CpGs)...")
    t0 = time.time()
    heap: list[tuple[float, int, str, np.ndarray]] = []
    n_rows = 0

    with requests.get(URLS["dnamethylationvariation"], stream=True, timeout=600) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        raw_header = r.raw.readline().decode("utf-8", errors="replace").rstrip("\r\n")
        header = [c.strip().strip('"') for c in raw_header.split("\t")]
        rel_idx, samples, pids = choose_primary_tumor_cols(header[1:], allowed_patients)
        col_pairs = sorted((i + 1, samples[j], pids[j]) for j, i in enumerate(rel_idx))
        usecols = [0] + [p[0] for p in col_pairs]
        sel_samples = [p[1] for p in col_pairs]
        sel_pids = [p[2] for p in col_pairs]
        print(f"  matched {len(sel_samples)} primary-tumor 450K samples; streaming chunks of {chunk_rows} CpGs...")

        reader = pd.read_csv(
            r.raw,
            sep="\t",
            header=None,
            usecols=usecols,
            chunksize=chunk_rows,
            na_values=["NA", "NaN", ""],
            low_memory=False,
        )
        for chunk in reader:
            if max_rows is not None and n_rows >= max_rows:
                break
            if max_rows is not None and n_rows + len(chunk) > max_rows:
                chunk = chunk.iloc[: max_rows - n_rows]
            cpg_ids = chunk.iloc[:, 0].astype(str).str.strip('"').tolist()
            vals = chunk.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
            np.nan_to_num(vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            mu = vals.mean(axis=1)
            sd = vals.std(axis=1)
            cv = np.where(mu > 1e-6, sd / (mu + 1e-12), -1.0)

            thresh = heap[0][0] if len(heap) >= keep_cpgs else -0.5
            cand_idx = np.where(cv > thresh)[0]
            for j in cand_idx:
                c_val = float(cv[j])
                row_id = n_rows + int(j)
                if len(heap) < keep_cpgs:
                    heapq.heappush(heap, (c_val, row_id, cpg_ids[j], vals[j].copy()))
                elif c_val > heap[0][0]:
                    heapq.heapreplace(heap, (c_val, row_id, cpg_ids[j], vals[j].copy()))

            n_rows += len(chunk)
            if n_rows % 50000 < chunk_rows and n_rows >= 50000:
                min_cv = heap[0][0] if heap else 0.0
                print(f"    streamed {n_rows:,} CpGs in {time.time()-t0:.0f}s (min heap CV={min_cv:.4f})")

    if not heap:
        raise RuntimeError("No valid methylation CpGs parsed from PanCanAtlas 450K stream")
    heap.sort(key=lambda x: -x[0])
    keep_names = [x[2] for x in heap]
    arr = np.stack([x[3] for x in heap], axis=0)
    del heap
    windows = official_window_scale(arr, gap=1024)
    save_windows_npz(out_npz, windows, sel_samples, sel_pids, project_map, keep_names)
    print(f"[dnamethylationvariation] streamed {n_rows:,} CpGs -> saved {windows.shape} in {time.time()-t0:.1f}s")


def fetch_trace_ctranspath_slides(projects: list[str], out_dir: str, tmp_dir: str,
                                  mag: str = "5x", max_patches_per_slide: int = 200) -> dict:
    """Download precomputed CTransPath 768-d embeddings + coords from HuggingFace IUCompPath/TRACE.

    Streams one cancer project at a time, saves compact `<slide_id>.h5` files (with `features` [M, 768]
    and `coords` [M, 2], matching CATfusion's `MyDataSet` verbatim!), and deletes temporary Parquet files.
    """
    slides_dir = os.path.join(out_dir, "slides")
    done_dir = os.path.join(out_dir, "slides_done_flags")
    os.makedirs(slides_dir, exist_ok=True)
    os.makedirs(done_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    stats = {}
    for proj in projects:
        flag = os.path.join(done_dir, f"{proj}_{mag}.json")
        if os.path.exists(flag):
            with open(flag) as f:
                stats[proj] = json.load(f)
            print(f"[TRACE {proj}] already completed ({stats[proj]['slides_saved']} slides)")
            continue

        t0 = time.time()
        api_url = f"https://huggingface.co/api/datasets/IUCompPath/TRACE/tree/main/data/{proj}/ctranspath/{mag}"
        files = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        pq_files = [f for f in files if f["path"].endswith(".parquet")]
        print(f"\n[TRACE {proj}] {len(pq_files)} parquet file(s), "
              f"{sum(f.get('size',0) for f in pq_files)/1e6:.1f} MB ({mag})")

        # Accumulate patches per diagnostic slide across parquet parts
        slide_feats: dict[str, list[np.ndarray]] = defaultdict(list)
        slide_coords: dict[str, list[np.ndarray]] = defaultdict(list)
        gdc_ids = set()

        for fi, fmeta in enumerate(pq_files, 1):
            rel_path = fmeta["path"]
            dl_url = f"https://huggingface.co/datasets/IUCompPath/TRACE/resolve/main/{rel_path}"
            local_pq = os.path.join(tmp_dir, f"{proj}_{fi}.parquet")
            try:
                download_file(dl_url, local_pq)
                pf = pq.ParquetFile(local_pq)
                for rg in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg, columns=["slide_id", "coords", "embeddings", "gdc_file_id"])
                    sids = tbl["slide_id"].to_pylist()
                    coords_col = tbl["coords"].to_pylist()
                    embs_col = tbl["embeddings"].to_pylist()
                    gids = tbl["gdc_file_id"].to_pylist()
                    for sid, c_list, e_list, gid in zip(sids, coords_col, embs_col, gids):
                        if not sid or "DX" not in str(sid):
                            continue
                        if gid:
                            gdc_ids.add(str(gid))
                        c_arr = np.asarray(c_list, dtype=np.int32)
                        e_arr = np.asarray(e_list, dtype=np.float32)
                        if c_arr.ndim == 2 and e_arr.ndim == 2 and len(c_arr) == len(e_arr) and len(e_arr) > 0:
                            slide_coords[sid].append(c_arr)
                            slide_feats[sid].append(e_arr)
            finally:
                if os.path.exists(local_pq):
                    os.remove(local_pq)

        # Save one compact .h5 per slide (spatially subsampled up to max_patches_per_slide)
        n_saved = 0
        patients_seen = set()
        rng = np.random.default_rng(42)
        for sid, flist in slide_feats.items():
            feats = np.concatenate(flist, axis=0)
            coords = np.concatenate(slide_coords[sid], axis=0)
            if len(feats) > max_patches_per_slide:
                # Deterministic spatially-stratified subsample along 2x+y curve
                order = np.argsort(2 * coords[:, 0].astype(np.int64) + coords[:, 1].astype(np.int64))
                pick = order[np.linspace(0, len(order) - 1, max_patches_per_slide, dtype=np.int64)]
                feats = feats[pick]
                coords = coords[pick]
            h5_path = os.path.join(slides_dir, f"{sid}.h5")
            with h5py.File(h5_path + ".part", "w") as hf:
                hf.create_dataset("features", data=feats.astype(np.float32))
                hf.create_dataset("coords", data=coords.astype(np.int32))
            os.replace(h5_path + ".part", h5_path)
            n_saved += 1
            patients_seen.add(str(sid)[:12])

        rec = {
            "slides_saved": n_saved,
            "unique_patients": len(patients_seen),
            "unique_gdc_file_ids": len(gdc_ids),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        with open(flag, "w") as f:
            json.dump(rec, f, indent=2)
        stats[proj] = rec
        print(f"[TRACE {proj}] saved {n_saved} DX slides ({len(patients_seen)} patients) in {rec['elapsed_sec']}s")
    return stats


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Persistent output dir (e.g. Drive/pancan_official)")
    ap.add_argument("--cache", default="/content/raw_pancan", help="Ephemeral local cache for raw downloads")
    ap.add_argument("--projects", nargs="+", default=["all"], help="'all' for all 31 TCGA cancers, or specific TCGA-* list")
    ap.add_argument("--omics", nargs="+",
                    default=["rna_seq", "mirna_seq", "copynumbervariation", "dnamethylationvariation", "snp"])
    ap.add_argument("--mag", default="5x", choices=["5x", "10x", "20x"])
    ap.add_argument("--max-patches", type=int, default=200)
    ap.add_argument("--meth-max-rows", type=int, default=None, help="Optional cap for smoke testing methylation stream")
    ap.add_argument("--skip-slides", action="store_true")
    ap.add_argument("--skip-omics", action="store_true")
    args = ap.parse_args()

    projects = PANCAN_31 if args.projects == ["all"] else args.projects
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)

    clin, pmap = build_clinical(args.cache, args.out, projects)
    allowed_patients = set(clin["bcr_patient_barcode"].astype(str))

    if not args.skip_omics:
        if "rna_seq" in args.omics:
            process_rna_pancan(args.cache, args.out, allowed_patients, pmap)
        if "mirna_seq" in args.omics:
            process_mirna_pancan(args.cache, args.out, allowed_patients, pmap)
        if "copynumbervariation" in args.omics:
            process_cnv_pancan(args.cache, args.out, allowed_patients, pmap)
        if "snp" in args.omics:
            process_snp_pancan(args.cache, args.out, allowed_patients, pmap)
        if "dnamethylationvariation" in args.omics:
            process_methylation_pancan_stream(args.out, allowed_patients, pmap, keep_cpgs=8192, max_rows=args.meth_max_rows)

    slide_stats = {}
    if not args.skip_slides:
        slide_stats = fetch_trace_ctranspath_slides(
            projects, args.out, os.path.join(args.cache, "trace_tmp"),
            mag=args.mag, max_patches_per_slide=args.max_patches,
        )

    summary = {
        "projects": projects,
        "clinical_patients": int(len(clin)),
        "slides_by_project": slide_stats,
    }
    with open(os.path.join(args.out, "pancan_build_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PAN-CANCER BUILD COMPLETE ===")


if __name__ == "__main__":
    main()
