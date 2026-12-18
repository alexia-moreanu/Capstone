"""Data acquisition and explicitly versioned caching for TCGA-LUAD immune interpretability.

This module builds compact, LUAD-only cached artefacts under
`data/immune_interpretability/cache/` so the full analysis notebook runs quickly
on both this VM and an Apple Silicon MacBook Air without re-reading multi-GB raw
pan-cancer files.

Cache invalidation is explicit: bump `CACHE_VERSION` or pass `force=True`. Never
use time-based cache expiry.

External sources (also registered in `provenance.py`):
- IUCompPath/TRACE TCGA-LUAD CTransPath 5x features & level-0 coordinates
  (Wang et al., 2022, Med Image Anal 81:102559; HuggingFace IUCompPath/TRACE)
- TCGA PanCanAtlas clinical / RNA windows / TabAE features
  (Liu et al., 2018, Cell 173:400-416; Hoadley et al., 2018, Cell 173:291-304)
- UCSC Xena GDC TCGA-LUAD STAR-TPM & GENCODE v36 probemap
  (Goldman et al., 2020, Nat Biotechnol 38:675-678)
- NCI Imaging Data Commons TCGA-SBU-TIL-Maps & TCGA-LUAD DICOM SM WSI headers
  (Abousamra et al., 2022, Front Oncol 11:806603, Zenodo doi:10.5281/zenodo.16966286;
   Saltz et al., 2018, Cell Reports 23:181-193; Fedorov et al., 2023, RadioGraphics 43:e230180)
"""

from __future__ import annotations

import concurrent.futures
import gzip
import io
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pydicom
import requests

from catfusion.config import OMICS_ORDER
from immune_baseline.immune_signatures import SIGNATURES

CACHE_VERSION = "v1"
IDC_S3_BASE = "https://idc-open-data.s3.amazonaws.com"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "immune_interpretability" / "raw"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "immune_interpretability" / "cache"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "immune_interpretability"

# Token lengths in the trained 31-cancer CATfusion checkpoints (54 tokens total).
TRAINED_OMICS_TOKENS: dict[str, int] = {
    "rna_seq": 10,
    "mirna_seq": 1,
    "copynumbervariation": 25,
    "dnamethylationvariation": 8,
    "snp": 10,
}


def _stage_to_number(stage: Any) -> float:
    """Convert AJCC pathologic stage string (e.g. 'Stage IIB') to ordinal 1..4."""
    match = re.search(r"stage\s+(iv|iii|ii|i)", str(stage).lower())
    return float({"i": 1, "ii": 2, "iii": 3, "iv": 4}[match.group(1)]) if match else float("nan")


def _cache_valid(meta_path: Path, expected: dict[str, Any]) -> bool:
    if not meta_path.exists():
        return False
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return all(saved.get(k) == v for k, v in expected.items())


def _write_cache_meta(meta_path: Path, payload: dict[str, Any]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _extract_trace_luad_slides(
    trace_dir: Path,
    max_patches_per_slide: int = 200,
    target_patients: set[str] | None = None,
    extra_slide_ids: set[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract LUAD DX slides from IUCompPath/TRACE 5x Parquet files.

    Reproduces `05_build_pancan_trace_and_gdc.py` (spatially stratified subsample
    along `2*x + y` when a slide has > `max_patches_per_slide` patches). When
    `target_patients` is provided, pre-scans only `slide_id` metadata (<1s) to
    select each patient's lexicographically first DX slide and reads only the
    matching row groups in chunks.
    """
    pq_files = sorted(trace_dir.glob("part-*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No TRACE LUAD parquet files found in {trace_dir}")

    # Pass 1: fast metadata scan of `slide_id` across all parquet parts (<1s)
    file_rg_sids: list[tuple[Path, list[tuple[int, str]]]] = []
    all_dx_sids: set[str] = set()
    for pq_path in pq_files:
        pf = pq.ParquetFile(pq_path)
        sids = pf.read(columns=["slide_id"])["slide_id"].to_pylist()
        # Each row group in TRACE LUAD has 1 row; verify row_group alignment safely
        if pf.num_row_groups == len(sids):
            rg_pairs = [(rg, str(sid)) for rg, sid in enumerate(sids) if sid and "DX" in str(sid)]
            for _, sid in rg_pairs:
                all_dx_sids.add(sid)
            file_rg_sids.append((pq_path, rg_pairs))
        else:
            file_rg_sids.append((pq_path, []))
            for sid in sids:
                if sid and "DX" in str(sid):
                    all_dx_sids.add(str(sid))

    # Select lexicographically first DX slide per patient (matching 06_train_pancan_official_catfusion.py)
    wanted_sids: set[str] | None = None
    if target_patients is not None:
        first_by_pid: dict[str, str] = {}
        for sid in sorted(all_dx_sids):
            pid = sid[:12]
            if pid in target_patients and pid not in first_by_pid:
                first_by_pid[pid] = sid
        wanted_sids = set(first_by_pid.values())
        if extra_slide_ids:
            wanted_sids.update(extra_slide_ids)

    import pyarrow as pa

    slide_feats: dict[str, list[np.ndarray]] = defaultdict(list)
    slide_coords: dict[str, list[np.ndarray]] = defaultdict(list)

    for pq_path, _rg_pairs in file_rg_sids:
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(
            batch_size=32,
            columns=["slide_id", "coords", "embeddings"],
            use_threads=False,
        ):
            sids = batch.column(0).to_pylist()
            c_col = batch.column(1)
            e_col = batch.column(2)
            c_off = c_col.offsets.to_numpy(zero_copy_only=False)
            e_off = e_col.offsets.to_numpy(zero_copy_only=False)
            c_inner = c_col.values
            e_inner = e_col.values
            c_in_off = c_inner.offsets.to_numpy(zero_copy_only=False)
            e_in_off = e_inner.offsets.to_numpy(zero_copy_only=False)
            c_vals = c_inner.values.to_numpy(zero_copy_only=False)
            e_vals = e_inner.values.to_numpy(zero_copy_only=False)

            for row_i, sid in enumerate(sids):
                if not sid or "DX" not in str(sid):
                    continue
                if wanted_sids is not None and sid not in wanted_sids:
                    continue
                p0, p1 = int(c_off[row_i]), int(c_off[row_i + 1])
                ep0, ep1 = int(e_off[row_i]), int(e_off[row_i + 1])
                n_p = p1 - p0
                if n_p <= 0 or (ep1 - ep0) != n_p:
                    continue
                c_arr = c_vals[int(c_in_off[p0]) : int(c_in_off[p1])].astype(np.int32, copy=False).reshape(n_p, 2)
                e_arr = e_vals[int(e_in_off[ep0]) : int(e_in_off[ep1])].astype(np.float32, copy=False).reshape(n_p, 768)
                slide_coords[sid].append(c_arr.copy())
                slide_feats[sid].append(e_arr.copy())
        pa.default_memory_pool().release_unused()

    slides: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sid in sorted(slide_feats.keys()):
        feats = np.concatenate(slide_feats.pop(sid), axis=0)
        coords = np.concatenate(slide_coords.pop(sid), axis=0)
        if len(feats) > max_patches_per_slide:
            order = np.argsort(2 * coords[:, 0].astype(np.int64) + coords[:, 1].astype(np.int64))
            pick = order[np.linspace(0, len(order) - 1, max_patches_per_slide, dtype=np.int64)]
            feats = feats[pick]
            coords = coords[pick]
        slides[sid] = (feats.astype(np.float32), coords.astype(np.int32))
    return slides


def _infer_patch_step(coords: np.ndarray) -> int:
    """Infer level-0 patch spacing (pixels) from minimal positive grid delta."""
    steps = []
    for axis in (0, 1):
        vals = np.unique(coords[:, axis])
        if len(vals) > 1:
            diffs = np.diff(vals)
            diffs = diffs[diffs > 0]
            if len(diffs) > 0:
                # 5x patches of 256 px correspond to 2048 px at 40x or 1024 px at 20x.
                steps.append(int(np.min(diffs)))
    if not steps:
        return 2048
    step = int(min(steps))
    # Snap noisy non-power-of-two spacing only if clearly matching standard 1024/2048 grid.
    return step


def build_luad_cohort_cache(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    reference_slide_h5: Path | None = None,
) -> tuple[Path, Path]:
    """Assemble the compact LUAD cohort bundle (`luad_cohort_tensors.npz` + `luad_cohort_meta.tsv`).

    Aligns the 386 TCGA-LUAD patients present in `pancan_oof_predictions.csv` across:
    - Exact 100-patch deterministic inference input (seed `42 + pancan_item_idx`)
      and level-0 coordinates `(x, y)` from IUCompPath/TRACE 5x parquets.
    - Exact 5-fold CV assignments from `fold{0..4}_preds.npz`.
    - All 5 TabAE omics latent tensors + raw `windows/rna_seq.npz` (10 x 1024 genes).
    - TCGA-CDR clinical metadata (`clinical_pfi.tsv`: PFI, OS, age, gender, stage).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "luad_cohort_tensors.npz"
    meta_tsv = cache_dir / "luad_cohort_meta.tsv"
    stamp_path = cache_dir / "luad_cohort_cache.json"
    expected_stamp = {"cache_version": CACHE_VERSION, "module": "luad_cohort", "n_patches": 100}

    if not force and npz_path.exists() and meta_tsv.exists() and _cache_valid(stamp_path, expected_stamp):
        return npz_path, meta_tsv

    oof = pd.read_csv(raw_dir / "pancan_oof_predictions.csv")
    oof["pancan_item_idx"] = np.arange(len(oof), dtype=np.int64)

    # Exact fold membership from fold{0..4}_preds.npz
    fold_of = np.full(len(oof), -1, dtype=np.int32)
    for k in range(5):
        fp = np.load(raw_dir / "catfusion_folds" / f"fold{k}_preds.npz")
        test_idx = fp["test_idx"].astype(np.int64)
        fold_of[test_idx] = k
        max_diff = float(np.max(np.abs(oof["oof_pred_hazard"].values[test_idx] - fp["test_pred"])))
        if max_diff > 1e-4:
            raise RuntimeError(f"Fold {k} OOF mismatch against pancan_oof_predictions.csv: {max_diff}")
    if (fold_of < 0).any():
        raise RuntimeError("Some patients in pancan_oof_predictions.csv have no fold assignment.")
    oof["fold_id"] = fold_of

    luad = oof[oof["project_id"] == "TCGA-LUAD"].copy().reset_index(drop=True)
    luad_pids = luad["patient_id"].tolist()

    # Extract TRACE LUAD slides and select lexicographically first slide per patient
    # (matching `06_train_pancan_official_catfusion.py` lines 207-210).
    extra_sids = {reference_slide_h5.stem} if reference_slide_h5 is not None and reference_slide_h5.exists() else None
    all_slides = _extract_trace_luad_slides(
        raw_dir / "trace_luad",
        max_patches_per_slide=200,
        target_patients=set(luad_pids),
        extra_slide_ids=extra_sids,
    )
    if reference_slide_h5 is not None and reference_slide_h5.exists():
        ref_sid = reference_slide_h5.stem
        if ref_sid in all_slides:
            with h5py.File(reference_slide_h5, "r") as hf:
                ref_f = np.asarray(hf["features"][:], dtype=np.float32)
                ref_c = np.asarray(hf["coords"][:], dtype=np.int32)
            got_f, got_c = all_slides[ref_sid]
            assert np.array_equal(got_c, ref_c), f"Coords mismatch on reference slide {ref_sid}"
            assert np.allclose(got_f, ref_f, atol=1e-6), f"Features mismatch on reference slide {ref_sid}"

    patient_to_slide: dict[str, str] = {}
    for sid in sorted(all_slides.keys()):
        pid = sid[:12]
        if pid not in patient_to_slide:
            patient_to_slide[pid] = sid

    n_luad = len(luad_pids)
    wsi_features = np.zeros((n_luad, 100, 768), dtype=np.float32)
    wsi_coords = np.zeros((n_luad, 100, 2), dtype=np.int32)
    wsi_patch_step = np.zeros(n_luad, dtype=np.int32)
    wsi_n_raw_patches = np.zeros(n_luad, dtype=np.int32)
    slide_ids: list[str] = []
    slide_barcodes: list[str] = []

    for i, (pid, item_idx) in enumerate(zip(luad_pids, luad["pancan_item_idx"].values)):
        if pid not in patient_to_slide:
            raise KeyError(f"Missing TRACE LUAD slide for patient {pid}")
        sid = patient_to_slide[pid]
        feats_raw, coords_raw = all_slides[sid]
        # Match PackedSlideCohortDataset fp16 storage + deterministic_eval(seed=42) sampling
        feats_fp16 = feats_raw.astype(np.float16).astype(np.float32)
        ranked = 2 * coords_raw[:, 0].astype(np.int64) + coords_raw[:, 1].astype(np.int64)
        n_avail = feats_fp16.shape[0]
        rng = np.random.default_rng(42 + int(item_idx))
        idx = rng.choice(n_avail, size=100, replace=(n_avail < 100))
        order = np.argsort(ranked[idx])
        chosen = idx[order]

        wsi_features[i] = feats_fp16[chosen]
        wsi_coords[i] = coords_raw[chosen]
        wsi_patch_step[i] = _infer_patch_step(coords_raw)
        wsi_n_raw_patches[i] = n_avail
        slide_ids.append(sid)
        slide_barcodes.append(sid.split(".")[0])

    # Load all 5 TabAE feature files using exact first-occurrence patient matching (low-RAM row slicing)
    omics_arrays: dict[str, np.ndarray] = {}
    for omic in OMICS_ORDER:
        h5_path = raw_dir / "tabae" / f"{omic}_features.h5"
        with h5py.File(h5_path, "r") as hf:
            raw_names = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in hf["samplenames"][:]]
            p2i: dict[str, int] = {}
            for row_idx, sname in enumerate(raw_names):
                pid = sname[:12]
                if pid not in p2i:
                    p2i[pid] = row_idx
            rows_needed = [p2i[pid] for pid in luad_pids]
            uniq_sorted = sorted(set(rows_needed))
            pos_map = {r: k for k, r in enumerate(uniq_sorted)}
            sub_feats = np.asarray(hf["features"][uniq_sorted], dtype=np.float32)
        omics_arrays[omic] = np.stack([sub_feats[pos_map[r]] for r in rows_needed], axis=0).astype(np.float32)
        assert omics_arrays[omic].shape == (n_luad, TRAINED_OMICS_TOKENS[omic], 1024), (
            f"Unexpected shape for {omic}: {omics_arrays[omic].shape}"
        )

    # Load raw RNA-seq 10x1024 windows + 10,240 HGNC gene names for Analysis 2
    # IMPORTANT: materialize `windows` ONCE outside any loop (NpzFile decompresses on every __getitem__!).
    with np.load(raw_dir / "windows" / "rna_seq.npz", allow_pickle=True) as rna_win_npz:
        rna_sn = [str(s) for s in rna_win_npz["samplenames"]]
        rna_p2i: dict[str, int] = {}
        for row_idx, sname in enumerate(rna_sn):
            pid = sname[:12]
            if pid not in rna_p2i:
                rna_p2i[pid] = row_idx
        rna_rows = [rna_p2i[pid] for pid in luad_pids]
        all_rna_win = rna_win_npz["windows"]
        rna_windows = np.asarray(all_rna_win[rna_rows], dtype=np.float32)
        del all_rna_win
        rna_genes = np.asarray([str(g) for g in rna_win_npz["features"]], dtype=str)
    assert rna_windows.shape == (n_luad, 10, 1024)
    assert len(rna_genes) == 10240

    # Join clinical_pfi.tsv (TCGA-CDR; Liu et al., 2018)
    clin = pd.read_csv(raw_dir / "clinical_pfi.tsv", sep="\t")
    clin["patient_id"] = clin["bcr_patient_barcode"].astype(str).str[:12]
    clin = clin.drop_duplicates(subset="patient_id", keep="first").set_index("patient_id")

    meta = luad[["patient_id", "project_id", "pancan_item_idx", "fold_id", "PFI", "PFI.time", "oof_pred_hazard"]].copy()
    meta["slide_id"] = slide_ids
    meta["slide_barcode"] = slide_barcodes
    meta["wsi_patch_step"] = wsi_patch_step
    meta["wsi_n_raw_patches"] = wsi_n_raw_patches
    for col in ["OS", "OS.time", "age_at_initial_pathologic_diagnosis", "gender", "ajcc_pathologic_tumor_stage"]:
        if col in clin.columns:
            meta[col] = [clin.loc[pid, col] if pid in clin.index else np.nan for pid in luad_pids]
    meta = meta.rename(columns={"age_at_initial_pathologic_diagnosis": "age", "ajcc_pathologic_tumor_stage": "stage_raw"})
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce")
    meta["stage"] = meta["stage_raw"].map(_stage_to_number)
    meta["OS"] = pd.to_numeric(meta["OS"], errors="coerce")
    meta["OS.time"] = pd.to_numeric(meta["OS.time"], errors="coerce")
    meta.to_csv(meta_tsv, sep="\t", index=False)

    np.savez(
        npz_path,
        patient_ids=np.asarray(luad_pids, dtype=str),
        slide_ids=np.asarray(slide_ids, dtype=str),
        slide_barcodes=np.asarray(slide_barcodes, dtype=str),
        pancan_item_idx=luad["pancan_item_idx"].values.astype(np.int64),
        fold_id=luad["fold_id"].values.astype(np.int32),
        oof_pred_hazard=luad["oof_pred_hazard"].values.astype(np.float32),
        wsi_features=wsi_features.astype(np.float16),
        wsi_coords=wsi_coords,
        wsi_patch_step=wsi_patch_step,
        rna_windows=rna_windows,
        rna_genes=rna_genes,
        **{f"omics_{k}": v for k, v in omics_arrays.items()},
    )
    _write_cache_meta(
        stamp_path,
        {**expected_stamp, "n_patients": n_luad, "n_rna_genes": len(rna_genes)},
    )
    return npz_path, meta_tsv


def load_luad_cohort_cache(cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load the cached LUAD cohort tensors and metadata table."""
    npz_path = cache_dir / "luad_cohort_tensors.npz"
    meta_tsv = cache_dir / "luad_cohort_meta.tsv"
    if not npz_path.exists() or not meta_tsv.exists():
        raise FileNotFoundError(
            f"LUAD cohort cache missing in {cache_dir}. Run build_luad_cohort_cache() first."
        )
    with np.load(npz_path, allow_pickle=False) as d:
        tensors = {k: d[k] for k in d.files}
    if "wsi_features" in tensors and tensors["wsi_features"].dtype == np.float16:
        tensors["wsi_features"] = tensors["wsi_features"].astype(np.float32)
    meta = pd.read_csv(meta_tsv, sep="\t")
    return tensors, meta


def build_xena_luad_cache(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
) -> tuple[Path, Path]:
    """Parse UCSC Xena GDC TCGA-LUAD STAR-TPM (`log2(TPM+1)`) into two compact files.

    1. `xena_luad_gene_stats.tsv`: per-gene mean and variance across primary LUAD
       tumours (and specifically across the 386 CATfusion LUAD patients) for
       expression-mean & variance-matched background sampling in Analysis 2.
    2. `xena_luad_immune18.tsv`: per-patient raw `log2(TPM+1)` expression of the
       18 genes in `immune_baseline.SIGNATURES` for fold-strict z-scoring in Analysis 3.

    Source: Goldman et al. (2020), Nat Biotechnol 38:675-678.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats_path = cache_dir / "xena_luad_gene_stats.tsv"
    imm18_path = cache_dir / "xena_luad_immune18.tsv"
    stamp_path = cache_dir / "xena_luad_cache.json"
    expected_stamp = {"cache_version": CACHE_VERSION, "module": "xena_luad"}

    if not force and stats_path.exists() and imm18_path.exists() and _cache_valid(stamp_path, expected_stamp):
        return stats_path, imm18_path

    _, meta = load_luad_cohort_cache(cache_dir)
    catfusion_pids = set(meta["patient_id"].tolist())

    probemap = pd.read_csv(
        raw_dir / "xena" / "gencode.v36.annotation.gtf.gene.probemap",
        sep="\t",
        usecols=[0, 1],
    )
    probemap.columns = ["ensembl_id", "gene"]
    id_to_gene = dict(zip(probemap["ensembl_id"], probemap["gene"]))
    immune18_genes = {g for gs in SIGNATURES.values() for g in gs}

    tpm_gz = raw_dir / "xena" / "TCGA-LUAD.star_tpm.tsv.gz"
    with gzip.open(tpm_gz, "rt", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")[1:]
        # Primary solid tumour (code "01"), sorted lexicographically, first vial per patient
        # — identical to immune_baseline/immune_signatures.py::load_cohort().
        primary_cols = sorted(
            [(s, idx) for idx, s in enumerate(header) if len(s) >= 15 and s[13:15] == "01"],
            key=lambda pair: pair[0],
        )
        seen_pids: set[str] = set()
        keep_indices: list[int] = []
        keep_pids: list[str] = []
        for s, idx in primary_cols:
            pid = s[:12]
            if pid not in seen_pids:
                seen_pids.add(pid)
                keep_indices.append(idx)
                keep_pids.append(pid)

        keep_idx_arr = np.asarray(keep_indices, dtype=np.int64)
        in_catfusion = np.asarray([pid in catfusion_pids for pid in keep_pids], dtype=bool)

        # Accumulate gene stats; if multiple Ensembl IDs map to the same HGNC symbol,
        # keep the highest mean expression (standard convention, recorded in stats table).
        best_gene_row: dict[str, tuple[float, float, float, float, str]] = {}
        immune18_rows: dict[str, np.ndarray] = {}

        for line in f:
            ensembl_id, rest = line.split("\t", 1)
            gene = id_to_gene.get(ensembl_id)
            if not gene:
                continue
            vals = np.fromstring(rest, sep="\t", dtype=np.float64)[keep_idx_arr]
            mean_all = float(vals.mean())
            var_all = float(vals.var(ddof=0))
            mean_cat = float(vals[in_catfusion].mean())
            var_cat = float(vals[in_catfusion].var(ddof=0))
            prev = best_gene_row.get(gene)
            if prev is None or mean_all > prev[0]:
                best_gene_row[gene] = (mean_all, var_all, mean_cat, var_cat, ensembl_id)
                if gene in immune18_genes:
                    immune18_rows[gene] = vals.astype(np.float32)

    stats_df = pd.DataFrame(
        [
            {
                "gene": g,
                "ensembl_id": rec[4],
                "luad_all_mean": rec[0],
                "luad_all_var": rec[1],
                "luad_catfusion_mean": rec[2],
                "luad_catfusion_var": rec[3],
            }
            for g, rec in sorted(best_gene_row.items())
        ]
    )
    stats_df.to_csv(stats_path, sep="\t", index=False)

    imm_df = pd.DataFrame(immune18_rows, index=keep_pids)
    imm_df.index.name = "patient_id"
    imm_df.to_csv(imm18_path, sep="\t")

    _write_cache_meta(
        stamp_path,
        {
            **expected_stamp,
            "n_primary_luad_patients": len(keep_pids),
            "n_catfusion_overlap": int(in_catfusion.sum()),
            "n_genes": len(stats_df),
        },
    )
    return stats_path, imm18_path


def _s3_list_series_objects(crdc_series_uuid: str, session: requests.Session) -> list[tuple[str, int]]:
    """List `(key, size_bytes)` objects under an IDC public S3 series UUID (no auth)."""
    url = f"{IDC_S3_BASE}/?list-type=2&prefix={crdc_series_uuid}/"
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    items = []
    for content in root.findall("s3:Contents", ns):
        key = content.find("s3:Key", ns).text
        size = int(content.find("s3:Size", ns).text)
        if key and key.endswith(".dcm"):
            items.append((key, size))
    return items


def _read_sm_level0_header(
    sm_crdc_uuid: str,
    session: requests.Session,
    range_bytes: int = 131072,
) -> dict[str, Any]:
    """Fetch only the DICOM header (first 128 KB) of the largest SM level-0 instance.

    Avoids downloading gigabyte WSI files while extracting exact `TotalPixelMatrixColumns`,
    `TotalPixelMatrixRows`, `PixelSpacing` (mm/px), `ImagedVolumeWidth/Height`, and
    `ContainerIdentifier`.
    """
    objs = _s3_list_series_objects(sm_crdc_uuid, session)
    if not objs:
        return {}
    # Largest .dcm object in an IDC SM series is always the level-0 base pyramid image.
    largest_key, largest_size = max(objs, key=lambda kv: kv[1])
    # Also note the smallest RESAMPLED/OVERVIEW image for fast H&E thumbnail downloads.
    smallest_key, smallest_size = min(objs, key=lambda kv: kv[1])

    url = f"{IDC_S3_BASE}/{largest_key}"
    from pydicom.filereader import read_partial

    def _stop_before_per_frame(tag, _vr, _length):
        # (5200, 9229) is SharedFunctionalGroupsSequence; (5200, 9230) is PerFrameFunctionalGroupsSequence
        return (tag.group, tag.element) >= (0x5200, 0x9230)

    ds = None
    for n_bytes in (range_bytes, 524288):
        resp = session.get(url, headers={"Range": f"bytes=0-{n_bytes - 1}"}, timeout=30)
        resp.raise_for_status()
        try:
            ds = read_partial(io.BytesIO(resp.content), stop_when=_stop_before_per_frame, force=True)
            break
        except Exception:
            ds = None
            continue
    if ds is None:
        return {
            "sm_crdc_uuid": sm_crdc_uuid,
            "sm_lvl0_key": largest_key,
            "sm_lvl0_bytes": largest_size,
            "sm_thumb_key": smallest_key,
            "sm_thumb_bytes": smallest_size,
        }

    mpp_row_mm = float("nan")
    mpp_col_mm = float("nan")
    if hasattr(ds, "SharedFunctionalGroupsSequence") and len(ds.SharedFunctionalGroupsSequence) > 0:
        pm = ds.SharedFunctionalGroupsSequence[0].get("PixelMeasuresSequence", [])
        if len(pm) > 0 and "PixelSpacing" in pm[0]:
            mpp_row_mm = float(pm[0].PixelSpacing[0])
            mpp_col_mm = float(pm[0].PixelSpacing[1])

    return {
        "sm_crdc_uuid": sm_crdc_uuid,
        "sm_lvl0_key": largest_key,
        "sm_lvl0_bytes": largest_size,
        "sm_thumb_key": smallest_key,
        "sm_thumb_bytes": smallest_size,
        "sm_container_id": str(getattr(ds, "ContainerIdentifier", "")),
        "wsi_cols": int(getattr(ds, "TotalPixelMatrixColumns", 0)),
        "wsi_rows": int(getattr(ds, "TotalPixelMatrixRows", 0)),
        "wsi_imaged_width_mm": float(getattr(ds, "ImagedVolumeWidth", float("nan"))),
        "wsi_imaged_height_mm": float(getattr(ds, "ImagedVolumeHeight", float("nan"))),
        "level0_mpp_row_mm": mpp_row_mm,
        "level0_mpp_col_mm": mpp_col_mm,
    }


def _decode_til_seg_bytes(raw_dcm: bytes) -> dict[str, Any]:
    """Decode one IDC `TCGA-SBU-TIL-Maps` DICOM SEG file into a 2D map + metadata."""
    ds = pydicom.dcmread(io.BytesIO(raw_dcm))
    arr = ds.pixel_array
    seg_type = str(getattr(ds, "SegmentationType", ""))
    max_val = float(getattr(ds, "MaximumFractionalValue", 255.0))
    if seg_type == "FRACTIONAL":
        til_map = (arr.astype(np.float32) / max_val).astype(np.float32)
    else:
        til_map = (arr > 0).astype(np.float32)

    til_mpp_row_mm = float("nan")
    til_mpp_col_mm = float("nan")
    if hasattr(ds, "SharedFunctionalGroupsSequence") and len(ds.SharedFunctionalGroupsSequence) > 0:
        pm = ds.SharedFunctionalGroupsSequence[0].get("PixelMeasuresSequence", [])
        if len(pm) > 0 and "PixelSpacing" in pm[0]:
            til_mpp_row_mm = float(pm[0].PixelSpacing[0])
            til_mpp_col_mm = float(pm[0].PixelSpacing[1])

    ref_sm_uid = ""
    if hasattr(ds, "ReferencedSeriesSequence") and len(ds.ReferencedSeriesSequence) > 0:
        ref_sm_uid = str(ds.ReferencedSeriesSequence[0].SeriesInstanceUID)

    return {
        "til_map": til_map,
        "container_id": str(getattr(ds, "ContainerIdentifier", "")),
        "ref_sm_series_uid": ref_sm_uid,
        "seg_type": seg_type,
        "til_rows": int(til_map.shape[0]),
        "til_cols": int(til_map.shape[1]),
        "til_mpp_row_mm": til_mpp_row_mm,
        "til_mpp_col_mm": til_mpp_col_mm,
    }


def build_idc_til_cache(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    max_workers: int = 8,
) -> tuple[Path, Path]:
    """Download & cache exact slide-matched TIL maps and level-0 SM WSI headers from IDC.

    For each of the 386 CATfusion TCGA-LUAD slides:
    - Primary TIL map: Abousamra et al. (2022) `Stony Brook Inception-V4 Fractional TIL Map`
      (continuous lymphocyte probability on a 50x50 um grid, CC BY 4.0, Zenodo 10.5281/zenodo.16966286).
    - Sensitivity TIL map: Saltz et al. (2018) `Stony Brook CNN-generated TIL Map`
      (binary lymphocyte mask on a 50x50 um grid).
    - Slide-level join: matches the patient's exact selected `slide_barcode`
      (e.g. `TCGA-05-4249-01Z-00-DX1`) against DICOM SEG `ContainerIdentifier`,
      guaranteeing multi-slide patients never align patches from DX2 onto a DX1 map.
    - Reads only the 128 KB DICOM header of the referenced level-0 SM WSI to obtain
      exact `level0_mpp_mm` and `TotalPixelMatrixRows/Columns`.
    """
    from idc_index import IDCClient

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "til_slide_manifest.tsv"
    maps_dir = cache_dir / "til_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = cache_dir / "idc_til_cache.json"
    expected_stamp = {"cache_version": CACHE_VERSION, "module": "idc_til_maps"}

    if not force and manifest_path.exists() and _cache_valid(stamp_path, expected_stamp):
        return manifest_path, maps_dir

    _, meta = load_luad_cohort_cache(cache_dir)
    target_by_pid = dict(zip(meta["patient_id"], meta["slide_barcode"]))
    target_pids = set(target_by_pid.keys())

    client = IDCClient()
    idx_df = client.index
    til_df = idx_df[
        (idx_df["analysis_result_id"] == "tcga_sbu_til_maps")
        & (idx_df["collection_id"] == "tcga_luad")
        & (idx_df["PatientID"].isin(target_pids))
    ].copy()
    sm_df = idx_df[
        (idx_df["collection_id"] == "tcga_luad")
        & (idx_df["Modality"] == "SM")
        & (idx_df["PatientID"].isin(target_pids))
    ].copy()
    sm_uid_to_uuid = dict(zip(sm_df["SeriesInstanceUID"], sm_df["crdc_series_uuid"]))

    def _fetch_til_series(row: dict[str, Any]) -> dict[str, Any]:
        sess = requests.Session()
        uuid = row["crdc_series_uuid"]
        objs = _s3_list_series_objects(uuid, sess)
        if not objs:
            return {"ok": False, "pid": row["PatientID"], "desc": row["SeriesDescription"], "uuid": uuid}
        key, size = objs[0]
        r = sess.get(f"{IDC_S3_BASE}/{key}", timeout=45)
        r.raise_for_status()
        decoded = _decode_til_seg_bytes(r.content)
        decoded.update(
            {
                "ok": True,
                "pid": row["PatientID"],
                "desc": row["SeriesDescription"],
                "til_series_uid": row["SeriesInstanceUID"],
                "til_crdc_uuid": uuid,
                "til_s3_key": key,
                "til_bytes": size,
            }
        )
        return decoded

    # Fetch both primary (Inception-V4 Fractional) and sensitivity (Saltz 2018 CNN) maps
    wanted_descs = {
        "Stony Brook Inception-V4 Fractional TIL Map",
        "Stony Brook CNN-generated TIL Map",
    }
    rows_to_fetch = til_df[til_df["SeriesDescription"].isin(wanted_descs)][
        ["PatientID", "SeriesDescription", "SeriesInstanceUID", "crdc_series_uuid"]
    ].to_dict("records")

    fetched_frac: dict[tuple[str, str], dict[str, Any]] = {}
    fetched_saltz: dict[tuple[str, str], dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_fetch_til_series, rows_to_fetch):
            if not res.get("ok"):
                continue
            key_pair = (res["pid"], res["container_id"])
            if res["desc"] == "Stony Brook Inception-V4 Fractional TIL Map":
                fetched_frac[key_pair] = res
            elif res["desc"] == "Stony Brook CNN-generated TIL Map":
                fetched_saltz[key_pair] = res

    # Collect unique referenced SM series UIDs for exact matched slides so we fetch each header once
    matched_records: list[dict[str, Any]] = []
    sm_uids_needed: set[str] = set()
    for _, mrow in meta.iterrows():
        pid = str(mrow["patient_id"])
        barcode = str(mrow["slide_barcode"])
        frac = fetched_frac.get((pid, barcode))
        saltz = fetched_saltz.get((pid, barcode))
        if frac is not None and frac["ref_sm_series_uid"]:
            sm_uids_needed.add(frac["ref_sm_series_uid"])
        elif saltz is not None and saltz["ref_sm_series_uid"]:
            sm_uids_needed.add(saltz["ref_sm_series_uid"])
        matched_records.append(
            {
                "patient_id": pid,
                "slide_id": str(mrow["slide_id"]),
                "slide_barcode": barcode,
                "frac": frac,
                "saltz": saltz,
            }
        )

    # Instant lookup of exact level-0 WSI dimensions and PixelSpacing from IDC sm_instance_index
    client.fetch_index("sm_instance_index")
    sm_inst = client.sm_instance_index
    sm_inst_sub = sm_inst[sm_inst["SeriesInstanceUID"].isin(sm_uids_needed)].copy()
    sm_headers: dict[str, dict[str, Any]] = {}
    for sm_uid, grp in sm_inst_sub.groupby("SeriesInstanceUID"):
        # Level-0 base image has the largest TotalPixelMatrixColumns in the pyramid
        lvl0 = grp.sort_values("TotalPixelMatrixColumns", ascending=False).iloc[0]
        mpp = float(lvl0["PixelSpacing_0"]) if pd.notna(lvl0["PixelSpacing_0"]) else float("nan")
        wsi_c = int(lvl0["TotalPixelMatrixColumns"]) if pd.notna(lvl0["TotalPixelMatrixColumns"]) else 0
        wsi_r = int(lvl0["TotalPixelMatrixRows"]) if pd.notna(lvl0["TotalPixelMatrixRows"]) else 0
        sm_uuid = sm_uid_to_uuid.get(sm_uid, "")
        sm_headers[str(sm_uid)] = {
            "sm_crdc_uuid": sm_uuid,
            "sm_thumb_key": "",
            "wsi_cols": wsi_c,
            "wsi_rows": wsi_r,
            "wsi_imaged_width_mm": float(wsi_c * mpp) if (wsi_c > 0 and np.isfinite(mpp)) else float("nan"),
            "wsi_imaged_height_mm": float(wsi_r * mpp) if (wsi_r > 0 and np.isfinite(mpp)) else float("nan"),
            "level0_mpp_row_mm": mpp,
            "level0_mpp_col_mm": mpp,
        }

    manifest_rows: list[dict[str, Any]] = []
    for rec in matched_records:
        pid = rec["patient_id"]
        barcode = rec["slide_barcode"]
        frac = rec["frac"]
        saltz = rec["saltz"]
        ref_sm_uid = (
            frac["ref_sm_series_uid"]
            if frac is not None
            else (saltz["ref_sm_series_uid"] if saltz is not None else "")
        )
        hdr = sm_headers.get(ref_sm_uid, {})

        # Save decoded TIL array(s) in one compact per-slide .npz (~5-20 KB each)
        save_dict: dict[str, np.ndarray] = {}
        if frac is not None:
            save_dict["til_frac"] = frac["til_map"]
        if saltz is not None:
            save_dict["til_saltz_bin"] = saltz["til_map"]
        map_rel = ""
        if save_dict:
            map_file = maps_dir / f"{barcode}.npz"
            np.savez_compressed(map_file, **save_dict)
            map_rel = str(map_file.relative_to(cache_dir))

        manifest_rows.append(
            {
                "patient_id": pid,
                "slide_id": rec["slide_id"],
                "slide_barcode": barcode,
                "has_frac_til": frac is not None,
                "has_saltz_til": saltz is not None,
                "map_file": map_rel,
                "til_rows": frac["til_rows"] if frac else (saltz["til_rows"] if saltz else 0),
                "til_cols": frac["til_cols"] if frac else (saltz["til_cols"] if saltz else 0),
                "til_mpp_row_mm": frac["til_mpp_row_mm"] if frac else float("nan"),
                "til_mpp_col_mm": frac["til_mpp_col_mm"] if frac else float("nan"),
                "til_frac_series_uid": frac["til_series_uid"] if frac else "",
                "til_saltz_series_uid": saltz["til_series_uid"] if saltz else "",
                "ref_sm_series_uid": ref_sm_uid,
                "sm_crdc_uuid": hdr.get("sm_crdc_uuid", ""),
                "sm_thumb_key": hdr.get("sm_thumb_key", ""),
                "wsi_cols": hdr.get("wsi_cols", 0),
                "wsi_rows": hdr.get("wsi_rows", 0),
                "wsi_imaged_width_mm": hdr.get("wsi_imaged_width_mm", float("nan")),
                "wsi_imaged_height_mm": hdr.get("wsi_imaged_height_mm", float("nan")),
                "level0_mpp_row_mm": hdr.get("level0_mpp_row_mm", float("nan")),
                "level0_mpp_col_mm": hdr.get("level0_mpp_col_mm", float("nan")),
            }
        )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, sep="\t", index=False)
    _write_cache_meta(
        stamp_path,
        {
            **expected_stamp,
            "n_slides_total": len(manifest_df),
            "n_exact_frac_matched": int(manifest_df["has_frac_til"].sum()),
            "n_exact_saltz_matched": int(manifest_df["has_saltz_til"].sum()),
        },
    )
    return manifest_path, maps_dir


def fetch_he_thumbnail(
    slide_barcode: str,
    manifest_df: pd.DataFrame,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> np.ndarray | None:
    """Download (and cache) the compact low-resolution RGB H&E thumbnail for one slide.

    Fetches the smallest DICOM SM pyramid instance (`~0.3-1.5 MB`) directly from
    IDC public S3 so Figure 1 and Figure 3 visual overlays show real H&E histology.
    """
    thumb_dir = cache_dir / "thumbnails"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    out_npz = thumb_dir / f"{slide_barcode}_thumb.npz"
    if out_npz.exists():
        return np.load(out_npz)["rgb"]

    sub = manifest_df[manifest_df["slide_barcode"] == slide_barcode]
    if sub.empty:
        return None
    sm_uuid = str(sub.iloc[0].get("sm_crdc_uuid", ""))
    if not sm_uuid:
        return None

    sess = requests.Session()
    objs = _s3_list_series_objects(sm_uuid, sess)
    if not objs:
        return None
    # Prefer the single-frame RGB THUMBNAIL instance (clean true-color H&E), falling back to smallest RESAMPLED VOLUME.
    objs_sorted = sorted(objs, key=lambda kv: kv[1])
    best_rgb: np.ndarray | None = None
    fallback_rgb: np.ndarray | None = None
    for key, size in objs_sorted:
        if size > 15_000_000:
            continue
        r = sess.get(f"{IDC_S3_BASE}/{key}", timeout=45)
        r.raise_for_status()
        ds = pydicom.dcmread(io.BytesIO(r.content))
        img_type = [str(x).upper() for x in getattr(ds, "ImageType", [])]
        if "LABEL" in img_type or "OVERVIEW" in img_type:
            continue
        arr = ds.pixel_array
        pi = str(getattr(ds, "PhotometricInterpretation", "RGB")).upper()
        if arr.ndim == 3 and arr.shape[-1] == 3:
            if pi.startswith("YBR"):
                from pydicom.pixel_data_handlers.util import convert_color_space
                arr = convert_color_space(arr, pi, "RGB")
            rgb = arr.astype(np.uint8)
        elif arr.ndim == 4 and arr.shape[-1] == 3:
            if pi.startswith("YBR"):
                from pydicom.pixel_data_handlers.util import convert_color_space
                arr = convert_color_space(arr, pi, "RGB")
            rows_tot = int(getattr(ds, "TotalPixelMatrixRows", 0))
            cols_tot = int(getattr(ds, "TotalPixelMatrixColumns", 0))
            tr, tc = arr.shape[1], arr.shape[2]
            n_cols = max(1, int(np.ceil(cols_tot / tc)))
            n_rows = max(1, int(np.ceil(rows_tot / tr)))
            canvas = np.full((n_rows * tr, n_cols * tc, 3), 255, dtype=np.uint8)
            for idx_f in range(min(arr.shape[0], n_rows * n_cols)):
                rr, cc = divmod(idx_f, n_cols)
                canvas[rr * tr : (rr + 1) * tr, cc * tc : (cc + 1) * tc] = arr[idx_f]
            rgb = canvas[:rows_tot, :cols_tot]
        else:
            continue

        if "THUMBNAIL" in img_type and pi == "RGB":
            best_rgb = rgb
            break
        if fallback_rgb is None:
            fallback_rgb = rgb

    if best_rgb is None:
        best_rgb = fallback_rgb

    if best_rgb is not None:
        np.savez_compressed(out_npz, rgb=best_rgb)
    return best_rgb
