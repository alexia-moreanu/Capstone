# CATfusion Immune Interpretability Suite (TCGA-LUAD)

Pure-JAX implementation of the three immune-interpretability analyses for CATfusion on TCGA-LUAD (`N = 386` total; `N = 371` complete-case in Analysis 3) for IL18106 Molecular Immunology / NS Capstone. Runs on Apple Silicon or Linux CPU with **no PyTorch dependency** (`JAX 0.12.1`, `Flax 0.12.12`).

## Package Layout

| Module | Purpose |
| --- | --- |
| [`data_fetch.py`](data_fetch.py) | Builds explicitly versioned compact LUAD-only caches (`luad_cohort_tensors.npz`, Xena STAR-TPM gene stats + 18 immune-baseline genes, NCI IDC `TCGA-SBU-TIL-Maps` + level-0 DICOM SM headers & H&E thumbnails). |
| [`checkpoints.py`](checkpoints.py) | Pure-NumPy PyTorch `.pth` ZIP reader, 1-to-1 PyTorch→Flax conversion for `CATfusion` and `TabAE`, compact JAX `.npz` cache, and numerical parity verification against reference OOF predictions (`TabAE max |diff| = 3.81e-6`; `CATfusion OOF r = 0.999999972`). |
| [`attention.py`](attention.py) | Extracts all 2 bidirectional cross-attention blocks (`img_img`, `gen_gen`, `img_gen`, `gen_img`) and 10 joint self-attention blocks in JAX; computes residual-graph Attention Rollout (Abnar & Zuidema, 2020) and an untrained random-init negative control. |
| [`gene_sets.py`](gene_sets.py) | Defines the 5 immune gene sets and 3 non-immune discriminating control sets from verified primary papers and official MSigDB JSON files, audits overlap with CATfusion's 10,240 RNA genes, and registers provenance. |
| [`analysis1_slides.py`](analysis1_slides.py) | **Analysis 1 (H1)**: Explicit level-0 DICOM `PixelSpacing` WSI→TIL coordinate transform with bounds assertions, within-slide paired top-decile vs. background TIL density test, negative controls (within-slide shuffle + untrained model), tissue-only & two-sided 5% trim checks, Saltz (2018) binary TIL sensitivity check, and visual overlay verification. |
| [`analysis2_genomics.py`](analysis2_genomics.py) | **Analysis 2 (H2)**: Part 2A native modality/RNA-window attention diagnostic + Part 2B end-to-end 2-point Gauss-Legendre JAX Integrated Gradients (Sundararajan et al., 2017; verified at `r = 0.99993` vs. 8-step IG) through frozen `TabAE -> CATfusion`, tested against 2,000 TCGA-LUAD expression-mean & variance-matched nulls (`KS p >= 0.946`) with BH-FDR and an untrained random-init IG control. |
| [`analysis3_divergence.py`](analysis3_divergence.py) | **Analysis 3 (H3)**: Identical 5-fold CV refit of `immune_baseline` Cox models on PFI (primary) and OS (sensitivity) with fold-strict z-scoring, paired bootstrap C-index comparisons, discordant extreme characterization, immune/stage subgroup test, and 3-patient multi-level tracing. |
| [`figures.py`](figures.py) | Colourblind-safe (Okabe-Ito), greyscale-legible Figures 1–3 exported as both vector (`.svg`, `.pdf`) and raster (`.png`, 300 dpi). |
| [`provenance.py`](provenance.py) | Machine-readable provenance registry (`provenance.json`, `provenance.tsv`, and Markdown) covering all 20 datasets, checkpoints, TIL maps, methods, thresholds, and gene sets. |
| [`build_notebook.py`](build_notebook.py) | Reproducibly generates [`notebooks/catfusion_immune_interpretability.ipynb`](../notebooks/catfusion_immune_interpretability.ipynb) with complete code and mechanistic narrative cells. |

## Key Verified Results (TCGA-LUAD)

- **Analysis 1 (H1 — Partially supported):** `386/386` exact slide matches (`100%` in bounds, max aspect-ratio error `0.0091`). Trained `[CLS]` rollout top-10 vs. background-90 TIL density `Δ = +0.0372` (`95% CI [+0.0293, +0.0450]`, `d_z = +0.47`, `p = 4.23e-20`, `72.5%` > 0) vs. shuffled null (`−0.0012`, `p = 0.493`) and untrained random-init (`−0.0683`, paired learned lift `+0.1055`, `p = 1.88e-47`). Survives tissue-only (`+0.0309`) and two-sided 5% trimming (`+0.0331`, `N = 346`), but reverses on Saltz et al. (2018) binary TIL (`−0.0043`, `N = 385`) and `Gen→Img` cross-attention (`−0.0470`).
- **Analysis 2 (H2 — Rejected):** Native 54-token attention is flat (`0.008554–0.008556` per token, `Img→Gen = 1/54 = 0.01852`). Pan-cancer CV filtering removes all 5 core MHC-I genes (`HLA-A/B/C`, `B2M`, `TAP1`) and `87%` of `HALLMARK_G2M_CHECKPOINT`. All 5 immune gene sets are null under matched-background IG (`q >= 0.428`); the only significant shift (Stromal/ECM depletion `0.75×`, `q = 0.008`) matches the untrained random-init control on the same frozen `TabAE` (`0.76×`, `q = 0.004`, `ρ = 0.613`).
- **Analysis 3 (H3 — Supported):** Identical 5-fold CV (`N = 371`): PFI tie (`0.601` vs. `0.608` for `Clinical + 5 immune`, `p = 0.848`, `ρ = 0.151`); on OS, `Clinical + 5 immune` (`0.640`, `p = 0.025`) and `Clinical + cDC1` (`0.648`, `p = 0.016`) outperform stage-blind CATfusion (`0.554`). The simple baseline suffices in immune-cold/low-TIL tumors (`WSI TIL Low`: `0.618` vs. `0.535`), whereas CATfusion adds significant PFI discrimination over `5 Immune Signatures Only` in immune-hot/TLS-high tumors (`TLS High`: `+0.124`, `p = 0.005`; `cDC1 Hot`: `+0.089`, `p = 0.046`).

## Local Setup (Apple Silicon / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-interpretability.txt
```

## Running the Suite & Notebook

1. **Run unit & invariant tests (22/22 passing):**
   ```bash
   python -m pytest -q tests/test_core.py tests/test_immune_interpretability.py
   ```
2. **Execute the orchestration notebook top-to-bottom on a clean kernel:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/catfusion_immune_interpretability.ipynb
   ```

## Caching & Explicit Invalidation

All downloaded raw files and compact LUAD intermediates live under `data/immune_interpretability/` (gitignored):

- `data/immune_interpretability/cache/luad_cohort_tensors.npz` (~162 MB): all 386 LUAD patients' exact 100-patch features/coords, TabAE omics tokens, and raw 10×1,024 RNA windows.
- `data/immune_interpretability/cache/jax_checkpoints/`: converted JAX `.npz` parameters for all 5 CATfusion folds and RNA-seq TabAE.
- `data/immune_interpretability/cache/til_maps/` & `til_slide_manifest.tsv`: exact slide-matched IDC TIL maps and level-0 WSI headers.
- `data/immune_interpretability/cache/luad_attention_cache.npz` & `luad_rna_ig_cache.npz`: cached trained and random-init attention and Integrated Gradients arrays.

When cached intermediates are present, re-running the entire notebook (all statistical tests, matched-background permutations, Cox CV refits, and Figures 1–3) completes in **~1–2 minutes** on Apple Silicon / Linux CPU.

Cache invalidation is **explicit** (never time-based): pass `force=True` to any `build_*` / `extract_*` / `compute_*` function or bump `CACHE_VERSION` in `immune_interpretability/data_fetch.py`.

## Outputs

Committed outputs live under [`results/immune_interpretability/`](../results/immune_interpretability/):

- `figures/fig1_slide_til_attention.{png,svg,pdf}`
- `figures/fig2_genomic_gene_enrichment.{png,svg,pdf}`
- `figures/fig3_model_divergence_patients.{png,svg,pdf}`
- `figures/fig4_il18106_concept_map.{png,pdf}` (integrated IL18106 Fall 2026 course concept map)
- `tables/` (19 TSV/JSON tables: conversion parity, alignment audit, summary stats, IG diagnostics & enrichment, matched-background balance, identical-fold C-index, discordant extremes, stratified gains, traced patients, and unified `patient_master_table.tsv`)
- `provenance.json` and `provenance.tsv` (20 cited entries)
- `IL18106_Final_CATfusion_Immune_Interpretability.pdf` (print-ready submission with Parts I–IV, Figures 1–4, and APA 7 references)
