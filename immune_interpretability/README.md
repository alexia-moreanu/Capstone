# CATfusion Immune Interpretability Suite (TCGA-LUAD)

Pure-JAX implementation of the three immune-interpretability analyses for CATfusion on TCGA-LUAD (IL18106 Molecular Immunology / Capstone). Runs locally on Apple Silicon (e.g., MacBook Air M5) or Linux CPU with **no PyTorch dependency**.

## Package Layout

| Module | Purpose |
| --- | --- |
| `data_fetch.py` | Builds explicitly versioned compact LUAD-only caches (`luad_cohort_tensors.npz`, Xena STAR-TPM gene stats + 18 immune-baseline genes, IDC `TCGA-SBU-TIL-Maps` + level-0 DICOM SM headers & H&E thumbnails). |
| `checkpoints.py` | Pure-NumPy PyTorch `.pth` ZIP reader, 1-to-1 PyTorch→Flax conversion for `CATfusion` and `TabAE`, compact JAX `.npz` cache, and numerical parity verification against reference OOF predictions. |
| `attention.py` | Extracts all 2 bidirectional cross-attention blocks (`img_img`, `gen_gen`, `img_gen`, `gen_img`) and 10 joint self-attention blocks in JAX; computes residual-graph Attention Rollout (Abnar & Zuidema, 2020) and an untrained random-init negative control. |
| `gene_sets.py` | Defines the 5 immune gene sets and 3 non-immune discriminating control sets from verified primary papers and official MSigDB JSON files, audits overlap with CATfusion's 10,240 RNA genes, and registers provenance. |
| `analysis1_slides.py` | **Analysis 1 (H1)**: Explicit level-0 WSI→TIL coordinate transform with bounds assertions, within-slide paired top-decile vs. background TIL density test, both negative controls (within-slide shuffle + untrained model), Saltz 2018 sensitivity check, and visual overlay preparation. |
| `analysis2_genomics.py` | **Analysis 2 (H2)**: Part 2A native modality/RNA-window attention diagnostic + Part 2B end-to-end JAX Integrated Gradients (Sundararajan et al., 2017) through frozen `TabAE -> CATfusion`, tested against TCGA-LUAD expression-mean & variance-matched nulls with KS balance verification and BH-FDR. |
| `analysis3_divergence.py` | **Analysis 3 (H3)**: Identical 5-fold CV refit of `immune_baseline` Cox models on PFI (primary) and OS (sensitivity) with fold-strict z-scoring, paired bootstrap C-index comparisons, discordant extreme characterization, immune/stage subgroup test, and 3-level tracing of 3 example patients. |
| `figures.py` | Colourblind-safe (Okabe-Ito), greyscale-legible Figures 1–3 exported as both vector (`.svg`, `.pdf`) and raster (`.png`, 300 dpi). |
| `provenance.py` | Machine-readable provenance registry (`provenance.json`, `provenance.tsv`, and Markdown). |

## Local Setup (MacBook Air M5 / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-interpretability.txt
```

## Running the Suite & Notebook

1. **Run unit & invariant tests**:
   ```bash
   python -m pytest -q tests/test_core.py tests/test_immune_interpretability.py
   ```
2. **Execute the orchestration notebook top-to-bottom on a clean kernel**:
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

Generated outputs are written to `results/immune_interpretability/`:
- `figures/fig1_slide_til_attention.{png,svg,pdf}`
- `figures/fig2_genomic_gene_enrichment.{png,svg,pdf}`
- `figures/fig3_model_divergence_patients.{png,svg,pdf}`
- `tables/` (all summary tables, alignment audit, matching balance, patient master table)
- `provenance.json` and `provenance.tsv`
