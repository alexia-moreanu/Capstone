# Capstone: slide-only cancer survival prediction with a histology–genomic cross-attention model

Alexia Moreanu · Minerva University NS Capstone · Advisor: Prof. Jon Wilkins

This repository contains a pure-JAX reimplementation of **CATfusion** (Hu et al., *Briefings in
Bioinformatics* 2025, [doi:10.1093/bib/bbaf121](https://doi.org/10.1093/bib/bbaf121)), extensions for
keeping genomic training benefits when only a tissue slide is available at test time, and a full
TCGA-LUAD immune-biology interpretability audit comparing trained CATfusion checkpoints against an
interpretable 18-gene immune-signature Cox baseline.

| Component | Research Question / Scope | Entry Point & Outputs |
|---|---|---|
| **1. Core CATfusion JAX Replication & Extensions** (`catfusion/`, `scripts/`) | **SQ1–SQ4:** Replicate CATfusion in JAX, test fusion vs. unimodal baselines, recover performance under missing test-time genomics (modality dropout & distillation), and audit released code. | [`REPLICATION.md`](REPLICATION.md), [`scripts/05_run_experiments.py`](scripts/05_run_experiments.py), [`results/synthetic_smoke_test/report.md`](results/synthetic_smoke_test/report.md) |
| **2. Interpretable Immune Baseline** (`immune_baseline/`) | How well do 5 mechanistic immune signatures (18 genes: `cDC1`, `Cytolytic`, `TLS`, `MHC-I`, `Treg`) predict TCGA-LUAD survival (`N = 485`) after adjusting for age and stage? | [`immune_baseline/README.md`](immune_baseline/README.md), [`immune_baseline/luad_immune_baseline.ipynb`](immune_baseline/luad_immune_baseline.ipynb), [`immune_baseline/results/`](immune_baseline/results) |
| **3. Pure-JAX Immune Interpretability Audit** (`immune_interpretability/`) | Does trained pan-cancer CATfusion actually rely on tumor-immune biology on TCGA-LUAD slides (`H1`) and RNA genes (`H2`), and when does it add value over the simple immune Cox baseline (`H3`)? | [`immune_interpretability/README.md`](immune_interpretability/README.md), [`notebooks/catfusion_immune_interpretability.ipynb`](notebooks/catfusion_immune_interpretability.ipynb), [`results/immune_interpretability/`](results/immune_interpretability) |

> **Status (Dec 2026).**
> - **Core replication & extensions:** Full JAX/Flax pipeline implemented, unit-tested (`16` core tests), and verified end-to-end on a synthetic TCGA-shaped cohort ([`results/synthetic_smoke_test/report.md`](results/synthetic_smoke_test/report.md)). Eleven code-audit findings from reading the authors' PyTorch repo are documented in **[`REPLICATION.md`](REPLICATION.md)** — read that before interpreting any numbers.
> - **Real TCGA-LUAD immune baseline (`N = 485`):** Complete and committed under [`immune_baseline/`](immune_baseline/). Only `cDC1` independently predicts OS after age + stage adjustment (`HR = 0.83` per SD, `p = 0.018`; CV C-index `0.672 → 0.677`).
> - **Real TCGA-LUAD CATfusion interpretability audit (`N = 386` / `N = 371`):** Complete in pure JAX (`JAX 0.12.1` / `Flax 0.12.12`, zero PyTorch; `22/22` unit tests passing). Trained 5-fold pan-cancer checkpoints (`31` TCGA cancers, `7,111` patients, PFI, `CoxLoss2`) were converted 1-to-1 to Flax (`TabAE max |diff| = 3.81e-6`, `CATfusion OOF r = 0.999999972`) and evaluated strictly on held-out folds. Executed notebook, Figures 1–4, tables, provenance (`provenance.tsv` / `provenance.json`), and the print-ready write-up ([`IL18106_Final_CATfusion_Immune_Interpretability.pdf`](results/immune_interpretability/IL18106_Final_CATfusion_Immune_Interpretability.pdf)) are committed under [`results/immune_interpretability/`](results/immune_interpretability/).

## Key Findings: TCGA-LUAD Immune Interpretability Audit

| Hypothesis | Verdict | Key Verified Result (`results/immune_interpretability/tables/`) |
|---|---|---|
| **H1 (Slides vs. external TIL maps)** | **Partially supported** | Across `386/386` DICOM-aligned slides (`100%` in bounds vs. Abousamra et al. 2022 fractional TIL maps), top-10 attended patches hold more lymphocytes than the other 90 (`Δ = +0.0372`, `95% CI [+0.0293, +0.0450]`, `p = 4.23×10⁻²⁰`, `72.5%` > 0), reversing an untrained negative bias (`−0.0683`; learned lift `+0.1055`, `p = 1.88×10⁻⁴⁷`) vs. shuffled null (`−0.0012`). Survives tissue-only (`+0.0309`) and two-sided 5% trimming (`+0.0331`, `N = 346`), but flips negative on Saltz et al. (2018) binary TIL cores (`−0.0043`) and `Gen→Img` cross-attention (`−0.0470`). |
| **H2 (RNA tokens & gene-level IG)** | **Rejected** | Native 54-token attention is flat (`0.00855/token`, `Img→Gen = 1/54 = 0.01852`; heavy `wd = 0.7` + 1,024-gene `TabAE` windows). Pan-cancer CV filtering deletes all 5 core MHC-I genes (`HLA-A/B/C`, `B2M`, `TAP1`). End-to-end Integrated Gradients vs. 2,000 LUAD expression-matched nulls (`KS p ≥ 0.946`) finds all 5 immune gene sets null (`q ≥ 0.428`); the only significant shift (Stromal/ECM depletion `0.75×`, `q = 0.008`) appears identically in the untrained model on the same frozen `TabAE` (`0.76×`, `q = 0.004`, `ρ = 0.613`). |
| **H3 (CATfusion vs. 18-gene Cox baseline)** | **Supported** | On identical 5-fold splits (`N = 371`), CATfusion and `Clinical + 5 immune` tie on PFI (`0.601` vs. `0.608`, `p = 0.848`) with nearly orthogonal patient rankings (`ρ = 0.151`). On OS, stage-blind CATfusion drops to `0.554`, losing to `Clinical + 5 immune` (`0.640`, `p = 0.025`) and `Clinical + cDC1` (`0.648`, `p = 0.016`). The simple baseline suffices in immune-cold/low-TIL tumors (`WSI TIL Low`: `0.618` vs. `0.535`), whereas CATfusion significantly beats bulk immune genes alone in immune-hot/TLS-high tumors (`TLS High`: `+0.124`, `p = 0.005`; `cDC1 Hot`: `+0.089`, `p = 0.046`). |

## Repository layout

```
catfusion/                        Core library (JAX/Flax)
  config.py                       Paper hyper-parameters (from released code) + tiny CPU preset
  models/catfusion.py             CATfusion: bidirectional cross-attention (with attention sowing) +
                                  self-attention, Cox head, optional learned "missing genomics" token
  models/tabae.py                 TabAE masked autoencoder for omics + official sliding-window preprocessing
  models/baselines.py             AttMIL-WSI, AttMIL-Genomic, concat / Kronecker / low-rank fusion
  losses.py                       Cox partial likelihood (exact and released CoxLoss2), distillation loss
  metrics.py                      C-index, survival AUC, Kaplan-Meier, log-rank, paired bootstrap, gap recovered
  data/omics.py                   Official omics filters (CV ranking, expression filters, mutation counts)
  data/cohort.py                  Cohort loading, 100-mosaic sampling, patient-level folds
  train.py                        Training loop and repeated K-fold cross-validation (incl. extensions)
  tabae_train.py                  Self-supervised TabAE training and feature export
scripts/
  00_download_gdc.py              TCGA clinical (TCGA-CDR), omics and slide manifests from the GDC
  01_preprocess_omics.py          Raw files -> filtered, z-scored, windowed omics
  02_train_tabae.py               TabAE per omics type -> genomic tokens
  03_extract_wsi_features.py      Slides -> SISH mosaics -> CTransPath features (PyTorch; batch download + delete)
  04_build_cohort.py              Join PFI labels, slide features, genomic features
  05_run_experiments.py           replication / fusion / protocol / extension suites
  06_classical_baselines.py       Cox (clinical), random survival forest, Lasso-Cox
  07_evaluate.py                  Tables, bootstrap comparisons, gap recovered, KM and missingness figures
  make_synthetic.py               Synthetic cohort with known ground truth
  run_synthetic_smoke_test.sh     End-to-end synthetic smoke test
  run_tcga.sh                     Staged TCGA runner
immune_baseline/                  TCGA-LUAD 18-gene / 5-signature Cox baseline (N = 485; IL18106 Assignment 1)
  immune_signatures.py            Signature scoring, Cox models, CV C-index
  luad_immune_baseline.ipynb      Executed analysis notebook
  figures/ & results/             Baseline survival figures and TSV tables
immune_interpretability/          Pure-JAX CATfusion immune interpretability suite (N = 386 / 371 TCGA-LUAD)
  data_fetch.py                   Versioned LUAD caches (Xena STAR-TPM, NCI IDC TIL maps & DICOM headers)
  checkpoints.py                  Pure-NumPy .pth ZIP reader, 1-to-1 PyTorch->Flax conversion & parity check
  attention.py                    Multi-layer attention extraction, residual Attention Rollout & untrained control
  gene_sets.py                    5 curated immune sets + 3 non-immune controls (MSigDB / primary literature)
  analysis1_slides.py             H1: DICOM physical alignment, within-slide TIL tests, controls & Saltz check
  analysis2_genomics.py           H2: Native 54-token audit + end-to-end JAX Integrated Gradients vs. 2,000 nulls
  analysis3_divergence.py         H3: Identical-fold Cox refit, subgroup analysis & 3-patient tracing
  figures.py                      Okabe-Ito colourblind-safe Figures 1–3 (.png 300 dpi, .svg, .pdf)
  provenance.py                   Machine-readable provenance registry (provenance.json / provenance.tsv)
  build_notebook.py               Reproducible generator for notebooks/catfusion_immune_interpretability.ipynb
notebooks/
  catfusion_immune_interpretability.ipynb   Executed TCGA-LUAD interpretability notebook (zero warnings)
  run_tcga_colab.ipynb                      Colab notebook with Google Drive checkpointing
tests/
  test_core.py                    16 unit tests for core CATfusion, TabAE, Cox losses, and metrics
  test_immune_interpretability.py 6 unit & invariant tests for rollout, IG completeness, and fold splits
results/
  synthetic_smoke_test/           Synthetic end-to-end predictions, histories, figures, and report
  immune_interpretability/        Verified TCGA-LUAD tables, provenance, Figures 1–4, and final PDF write-up
```

## Install & tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                    # Core JAX training & evaluation
pip install -r requirements-interpretability.txt   # Pure-JAX immune interpretability suite (no PyTorch)
pip install -r requirements-slides.txt             # Only for step 3 (CTransPath slide feature extraction)

pytest -q tests/test_core.py tests/test_immune_interpretability.py   # 22 tests (16 core + 6 interpretability)
```

## Running the immune interpretability suite (TCGA-LUAD)

See [`immune_interpretability/README.md`](immune_interpretability/README.md) for cache layout and details. Once cached intermediates are present under `data/immune_interpretability/` (gitignored), executing the full notebook top-to-bottom reproduces all tables, statistics, and Figures 1–3 in ~1–2 minutes on CPU:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/catfusion_immune_interpretability.ipynb
```

## Quick check on synthetic data

```bash
./scripts/run_synthetic_smoke_test.sh     # CPU; writes results/synthetic_smoke_test/report.md
```

It uses a small model (hidden 64), 25 epochs, 1 repeat, and `lr = 3e-4` / `weight_decay = 1e-4`. At the paper's
weight decay of 0.7 the small model cannot move away from zero in that few epochs ([`REPLICATION.md`](REPLICATION.md), F7).
It took about 2.5 hours on a 2-core CPU. On synthetic data the expected ordering comes out
(fusion 0.698 > slide only 0.671 > genomics only 0.610; KM split `p < 1e-16`). See the
[report](results/synthetic_smoke_test/report.md).

## Running on TCGA-BRCA (from raw GDC data)

The GDC has to be reachable, so run this from your own Terminal or from Colab.

**Short version:** `scripts/run_tcga.sh` runs the steps below in stages:

```bash
./scripts/run_tcga.sh setup            # venv + packages + tests
./scripts/run_tcga.sh omics            # clinical + omics -> TabAE tokens (no slides)
./scripts/run_tcga.sh slides-pilot 20  # time 20 slides, prints an estimate for all of them
./scripts/run_tcga.sh slides           # all slides, downloaded 10 at a time and deleted after extraction
./scripts/run_tcga.sh cohort && ./scripts/run_tcga.sh train replication && ./scripts/run_tcga.sh report
```

On Colab, open [`notebooks/run_tcga_colab.ipynb`](notebooks/run_tcga_colab.ipynb). It keeps data and results
in Google Drive, so a dropped session resumes where it stopped.

**Long version** (paths are examples):

```bash
# 0. clinical + omics (a few GB) and the slide manifest
python scripts/00_download_gdc.py --project TCGA-BRCA --out data/raw/TCGA-BRCA \
    --kinds clinical rna_seq mirna_seq dnamethylationvariation copynumbervariation snp
python scripts/00_download_gdc.py --project TCGA-BRCA --out data/raw/TCGA-BRCA --kinds slides --manifest-only

# 1-2. omics -> TabAE tokens
python scripts/01_preprocess_omics.py --raw data/raw/TCGA-BRCA --out data/processed/TCGA-BRCA \
    --omics rna_seq mirna_seq copynumbervariation dnamethylationvariation snp
python scripts/02_train_tabae.py --windows data/processed/TCGA-BRCA/windows --cohort data/cohort/TCGA-BRCA \
    --omics rna_seq mirna_seq copynumbervariation dnamethylationvariation snp --preset paper

# 3. slides: download 10 at a time, extract, delete (pilot first with --limit 20 and time it)
#    CTransPath weights: ctranspath.pth from github.com/Xiyue-Wang/TransPath
python scripts/03_extract_wsi_features.py --manifest data/raw/TCGA-BRCA/manifest_slides.tsv \
    --out data/cohort/TCGA-BRCA/slides --weights checkpoints/ctranspath.pth --device mps --delete --limit 20

# 4. labels (PFI, as in the paper)
python scripts/04_build_cohort.py --cdr data/raw/TCGA-BRCA/TCGA-CDR-SupplementalTableS1.xlsx \
    --cohort data/cohort/TCGA-BRCA --projects TCGA-BRCA

# 5-7. experiments and report
python scripts/05_run_experiments.py --cohort data/cohort/TCGA-BRCA --out results/brca --suite replication \
    --preset paper --epochs 100 --repeats 5          # paper recipe: lr 1e-5, wd 0.7, official selection + Cox loss
python scripts/05_run_experiments.py --cohort data/cohort/TCGA-BRCA --out results/brca --suite fusion --preset paper
python scripts/05_run_experiments.py --cohort data/cohort/TCGA-BRCA --out results/brca --suite protocol --preset paper
python scripts/05_run_experiments.py --cohort data/cohort/TCGA-BRCA --out results/brca --suite extension --preset paper
python scripts/06_classical_baselines.py --cohort data/cohort/TCGA-BRCA --out results/brca
python scripts/07_evaluate.py --results results/brca --project TCGA-BRCA
```

**Compute.** The paper-size model has about 100M parameters, and each patient is about
140–154 tokens. Steps 0–2 and 4–7 need no slides. Step 3 is the expensive one; the PyTorch
extractor uses the Mac GPU with `--device mps`. For the repeated 5-fold runs at paper
scale, a GPU/TPU (Colab, TPU Research Cloud) is much faster than a laptop CPU. JAX runs
the same code there unchanged (`pip install "jax[cuda12]"` or `"jax[tpu]"`).

## Primary references

- Hu, Y., Li, X., Yi, Y., Huang, Y., Wang, G., & Wang, D. (2025). Deep learning-driven survival prediction in pan-cancer studies by integrating multimodal histology-genomic data. *Briefings in Bioinformatics*, *26*(2), bbaf121. https://doi.org/10.1093/bib/bbaf121 (Official PyTorch code: https://github.com/Wanglabsmu/CATfusion)
- Full 20-resource data, checkpoint, TIL map, method, and gene-set provenance registry: [`results/immune_interpretability/provenance.tsv`](results/immune_interpretability/provenance.tsv) / [`provenance.json`](results/immune_interpretability/provenance.json).
