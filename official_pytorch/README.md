# Official PyTorch CATfusion Pipeline (`Wanglabsmu/CATfusion`)

This directory contains the verbatim PyTorch model code from [Wanglabsmu/CATfusion](https://github.com/Wanglabsmu/CATfusion) (`TabAE_model/` and `CATfusion_model/`), paired with clean, parameterized CLI runners so you can reproduce the paper's exact PyTorch pipeline on real TCGA data without hardcoded `/home/huyongfei/...` paths.

## Minimal Modifications to Upstream Code

1. **`CATfusion_model/models/modeling_CATfusion.py`**: 1-line Linux case-sensitivity shim (`from models.modeling_catfusion import *`) so upstream imports work on case-sensitive filesystems without editing original model files.
2. **All model equations, layers, `CoxLoss2`, `MaskedAutoencoderViT`, and `CATfusion` forward passes are untouched.**

## Additional Forensic Finding (`F12`, extending `REPLICATION.md`)

While auditing `CATfusion_model/predict_five_fold_cross_validation.py` (lines 149–299) and `statistic_cindex_auc.py`:
- **`val_loader` wraps the entire dataset (`mydataset`, 100% of samples)**, not the held-out fold `k`.
- Each fold's checkpoint (`0_fold` through `4_fold`) is therefore evaluated on **all samples (80% training + 20% held-out)**, and `statistic_cindex_auc.py` averages those five inflated C-indices.
- Additionally, `models/model_utils.py:81` (`CIndex`) checks `elif hazards[j] < hazards[i]:` twice instead of `==` for tied risk scores (though `CIndex_lifeline` uses `lifelines.utils.concordance_index`).

To keep our reproduction completely transparent, `03_run_official_catfusion.py` reports **both**:
1. **Strict held-out 5-fold CV** (per-fold mean ± std and pooled out-of-fold C-index + KM log-rank p-value), and
2. **`official_all_samples_F12`** (the exact leaky evaluation from `predict_five_fold_cross_validation.py`) so you can directly measure the leakage gap.

## End-to-End Steps (TCGA-BRCA)

```bash
# 0. Download Broad Firehose 5-omics archives (~2 min) + TCGA-CDR clinical + GDC slide manifest
python official_pytorch/00_download_firehose_and_clinical.py --project TCGA-BRCA --out data/raw/TCGA-BRCA

# 1. Preprocess all 5 omics into official TabAE windows & pickles
python official_pytorch/01_prepare_official_omics.py --project TCGA-BRCA --raw data/raw/TCGA-BRCA --out data/official_pytorch/TCGA-BRCA

# 2. Train official PyTorch TabAE (MaskedAutoencoderViT) on all 5 omics
python official_pytorch/02_train_official_tabae.py --windows data/official_pytorch/TCGA-BRCA/windows --out data/official_pytorch/TCGA-BRCA/tabae --epochs 50

# 3. Extract CTransPath slide features (streaming batch download + delete; see scripts/03_extract_wsi_features.py)
python scripts/03_extract_wsi_features.py --manifest data/raw/TCGA-BRCA/manifest_slides.tsv --out data/official_pytorch/TCGA-BRCA/slides --weights checkpoints/ctranspath.pth --delete --batch 10

# 4. Run official PyTorch CATfusion 5-fold CV (use --mode omics_only to test before slides finish, or --mode full with slides)
python official_pytorch/03_run_official_catfusion.py --project TCGA-BRCA --clinical data/official_pytorch/TCGA-BRCA/clinical_pfi.tsv --tabae-dir data/official_pytorch/TCGA-BRCA/tabae --slides-dir data/official_pytorch/TCGA-BRCA/slides --out results/official_pytorch/brca_full --mode full --epochs 100
```

For single-cancer Google Colab Free (T4 GPU + 200 GB Drive), open [`notebooks/run_official_pytorch_colab.ipynb`](../notebooks/run_official_pytorch_colab.ipynb).

## Full 31-Cancer Pan-Cancer Pipeline (Table 1 Reproduction)

To reproduce **all 31 TCGA cancers** with **all 5 omics** (`mRNA`, `miRNA`, `CNV`, `DNA Methylation 450K`, `SNP`) and **CTransPath WSI embeddings** without downloading 13.2 TB of raw `.svs` slides:

```bash
# 1. Stream all 5 PanCanAtlas/Xena omics (41.5 GB 450K streamed in C-chunks via min-heap) + IUCompPath/TRACE ctranspath/5x slides
python official_pytorch/05_build_pancan_trace_and_gdc.py \
  --out data/pancan_31 --cache /tmp/raw_pancan --projects all --mag 5x

# 2. Train official PyTorch TabAE on all 5 omics (holding out TCGA-TGCT as validation per Hu et al., 2025)
python official_pytorch/02_train_official_tabae.py \
  --windows data/pancan_31/windows --out data/pancan_31/tabae --val-project TCGA-TGCT --epochs 50

# 3. Train & evaluate official PyTorch CATfusion across all 31 cancers (resumable fold-by-fold; outputs table1_comparison.md)
python official_pytorch/06_train_pancan_official_catfusion.py \
  --clinical data/pancan_31/clinical_pfi.tsv --tabae-dir data/pancan_31/tabae --slides-dir data/pancan_31/slides \
  --out results/official_pytorch/pancan_31_coxloss2 --epochs 50 --lr 1e-5 --weight-decay 0.7 --cox-loss CoxLoss2
```

For Google Colab Free (T4 GPU + 200 GB Drive), open [`notebooks/run_pancan_31cancers_colab.ipynb`](../notebooks/run_pancan_31cancers_colab.ipynb).

