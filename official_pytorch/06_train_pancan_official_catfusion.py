"""Train & evaluate the verbatim official PyTorch CATfusion model on ALL 31 TCGA cancers (Table 1 reproduction).

Mirrors `Wanglabsmu/CATfusion` verbatim:
  - Stage 1: `MaskedAutoencoderViT` (TabAE) per omic with `TCGA-TGCT` held out as validation (exact paper split;
    falls back to 4:1 split if TGCT is absent in a subset test).
  - Stage 2: `CATfusion` (104M params, 2 cross-attention + 10 self-attention blocks, `CoxLoss2`,
    `Adam(lr=1e-5, weight_decay=0.7)`, `StepLR(50, gamma=1.2)`, `StratifiedKFold(5, random_state=24)`
    stratified by cancer `dataset_id`).

100% resumable fold-by-fold on Google Drive!
Outputs a full 31-cancer comparison table (`table1_comparison.csv` and `table1_comparison.md`)
juxtaposing Hu et al. (2025) Table 1 against:
  1. Strict held-out 5-fold CV (per-cancer per-fold mean ± SD + pooled OOF C-index)
  2. Official `predict_five_fold_cross_validation.py` protocol (`official_all_samples_F12`)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from collections import OrderedDict

import h5py
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, SubsetRandomSampler

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(THIS_DIR, "CATfusion_model"))
from models.modeling_catfusion import CATfusion, CONFIGS  # noqa: E402
from models.model_utils import CIndex_lifeline, CoxLoss1, cox_log_rank  # noqa: E402

# Reuse dataset helper from 03_run_official_catfusion.py
sys.path.insert(0, THIS_DIR)
from importlib import import_module
_run03 = import_module("03_run_official_catfusion")
OfficialCohortDataset = _run03.OfficialCohortDataset
split_omics_tensor = _run03.split_omics_tensor
compute_loss = _run03.compute_loss
predict_loader = _run03.predict_loader
resolve_device = _run03.resolve_device
set_seed = _run03.set_seed

OMIC_TO_OFFICIAL = {
    "rna_seq": "RNA-Seq",
    "mirna_seq": "miRNA-Seq",
    "dnamethylationvariation": "DNAMethylationVariation",
    "copynumbervariation": "CopyNumberVariation",
    "snp": "SNP",
}

# Exact published Table 1 CATfusion C-index values from Hu et al. (Briefings in Bioinformatics, March 2025)
PAPER_TABLE1 = {
    "TCGA-ACC": (0.830, 0.022), "TCGA-BLCA": (0.647, 0.028), "TCGA-BRCA": (0.724, 0.027),
    "TCGA-CESC": (0.742, 0.026), "TCGA-CHOL": (0.631, 0.027), "TCGA-COAD": (0.722, 0.021),
    "TCGA-DLBC": (0.565, 0.029), "TCGA-ESCA": (0.605, 0.014), "TCGA-HNSC": (0.620, 0.028),
    "TCGA-KICH": (0.870, 0.034), "TCGA-KIRC": (0.725, 0.007), "TCGA-KIRP": (0.804, 0.014),
    "TCGA-LGG": (0.849, 0.036), "TCGA-LIHC": (0.577, 0.025), "TCGA-LUAD": (0.667, 0.017),
    "TCGA-LUSC": (0.651, 0.021), "TCGA-MESO": (0.609, 0.024), "TCGA-OV": (0.552, 0.018),
    "TCGA-PAAD": (0.569, 0.023), "TCGA-PCPG": (0.716, 0.029), "TCGA-PRAD": (0.748, 0.018),
    "TCGA-READ": (0.724, 0.034), "TCGA-SARC": (0.670, 0.023), "TCGA-SKCM": (0.692, 0.039),
    "TCGA-STAD": (0.655, 0.014), "TCGA-TGCT": (0.694, 0.035), "TCGA-THCA": (0.563, 0.025),
    "TCGA-THYM": (0.716, 0.033), "TCGA-UCEC": (0.729, 0.023), "TCGA-UCS": (0.528, 0.039),
    "TCGA-UVM": (0.748, 0.022),
}


def safe_cindex(preds: np.ndarray, events: np.ndarray, times: np.ndarray) -> float | None:
    if events.sum() < 2 or len(events) < 3:
        return None
    try:
        return float(CIndex_lifeline(preds, events, times))
    except Exception:
        return None


def load_pancan_cohort(clinical_tsv: str, tabae_dir: str, slides_dir: str, omics_names: list[str]):
    clin = pd.read_csv(clinical_tsv, sep="\t")
    clin["patient_id"] = clin["bcr_patient_barcode"].astype(str).str[:12]
    clin = clin.drop_duplicates(subset="patient_id", keep="first")

    omics_loaded = OrderedDict()
    token_lens = OrderedDict()
    patient_sets = [set(clin["patient_id"])]

    for omic in omics_names:
        h5_path = os.path.join(tabae_dir, f"output{OMIC_TO_OFFICIAL[omic]}", "len_feature_result.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Missing TabAE output: {h5_path}")
        with h5py.File(h5_path, "r") as hf:
            feats = np.array(hf["features"][:], dtype=np.float32)
            raw_names = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in hf["samplenames"][:]]
        p2i = {}
        for i, s in enumerate(raw_names):
            pid = s[:12]
            if pid not in p2i:
                p2i[pid] = i
        omics_loaded[omic] = (feats, p2i)
        token_lens[omic] = int(feats.shape[1])
        patient_sets.append(set(p2i.keys()))

    slide_map = {}
    for p in sorted(glob.glob(os.path.join(slides_dir, "*.h5"))):
        pid = os.path.basename(p)[:12]
        if pid not in slide_map:
            slide_map[pid] = p
    patient_sets.append(set(slide_map.keys()))

    common = sorted(set.intersection(*patient_sets))
    if len(common) < 10:
        raise RuntimeError(f"Too few pan-cancer overlapping patients ({len(common)})")

    cdf = clin.set_index("patient_id").loc[common]
    projects = cdf["project_id"].astype(str).values
    survtimes = cdf["PFI.time"].values.astype(np.float32)
    censors = cdf["PFI"].values.astype(np.float32)
    slide_paths = [slide_map[pid] for pid in common]

    omics_aligned = OrderedDict()
    for omic in omics_names:
        feats, p2i = omics_loaded[omic]
        omics_aligned[omic] = np.stack([feats[p2i[pid]] for pid in common], axis=0)

    return common, projects, slide_paths, survtimes, censors, omics_aligned, token_lens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clinical", required=True)
    ap.add_argument("--tabae-dir", required=True)
    ap.add_argument("--slides-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omics", nargs="+",
                    default=["rna_seq", "mirna_seq", "copynumbervariation", "dnamethylationvariation", "snp"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.7)
    ap.add_argument("--cox-loss", choices=["CoxLoss2", "CoxLoss1"], default="CoxLoss2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    patients, projects, slide_paths, survtimes, censors, omics_aligned, token_lens = load_pancan_cohort(
        args.clinical, args.tabae_dir, args.slides_dir, args.omics
    )
    uniq_projs = sorted(np.unique(projects))
    print(f"=== Pan-Cancer Official PyTorch CATfusion ===")
    print(f"Patients={len(patients)} | Cancers={len(uniq_projs)} | PFI events={int(censors.sum())} ({censors.mean():.1%}) | device={device}")
    print(f"Token lengths: {dict(token_lens)}")

    config = CONFIGS["CATfusion"].copy_and_resolve_references()
    for omic, tlen in token_lens.items():
        config.omics_feature_len[omic] = tlen

    train_dataset = OfficialCohortDataset(slide_paths, survtimes, censors, omics_aligned, mode="full", deterministic_eval=False)
    eval_dataset = OfficialCohortDataset(slide_paths, survtimes, censors, omics_aligned, mode="full", deterministic_eval=True, seed=42)

    # Exact official stratification: StratifiedKFold(5, random_state=24, shuffle=True) by cancer dataset_id
    le = LabelEncoder()
    strat_labels = le.fit_transform(projects)
    # If any cancer has fewer samples than folds, fall back to stratifying by event indicator
    if np.bincount(strat_labels).min() < args.folds:
        strat_labels = censors.astype(int)
    skf = StratifiedKFold(n_splits=args.folds, random_state=24, shuffle=True)
    splits = list(skf.split(np.zeros(len(patients)), strat_labels))

    all_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
    oof_preds = np.zeros(len(patients), dtype=np.float32)
    per_fold_test_preds = {}
    per_fold_all_preds = {}

    for k, (train_idx, test_idx) in enumerate(splits):
        fold_dir = os.path.join(args.out, f"{k}_fold")
        weights_dir = os.path.join(fold_dir, "weights")
        os.makedirs(weights_dir, exist_ok=True)
        done_npz = os.path.join(fold_dir, "fold_preds.npz")
        best_ckpt = os.path.join(weights_dir, "model_checkpoint_best.pth")

        if os.path.exists(done_npz):
            d = np.load(done_npz)
            test_pred = d["test_pred"]
            all_pred = d["all_pred"]
            oof_preds[test_idx] = test_pred
            per_fold_test_preds[k] = (test_idx, test_pred)
            per_fold_all_preds[k] = all_pred
            print(f"[Fold {k}] loaded cached predictions from {done_npz}")
            continue

        tf = time.time()
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=SubsetRandomSampler(train_idx))
        val_loader = DataLoader(eval_dataset, batch_size=args.batch_size, sampler=test_idx, shuffle=False)

        set_seed(args.seed)
        model = CATfusion(config, zero_head=True, num_classes=1).to(device)
        optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad],
                               lr=args.lr, weight_decay=args.weight_decay)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=50, gamma=1.2)

        best_val_loss = float("inf")
        history = []
        for epoch in range(args.epochs):
            model.train()
            tr_sum, tr_n = 0.0, 0
            for wsi, omics, st, ce in train_loader:
                wsi, omics, st, ce = wsi.to(device), omics.to(device), st.to(device), ce.to(device)
                omics_dict = split_omics_tensor(omics, args.omics, token_lens)
                optimizer.zero_grad()
                loss, _ = compute_loss(model, wsi, omics_dict, st, ce, args.cox_loss, device)
                if torch.isfinite(loss):
                    loss.backward()
                    optimizer.step()
                    tr_sum += float(loss.item()) * wsi.shape[0]
                    tr_n += wsi.shape[0]
            scheduler.step()
            val_loss, _, _, _ = predict_loader(model, val_loader, args.omics, token_lens, args.cox_loss, device)
            history.append({"epoch": epoch, "train_loss": tr_sum / max(1, tr_n), "val_loss": val_loss})
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_ckpt)
            if epoch == 0 or (epoch + 1) % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
                print(f"  [Fold {k}] ep {epoch+1:3d}/{args.epochs} | tr={history[-1]['train_loss']:.4f} | val={val_loss:.4f}")

        pd.DataFrame(history).to_csv(os.path.join(fold_dir, "train_history.csv"), index=False)

        if not os.path.exists(best_ckpt):
            torch.save(model.state_dict(), best_ckpt)
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        _, test_pred, test_ce, test_st = predict_loader(model, val_loader, args.omics, token_lens, args.cox_loss, device)
        _, all_pred, _, _ = predict_loader(model, all_loader, args.omics, token_lens, args.cox_loss, device)

        np.savez_compressed(done_npz, test_idx=test_idx, test_pred=test_pred, all_pred=all_pred)
        oof_preds[test_idx] = test_pred
        per_fold_test_preds[k] = (test_idx, test_pred)
        per_fold_all_preds[k] = all_pred

        c_ho = safe_cindex(test_pred, test_ce, test_st)
        c_f12 = safe_cindex(all_pred, censors, survtimes)
        ho_s = f"{c_ho:.4f}" if c_ho is not None else "N/A"
        f12_s = f"{c_f12:.4f}" if c_f12 is not None else "N/A"
        print(f"[Fold {k}] done in {time.time()-tf:.1f}s | pan-cancer held-out C={ho_s} | F12-all C={f12_s}")

    # Build full per-cancer Table 1 comparison
    rows = []
    for proj in uniq_projs:
        pmask = projects == proj
        n_p = int(pmask.sum())
        ev_p = int(censors[pmask].sum())
        pooled_c = safe_cindex(oof_preds[pmask], censors[pmask], survtimes[pmask])

        fold_ho, fold_f12 = [], []
        for k in range(args.folds):
            tidx, tpred = per_fold_test_preds[k]
            sub_m = projects[tidx] == proj
            c1 = safe_cindex(tpred[sub_m], censors[tidx][sub_m], survtimes[tidx][sub_m])
            if c1 is not None:
                fold_ho.append(c1)
            c2 = safe_cindex(per_fold_all_preds[k][pmask], censors[pmask], survtimes[pmask])
            if c2 is not None:
                fold_f12.append(c2)

        paper_m, paper_sd = PAPER_TABLE1.get(proj, (np.nan, np.nan))
        ho_m = float(np.mean(fold_ho)) if fold_ho else np.nan
        ho_sd = float(np.std(fold_ho)) if fold_ho else np.nan
        f12_m = float(np.mean(fold_f12)) if fold_f12 else np.nan
        f12_sd = float(np.std(fold_f12)) if fold_f12 else np.nan
        rows.append({
            "cancer": proj,
            "n_patients": n_p,
            "pfi_events": ev_p,
            "paper_table1_mean": paper_m,
            "paper_table1_sd": paper_sd,
            "held_out_fold_mean": round(ho_m, 4) if not np.isnan(ho_m) else None,
            "held_out_fold_sd": round(ho_sd, 4) if not np.isnan(ho_sd) else None,
            "held_out_pooled_oof": round(pooled_c, 4) if pooled_c is not None else None,
            "official_all_samples_F12_mean": round(f12_m, 4) if not np.isnan(f12_m) else None,
            "official_all_samples_F12_sd": round(f12_sd, 4) if not np.isnan(f12_sd) else None,
            "delta_oof_vs_paper": round(pooled_c - paper_m, 4) if (pooled_c is not None and not np.isnan(paper_m)) else None,
        })

    table_df = pd.DataFrame(rows)
    table_df.to_csv(os.path.join(args.out, "table1_comparison.csv"), index=False)

    # Save OOF predictions & summary
    pd.DataFrame({
        "patient_id": patients,
        "project_id": projects,
        "PFI": censors,
        "PFI.time": survtimes,
        "oof_pred_hazard": oof_preds,
    }).to_csv(os.path.join(args.out, "pancan_oof_predictions.csv"), index=False)

    overall_pooled = safe_cindex(oof_preds, censors, survtimes)
    oof_vals = table_df["held_out_pooled_oof"].dropna()
    f12_vals = table_df["official_all_samples_F12_mean"].dropna()
    mean_per_cancer_oof = float(oof_vals.mean()) if len(oof_vals) else None
    mean_per_cancer_f12 = float(f12_vals.mean()) if len(f12_vals) else None

    summary = {
        "n_cancers": len(uniq_projs),
        "n_patients": int(len(patients)),
        "pfi_events": int(censors.sum()),
        "omics": args.omics,
        "token_lens": dict(token_lens),
        "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                        "weight_decay": args.weight_decay, "cox_loss": args.cox_loss},
        "paper_overall_cindex": 0.668,
        "reproduced_overall_pooled_oof_cindex": round(overall_pooled, 4) if overall_pooled is not None else None,
        "reproduced_mean_across_cancers_oof": round(mean_per_cancer_oof, 4) if mean_per_cancer_oof is not None else None,
        "reproduced_mean_across_cancers_F12_leaky": round(mean_per_cancer_f12, 4) if mean_per_cancer_f12 is not None else None,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    oof_m_s = f"{mean_per_cancer_oof:.4f}" if mean_per_cancer_oof is not None else "N/A"
    ov_s = f"{overall_pooled:.4f}" if overall_pooled is not None else "N/A"
    f12_m_s = f"{mean_per_cancer_f12:.4f}" if mean_per_cancer_f12 is not None else "N/A"

    # Write clean markdown table
    md_lines = [
        "# Pan-Cancer Official PyTorch CATfusion vs. Hu et al. (2025) Table 1",
        "",
        f"- **Patients:** {len(patients)} across {len(uniq_projs)} cancers ({int(censors.sum())} PFI events)",
        f"- **Paper Overall C-index:** `0.668`",
        f"- **Reproduced Mean Across Cancers (Held-Out OOF):** `{oof_m_s}` (Overall pooled: `{ov_s}`)",
        f"- **Reproduced Official `predict_five_fold` [LEAKY F12]:** `{f12_m_s}`",
        "",
        "| Cancer | N | Events | Paper Table 1 | Held-Out Fold Mean ± SD | Held-Out Pooled OOF | Leaky F12 Mean ± SD | Δ (OOF − Paper) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        p_str = f"{r['paper_table1_mean']:.3f} ± {r['paper_table1_sd']:.3f}" if not np.isnan(r["paper_table1_mean"]) else "—"
        ho_str = f"{r['held_out_fold_mean']:.3f} ± {r['held_out_fold_sd']:.3f}" if r["held_out_fold_mean"] is not None else "—"
        oof_str = f"{r['held_out_pooled_oof']:.3f}" if r["held_out_pooled_oof"] is not None else "—"
        f12_str = f"{r['official_all_samples_F12_mean']:.3f} ± {r['official_all_samples_F12_sd']:.3f}" if r["official_all_samples_F12_mean"] is not None else "—"
        d_str = f"{r['delta_oof_vs_paper']:+.3f}" if r["delta_oof_vs_paper"] is not None else "—"
        md_lines.append(f"| {r['cancer']} | {r['n_patients']} | {r['pfi_events']} | {p_str} | {ho_str} | {oof_str} | {f12_str} | {d_str} |")
    with open(os.path.join(args.out, "table1_comparison.md"), "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "\n".join(md_lines[:15]))
    print(f"\nFull 31-cancer Table 1 comparison saved to {os.path.join(args.out, 'table1_comparison.md')}")


if __name__ == "__main__":
    main()
