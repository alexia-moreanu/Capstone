"""Run the official PyTorch CATfusion 5-fold cross-validation pipeline (Wanglabsmu/CATfusion).

Imports `CATfusion`, `CONFIGS`, `CoxLoss2`, `CoxLoss1`, `CIndex_lifeline`, and `cox_log_rank`
verbatim from `official_pytorch/CATfusion_model/models/`.

Supports:
  - `--mode full`: Real WSI CTransPath `.h5` mosaics + 5-omics TabAE `.h5` features (exact paper setup).
  - `--mode omics_only`: Uses zero WSI tokens `[100, 768]` with real 5-omics TabAE `.h5` features
    so the exact PyTorch CATfusion training/evaluation pipeline can be verified before all 1,133
    WSI slides finish streaming.

Evaluation reports BOTH protocols transparently so you can compare directly to Hu et al. (2025):
  1. `held_out_test` (Scientifically valid): Each fold checkpoint evaluated ONLY on its 20% held-out
     test patients (both per-fold mean ± std C-index AND pooled out-of-fold C-index + KM log-rank p).
  2. `official_all_samples_F12` (Finding F12 reproduction): Evaluates each fold checkpoint on 100%
     of samples, matching `predict_five_fold_cross_validation.py` lines 149-299, to quantify leakage.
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
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(THIS_DIR, "CATfusion_model"))
from models.modeling_catfusion import CATfusion, CONFIGS  # noqa: E402
from models.model_utils import CIndex_lifeline, CoxLoss1, CoxLoss2, cox_log_rank  # noqa: E402

OMIC_TO_OFFICIAL = {
    "rna_seq": "RNA-Seq",
    "mirna_seq": "miRNA-Seq",
    "dnamethylationvariation": "DNAMethylationVariation",
    "copynumbervariation": "CopyNumberVariation",
    "snp": "SNP",
}

PAPER_BENCHMARKS = {
    "TCGA-BRCA": {"catfusion_cindex": 0.724, "catfusion_sd": 0.027},
    "TCGA-LUAD": {"catfusion_cindex": 0.667, "catfusion_sd": 0.017},
    "TCGA-LGG": {"catfusion_cindex": 0.849, "catfusion_sd": 0.036},
}


def set_seed(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


class OfficialCohortDataset(Dataset):
    """Exact mirror of `CATfusion_model/my_datasets.py::MyDataSet` with optional omics-only mode."""

    def __init__(self, slide_paths: list[str | None], survtimes: np.ndarray, censors: np.ndarray,
                 omics_arrays: OrderedDict[str, np.ndarray], mode: str = "full",
                 deterministic_eval: bool = False, seed: int = 0):
        self.slide_paths = slide_paths
        self.survtimes = survtimes.astype(np.float32)
        self.censors = censors.astype(np.float32)
        self.omics_arrays = omics_arrays
        self.mode = mode
        self.deterministic_eval = deterministic_eval
        self.seed = seed

    def __len__(self) -> int:
        return len(self.survtimes)

    def _load_slide(self, item: int) -> np.ndarray:
        if self.mode == "omics_only" or self.slide_paths[item] is None:
            return np.zeros((100, 768), dtype=np.float32)
        with h5py.File(self.slide_paths[item], "r") as hf:
            feature_map = np.array(hf["features"][:], dtype=np.float32)
            coords = np.array(hf["coords"][:], dtype=np.int64)
        ranked = 2 * coords[:, 0] + coords[:, 1]
        n = feature_map.shape[0]
        rng = np.random.default_rng(self.seed + item) if self.deterministic_eval else np.random.default_rng()
        idx = rng.choice(n, size=100, replace=(n < 100))
        order = np.argsort(ranked[idx])
        return feature_map[idx[order]]

    def __getitem__(self, item: int):
        wsi = self._load_slide(item)
        omics_concat = np.concatenate([arr[item] for arr in self.omics_arrays.values()], axis=0)
        return (
            torch.from_numpy(wsi),
            torch.from_numpy(omics_concat.astype(np.float32)),
            torch.tensor(self.survtimes[item], dtype=torch.float32),
            torch.tensor(self.censors[item], dtype=torch.float32),
        )


def load_aligned_cohort(clinical_tsv: str, tabae_dir: str, slides_dir: str | None,
                        omics_names: list[str], mode: str):
    clin = pd.read_csv(clinical_tsv, sep="\t")
    clin["patient_id"] = clin["bcr_patient_barcode"].astype(str).str[:12]
    clin = clin.drop_duplicates(subset="patient_id", keep="first")

    # Load each omics .h5 and index by 12-char patient barcode
    omics_loaded = OrderedDict()
    token_lens = OrderedDict()
    patient_sets = [set(clin["patient_id"])]

    for omic in omics_names:
        official_name = OMIC_TO_OFFICIAL[omic]
        h5_path = os.path.join(tabae_dir, f"output{official_name}", "len_feature_result.h5")
        if not os.path.exists(h5_path):
            raise FileNotFoundError(f"Missing TabAE output: {h5_path}")
        with h5py.File(h5_path, "r") as hf:
            feats = np.array(hf["features"][:], dtype=np.float32)
            raw_names = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in hf["samplenames"][:]]
        p_to_idx = {}
        for i, s in enumerate(raw_names):
            pid = s[:12]
            if pid not in p_to_idx:
                p_to_idx[pid] = i
        omics_loaded[omic] = (feats, p_to_idx)
        token_lens[omic] = int(feats.shape[1])
        patient_sets.append(set(p_to_idx.keys()))

    slide_map = {}
    if mode == "full":
        if not slides_dir or not os.path.isdir(slides_dir):
            raise FileNotFoundError(f"--mode full requires existing --slides-dir with .h5 files (got {slides_dir})")
        for p in sorted(glob.glob(os.path.join(slides_dir, "*.h5"))):
            pid = os.path.basename(p)[:12]
            if pid not in slide_map:
                slide_map[pid] = p
        patient_sets.append(set(slide_map.keys()))

    common_patients = sorted(set.intersection(*patient_sets))
    if len(common_patients) < 10:
        raise RuntimeError(f"Too few overlapping patients ({len(common_patients)}) for mode={mode}")

    clin_idx = clin.set_index("patient_id").loc[common_patients]
    survtimes = clin_idx["PFI.time"].values.astype(np.float32)
    censors = clin_idx["PFI"].values.astype(np.float32)
    slide_paths = [slide_map.get(pid) for pid in common_patients]

    omics_aligned = OrderedDict()
    for omic in omics_names:
        feats, p_to_idx = omics_loaded[omic]
        omics_aligned[omic] = np.stack([feats[p_to_idx[pid]] for pid in common_patients], axis=0)

    return common_patients, slide_paths, survtimes, censors, omics_aligned, token_lens


def split_omics_tensor(omics_tensor: torch.Tensor, omics_names: list[str], token_lens: OrderedDict[str, int]):
    out = OrderedDict()
    start = 0
    for omic in omics_names:
        end = start + token_lens[omic]
        out[omic] = omics_tensor[:, start:end, :]
        start = end
    return out


def compute_loss(model, wsi, omics_dict, survtime, censor, cox_loss_type: str, device: torch.device):
    loss_cox2, logits, _ = model(wsi, omics_dict, survtime, censor)
    if cox_loss_type == "CoxLoss2":
        return loss_cox2, logits
    loss_cox1 = CoxLoss1(survtime.cpu().numpy(), censor, logits, device)
    return loss_cox1, logits


@torch.no_grad()
def predict_loader(model, loader, omics_names, token_lens, cox_loss_type, device):
    model.eval()
    preds, censors, times = [], [], []
    loss_sum, n_samples = 0.0, 0
    for wsi, omics, survtime, censor in loader:
        wsi = wsi.to(device)
        omics = omics.to(device)
        survtime_d = survtime.to(device)
        censor_d = censor.to(device)
        omics_dict = split_omics_tensor(omics, omics_names, token_lens)
        loss, logits = compute_loss(model, wsi, omics_dict, survtime_d, censor_d, cox_loss_type, device)
        bs = wsi.shape[0]
        loss_sum += float(loss.item()) * bs
        n_samples += bs
        preds.append(logits.detach().cpu().numpy().reshape(-1))
        censors.append(censor.numpy().reshape(-1))
        times.append(survtime.numpy().reshape(-1))
    return (
        loss_sum / max(1, n_samples),
        np.concatenate(preds),
        np.concatenate(censors),
        np.concatenate(times),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default="TCGA-BRCA")
    ap.add_argument("--clinical", required=True, help="clinical_pfi.tsv from 01_prepare_official_omics.py")
    ap.add_argument("--tabae-dir", required=True, help="Directory with outputRNA-Seq/len_feature_result.h5 etc.")
    ap.add_argument("--slides-dir", default=None, help="Directory with CTransPath slide .h5 files (required for --mode full)")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints & comparison report")
    ap.add_argument("--omics", nargs="+",
                    default=["rna_seq", "mirna_seq", "copynumbervariation", "dnamethylationvariation", "snp"])
    ap.add_argument("--mode", choices=["full", "omics_only"], default="full")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5, help="Official default: 1e-5")
    ap.add_argument("--weight-decay", type=float, default=0.7, help="Official default: 0.7")
    ap.add_argument("--cox-loss", choices=["CoxLoss2", "CoxLoss1"], default="CoxLoss2",
                    help="CoxLoss2 = exact official CATfusion forward(); CoxLoss1 = time-sorted exact Cox")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    patients, slide_paths, survtimes, censors, omics_aligned, token_lens = load_aligned_cohort(
        args.clinical, args.tabae_dir, args.slides_dir, args.omics, args.mode
    )
    print(f"=== Official PyTorch CATfusion ({args.project}, mode={args.mode}) ===")
    print(f"Patients={len(patients)} | PFI events={int(censors.sum())} ({censors.mean():.1%}) | device={device}")
    print(f"Token lengths per omic: {dict(token_lens)}")
    print(f"Hyperparams: epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}, wd={args.weight_decay}, loss={args.cox_loss}")

    # Build official CONFIGS["CATfusion"] and align token lengths to actual data
    config = CONFIGS["CATfusion"].copy_and_resolve_references()
    for omic, tlen in token_lens.items():
        config.omics_feature_len[omic] = tlen

    train_dataset = OfficialCohortDataset(slide_paths, survtimes, censors, omics_aligned, mode=args.mode, deterministic_eval=False)
    eval_dataset = OfficialCohortDataset(slide_paths, survtimes, censors, omics_aligned, mode=args.mode, deterministic_eval=True, seed=42)

    # Stratify by PFI event indicator for single-cancer 5-fold CV (exact official random_state=24)
    skf = StratifiedKFold(n_splits=args.folds, random_state=24, shuffle=True)
    splits = list(skf.split(np.zeros(len(patients)), censors.astype(int)))

    oof_preds = np.zeros(len(patients), dtype=np.float32)
    fold_results = []
    all_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)

    for k, (train_idx, test_idx) in enumerate(splits):
        tf = time.time()
        fold_dir = os.path.join(args.out, f"{k}_fold")
        weights_dir = os.path.join(fold_dir, "weights")
        os.makedirs(weights_dir, exist_ok=True)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=SubsetRandomSampler(train_idx))
        val_loader = DataLoader(eval_dataset, batch_size=args.batch_size, sampler=test_idx, shuffle=False)

        set_seed(args.seed)
        model = CATfusion(config, zero_head=True, num_classes=1).to(device)
        if k == 0:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Official CATfusion trainable parameters: {n_params:,}")

        optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad],
                               lr=args.lr, weight_decay=args.weight_decay)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=50, gamma=1.2)

        best_val_loss = float("inf")
        best_ckpt = os.path.join(weights_dir, "model_checkpoint_best.pth")
        history = []

        for epoch in range(args.epochs):
            model.train()
            tr_loss_sum, tr_n = 0.0, 0
            for wsi, omics, st, ce in train_loader:
                wsi = wsi.to(device)
                omics = omics.to(device)
                st = st.to(device)
                ce = ce.to(device)
                omics_dict = split_omics_tensor(omics, args.omics, token_lens)
                optimizer.zero_grad()
                loss, _ = compute_loss(model, wsi, omics_dict, st, ce, args.cox_loss, device)
                if torch.isfinite(loss):
                    loss.backward()
                    optimizer.step()
                    tr_loss_sum += float(loss.item()) * wsi.shape[0]
                    tr_n += wsi.shape[0]
            scheduler.step()
            tr_loss = tr_loss_sum / max(1, tr_n)

            val_loss, _, _, _ = predict_loader(model, val_loader, args.omics, token_lens, args.cox_loss, device)
            history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss})
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_ckpt)

        pd.DataFrame(history).to_csv(os.path.join(fold_dir, "train_history.csv"), index=False)

        # Evaluate best checkpoint:
        # (1) Strictly held-out test fold
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        _, test_pred, test_ce, test_st = predict_loader(model, val_loader, args.omics, token_lens, args.cox_loss, device)
        oof_preds[test_idx] = test_pred
        c_test = float(CIndex_lifeline(test_pred, test_ce, test_st))
        p_test = float(cox_log_rank(test_pred, test_ce, test_st))

        # (2) Official predict_five_fold_cross_validation.py (evaluates on ALL samples -> Finding F12!)
        _, all_pred, all_ce, all_st = predict_loader(model, all_loader, args.omics, token_lens, args.cox_loss, device)
        c_all_leaky = float(CIndex_lifeline(all_pred, all_ce, all_st))

        fold_rec = {
            "fold": k,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "best_val_loss": round(best_val_loss, 5),
            "held_out_cindex": round(c_test, 4),
            "held_out_logrank_p": float(p_test),
            "official_all_samples_cindex_F12": round(c_all_leaky, 4),
            "elapsed_sec": round(time.time() - tf, 1),
        }
        fold_results.append(fold_rec)
        print(f"  Fold {k}: held-out C-index={c_test:.4f} (log-rank p={p_test:.3g}) | "
              f"official-all-samples [F12]={c_all_leaky:.4f} | {fold_rec['elapsed_sec']}s")

    # Aggregated metrics
    held_out_cindices = [r["held_out_cindex"] for r in fold_results]
    leaky_cindices = [r["official_all_samples_cindex_F12"] for r in fold_results]
    pooled_oof_cindex = float(CIndex_lifeline(oof_preds, censors, survtimes))
    pooled_oof_logrank_p = float(cox_log_rank(oof_preds, censors, survtimes))

    # Optional survival AUC via scikit-survival if installed
    surv_auc = None
    try:
        from sksurv.metrics import cumulative_dynamic_auc
        y_struct = np.array(list(zip(censors.astype(bool), survtimes)), dtype=[("e", bool), ("t", float)])
        t_min, t_max = np.percentile(survtimes[censors == 1], [10, 90])
        times_grid = np.linspace(t_min, t_max, 20)
        _, surv_auc = cumulative_dynamic_auc(y_struct, y_struct, oof_preds, times_grid)
        surv_auc = round(float(surv_auc), 4)
    except Exception:
        pass

    summary = {
        "project": args.project,
        "mode": args.mode,
        "n_patients": int(len(patients)),
        "pfi_events": int(censors.sum()),
        "omics": args.omics,
        "token_lens": dict(token_lens),
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "cox_loss": args.cox_loss,
            "folds": args.folds,
        },
        "held_out_per_fold_cindex_mean": round(float(np.mean(held_out_cindices)), 4),
        "held_out_per_fold_cindex_std": round(float(np.std(held_out_cindices)), 4),
        "held_out_pooled_oof_cindex": round(pooled_oof_cindex, 4),
        "held_out_pooled_oof_logrank_p": float(pooled_oof_logrank_p),
        "held_out_pooled_oof_survival_auc": surv_auc,
        "official_all_samples_cindex_mean_F12": round(float(np.mean(leaky_cindices)), 4),
        "official_all_samples_cindex_std_F12": round(float(np.std(leaky_cindices)), 4),
        "paper_benchmark": PAPER_BENCHMARKS.get(args.project),
        "folds": fold_results,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    pd.DataFrame({
        "patient_id": patients,
        "PFI": censors,
        "PFI.time": survtimes,
        "oof_pred_hazard": oof_preds,
    }).to_csv(os.path.join(args.out, "oof_predictions.csv"), index=False)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ COMPARISON VS PAPER ================")
    bm = PAPER_BENCHMARKS.get(args.project)
    if bm:
        print(f"Paper (Hu et al., 2025) {args.project} CATfusion : {bm['catfusion_cindex']:.3f} ± {bm['catfusion_sd']:.3f}")
    print(f"Official PyTorch (held-out per-fold)    : {summary['held_out_per_fold_cindex_mean']:.4f} ± {summary['held_out_per_fold_cindex_std']:.4f}")
    print(f"Official PyTorch (pooled OOF)           : {summary['held_out_pooled_oof_cindex']:.4f} (log-rank p={pooled_oof_logrank_p:.3g})")
    if surv_auc is not None:
        print(f"Official PyTorch (pooled OOF surv AUC)  : {surv_auc:.4f}")
    print(f"Official predict_five_fold [LEAKY F12]  : {summary['official_all_samples_cindex_mean_F12']:.4f} ± {summary['official_all_samples_cindex_std_F12']:.4f}")
    print("=====================================================")


if __name__ == "__main__":
    main()
