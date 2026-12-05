"""Train the official PyTorch TabAE (MaskedAutoencoderViT) from Wanglabsmu/CATfusion and export .h5 features.

Imports `MaskedAutoencoderViT` verbatim from `official_pytorch/TabAE_model/models/mae_model.py`
and mirrors the exact hyperparameters of `TabAE_model/single_omic_training/train.py`:
  - embed_dim=1024, depth=4, num_heads=16
  - decoder_embed_dim=512, decoder_depth=2, decoder_num_heads=16, mlp_ratio=4.0
  - mask_ratio=0.4, MSE on masked tokens
  - SGD(lr=1e-3, momentum=0.9, weight_decay=5e-5) + cosine LR schedule (lrf=0.01)
  - 4:1 train/val split (paper protocol) when single-cancer cohort has no held-out cancer type

Outputs under `--out`:
  - output<OfficialName>/weights/model_checkpoint_best.pth
  - output<OfficialName>/len_feature_result.h5  (datasets: `features` [N, T, 1024], `samplenames` [N])
  - output<OfficialName>/train_history.csv
  - tabae_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(THIS_DIR, "TabAE_model"))
from models.mae_model import MaskedAutoencoderViT  # noqa: E402

OMIC_TO_OFFICIAL = {
    "rna_seq": "RNA-Seq",
    "mirna_seq": "miRNA-Seq",
    "dnamethylationvariation": "DNAMethylationVariation",
    "copynumbervariation": "CopyNumberVariation",
    "snp": "SNP",
}


def set_seed(seed: int = 32):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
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


@torch.no_grad()
def extract_ordered_features(model: MaskedAutoencoderViT, x: torch.Tensor) -> torch.Tensor:
    """Deterministic TabAE encoder pass preserving original token order (fixes Finding F5)."""
    x = x + model.pos_embed[:, 1:, :]
    cls_token = model.cls_token + model.pos_embed[:, :1, :]
    cls_tokens = cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)
    for blk in model.blocks:
        x = blk(x)
    x = model.norm(x)
    return x[:, 1:, :]  # drop CLS token, matching official predict_get_omics_sample_len_features.py:329


def train_one_omic(omic: str, windows_dir: str, out_root: str, args, device: torch.device) -> dict:
    t0 = time.time()
    npz_path = os.path.join(windows_dir, f"{omic}.npz")
    data = np.load(npz_path, allow_pickle=True)
    windows = data["windows"].astype(np.float32)  # [N, T, 1024]
    samplenames = [str(s) for s in data["samplenames"]]
    n_samples, seq_len, dim = windows.shape

    official_name = OMIC_TO_OFFICIAL[omic]
    out_dir = os.path.join(out_root, f"output{official_name}")
    weights_dir = os.path.join(out_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    h5_path = os.path.join(out_dir, "len_feature_result.h5")

    if os.path.exists(h5_path) and not args.force:
        with h5py.File(h5_path, "r") as hf:
            shp = tuple(int(x) for x in hf["features"].shape)
        print(f"\n[{omic}] [cached] skipping training; found {h5_path} with shape={shp} (pass --force to retrain)")
        return {
            "n_samples": shp[0],
            "seq_len": shp[1],
            "cached": True,
            "h5_path": h5_path,
        }

    # Exact Hu et al. (2025) pan-cancer TabAE split: hold out --val-project (default TCGA-TGCT) when present;
    # otherwise fall back to deterministic 4:1 random split for single-cancer or subset runs.
    split_mode = f"random_{int(round((1 - args.val_fraction) * 100))}_{int(round(args.val_fraction * 100))}"
    if args.val_project and "project_ids" in data.files:
        proj_arr = np.array([str(p) for p in data["project_ids"]])
        val_mask = proj_arr == args.val_project
        if 0 < int(val_mask.sum()) < n_samples:
            val_idx = np.where(val_mask)[0]
            train_idx = np.where(~val_mask)[0]
            split_mode = f"held_out_{args.val_project}"
        else:
            rng = np.random.default_rng(args.seed)
            perm = rng.permutation(n_samples)
            n_val = max(1, int(round(n_samples * args.val_fraction)))
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]
    else:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n_samples)
        n_val = max(1, int(round(n_samples * args.val_fraction)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(windows[train_idx])),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(windows[val_idx])),
        batch_size=args.batch_size,
        shuffle=False,
    )

    set_seed(args.seed)
    model = MaskedAutoencoderViT(
        sequence_length=seq_len,
        embed_dim=dim,
        depth=4,
        num_heads=16,
        decoder_embed_dim=512,
        decoder_depth=2,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        norm_layer=nn.LayerNorm,
        norm_pix_loss=False,
    ).to(device)

    optimizer = optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-5,
    )
    scheduler = lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: ((1.0 + math.cos(ep * math.pi / max(1, args.epochs))) / 2.0) * (1.0 - args.lrf) + args.lrf,
    )

    best_val_loss = float("inf")
    best_path = os.path.join(weights_dir, "model_checkpoint_best.pth")
    history = []

    print(f"\n[{omic}] Official PyTorch TabAE | N={n_samples} (train={len(train_idx)}, val={len(val_idx)}, split={split_mode}) "
          f"| tokens={seq_len} | epochs={args.epochs} | device={device}")

    for epoch in range(args.epochs):
        model.train()
        tr_loss_sum, tr_steps = 0.0, 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            loss, _, _ = model(batch_x, mask_ratio=args.mask_ratio)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite TabAE loss at epoch {epoch} for {omic}: {loss}")
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1
        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_steps)

        model.eval()
        va_loss_sum, va_steps = 0.0, 0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                loss, _, _ = model(batch_x, mask_ratio=args.mask_ratio)
                va_loss_sum += float(loss.item())
                va_steps += 1
        va_loss = va_loss_sum / max(1, va_steps)

        lr_now = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "lr": lr_now})

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), best_path)

        if epoch == 0 or (epoch + 1) % max(1, args.epochs // 5) == 0 or epoch == args.epochs - 1:
            print(f"  epoch {epoch+1:3d}/{args.epochs} | train_mse={tr_loss:.4f} | val_mse={va_loss:.4f} | lr={lr_now:.2e}")

    pd.DataFrame(history).to_csv(os.path.join(out_dir, "train_history.csv"), index=False)

    # Export features using best checkpoint
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()
    all_loader = DataLoader(TensorDataset(torch.from_numpy(windows)), batch_size=args.batch_size, shuffle=False)
    feats_list = []
    with torch.no_grad():
        for (batch_x,) in all_loader:
            batch_x = batch_x.to(device)
            if args.official_random_order:
                latent, _, _ = model.forward_encoder(batch_x, mask_ratio=0.0)
                feats_list.append(latent[:, 1:, :].cpu().numpy())
            else:
                feats_list.append(extract_ordered_features(model, batch_x).cpu().numpy())
    feats = np.concatenate(feats_list, axis=0).astype(np.float32)

    tmp_h5 = h5_path + ".part"
    with h5py.File(tmp_h5, "w") as hf:
        hf.create_dataset("features", data=feats)
        hf.create_dataset("samplenames", data=np.array([s.encode("utf-8") for s in samplenames]))
    os.replace(tmp_h5, h5_path)

    elapsed = round(time.time() - t0, 1)
    print(f"[{omic}] saved {h5_path} | features={feats.shape} | best_val_mse={best_val_loss:.4f} | {elapsed}s")
    return {
        "n_samples": int(n_samples),
        "seq_len": int(seq_len),
        "epochs": int(args.epochs),
        "split_mode": split_mode,
        "initial_val_mse": round(float(history[0]["val_loss"]), 5),
        "best_val_mse": round(float(best_val_loss), 5),
        "final_train_mse": round(float(history[-1]["train_loss"]), 5),
        "elapsed_sec": elapsed,
        "h5_path": h5_path,
        "token_order": "official_random_F5" if args.official_random_order else "deterministic_ordered",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", required=True, help="Directory with <omic>.npz from 01_prepare_official_omics.py or 05_build_pancan_trace_and_gdc.py")
    ap.add_argument("--out", required=True, help="Output directory for TabAE weights and len_feature_result.h5")
    ap.add_argument("--omics", nargs="+",
                    default=["rna_seq", "mirna_seq", "copynumbervariation", "dnamethylationvariation", "snp"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--mask-ratio", type=float, default=0.4)
    ap.add_argument("--val-project", default="TCGA-TGCT",
                    help="Held-out cancer type for pan-cancer TabAE validation (paper uses TCGA-TGCT; falls back to --val-fraction if absent)")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="Re-train even if len_feature_result.h5 already exists")
    ap.add_argument("--official-random-order", action="store_true",
                    help="Reproduce Finding F5 (random_masking token shuffle at mask_ratio=0.0)")
    args = ap.parse_args()

    device = resolve_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    summary = {"device": str(device), "omics": {}}
    for omic in args.omics:
        summary["omics"][omic] = train_one_omic(omic, args.windows, args.out, args, device)

    with open(os.path.join(args.out, "tabae_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== TABAE SUMMARY SAVED ===")


if __name__ == "__main__":
    main()
