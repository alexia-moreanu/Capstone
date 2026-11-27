"""Quick real-data survival baseline & signal check on TCGA-BRCA (Clinical Cox + 5-Omics Ridge-Cox).

Runs in ~5 seconds on CPU using the exact same StratifiedKFold(5, random_state=24) split
and PFI endpoint as `03_run_official_catfusion.py`, giving an immediate real-data reference
before launching multi-epoch GPU training in Colab.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

STAGES = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}


def parse_stage(s):
    s = str(s).upper().replace("STAGE", "").strip().rstrip("ABC")
    return STAGES.get(s, np.nan)


def eval_cox_cv(X: np.ndarray, times: np.ndarray, events: np.ndarray,
                splits, penalizer: float = 1.0, n_pca: int | None = None) -> dict:
    fold_c = []
    oof = np.zeros(len(times), dtype=np.float64)
    for tr, te in splits:
        scaler = StandardScaler()
        xtr = scaler.fit_transform(X[tr])
        xte = scaler.transform(X[te])
        if n_pca is not None:
            k = min(n_pca, xtr.shape[0] - 1, xtr.shape[1])
            pca = PCA(n_components=k, random_state=24)
            xtr = pca.fit_transform(xtr)
            xte = pca.transform(xte)
        cols = [f"f{i}" for i in range(xtr.shape[1])]
        df_tr = pd.DataFrame(xtr, columns=cols)
        df_tr["T"] = times[tr]
        df_tr["E"] = events[tr]
        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(df_tr, duration_col="T", event_col="E")
        df_te = pd.DataFrame(xte, columns=cols)
        risk = cph.predict_partial_hazard(df_te).values.reshape(-1)
        oof[te] = np.log(np.clip(risk, 1e-12, None))
        fold_c.append(float(concordance_index(times[te], -oof[te], events[te])))
    return {
        "per_fold_cindex_mean": round(float(np.mean(fold_c)), 4),
        "per_fold_cindex_std": round(float(np.std(fold_c)), 4),
        "pooled_oof_cindex": round(float(concordance_index(times, -oof, events)), 4),
        "folds": [round(c, 4) for c in fold_c],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed", required=True, help="e.g. data/official_pytorch/TCGA-BRCA")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--omics", nargs="+",
                    default=["rna_seq", "mirna_seq", "copynumbervariation", "dnamethylationvariation", "snp"])
    args = ap.parse_args()

    clin = pd.read_csv(os.path.join(args.processed, "clinical_pfi.tsv"), sep="\t")
    clin["patient_id"] = clin["bcr_patient_barcode"].astype(str).str[:12]
    clin = clin.drop_duplicates(subset="patient_id", keep="first")

    # Align patients present across clinical PFI + all requested omics
    loaded = {}
    patient_sets = [set(clin["patient_id"])]
    for omic in args.omics:
        d = np.load(os.path.join(args.processed, "windows", f"{omic}.npz"), allow_pickle=True)
        w = d["windows"].astype(np.float32)  # [N, T, 1024]
        pids = [str(p)[:12] for p in d["patient_ids"]]
        p2i = {}
        for i, p in enumerate(pids):
            if p not in p2i:
                p2i[p] = i
        loaded[omic] = (w, p2i)
        patient_sets.append(set(p2i.keys()))

    common = sorted(set.intersection(*patient_sets))
    cdf = clin.set_index("patient_id").loc[common]
    times = cdf["PFI.time"].values.astype(np.float64)
    events = cdf["PFI"].values.astype(int)

    skf = StratifiedKFold(n_splits=5, random_state=24, shuffle=True)
    splits = list(skf.split(np.zeros(len(common)), events))

    results = {
        "n_common_patients_5omics_pfi": int(len(common)),
        "pfi_events": int(events.sum()),
        "pfi_event_rate": round(float(events.mean()), 4),
        "baselines": {},
    }

    # 1. Clinical Cox (age + stage + gender)
    clin_x = pd.DataFrame({
        "age": pd.to_numeric(cdf["age_at_initial_pathologic_diagnosis"], errors="coerce"),
        "stage": cdf["ajcc_pathologic_tumor_stage"].map(parse_stage),
        "male": (cdf["gender"].astype(str).str.upper() == "MALE").astype(float),
    })
    clin_x = clin_x.fillna(clin_x.median())
    clin_x = clin_x.loc[:, clin_x.std() > 0]
    results["baselines"]["clinical_cox_age_stage"] = eval_cox_cv(
        clin_x.to_numpy(float), times, events, splits, penalizer=0.1
    )

    # 2. Per-omic & combined 5-omics PCA-Ridge-Cox (fast real-data signal sanity check)
    all_vecs = []
    for omic in args.omics:
        w, p2i = loaded[omic]
        mat = np.stack([w[p2i[p]].reshape(-1) for p in common], axis=0)
        # Keep top 2000 highest-variance features to keep PCA fast (<1s)
        if mat.shape[1] > 2000:
            vidx = np.argsort(-mat.var(axis=0))[:2000]
            mat = mat[:, vidx]
        results["baselines"][f"pca_cox_{omic}"] = eval_cox_cv(
            mat, times, events, splits, penalizer=10.0, n_pca=20
        )
        all_vecs.append(mat[:, :500])

    comb = np.concatenate(all_vecs, axis=1)
    results["baselines"]["pca_cox_all_5_omics"] = eval_cox_cv(
        comb, times, events, splits, penalizer=10.0, n_pca=30
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
