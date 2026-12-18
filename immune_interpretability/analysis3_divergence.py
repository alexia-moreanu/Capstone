"""Analysis 3 (Tests H3): Where do CATfusion and the immune-signature Cox baseline agree or diverge?

Compares CATfusion's held-out out-of-fold LUAD risk predictions against Alexia Moreanu's
prior TCGA-LUAD immune-signature Cox baseline (`immune_baseline/`, IL18106 Assignment 1)
refit on **identical 5-fold CV splits** (from `fold{0..4}_preds.npz`):
- Primary endpoint: **PFI** (matching CATfusion's training endpoint; TCGA-CDR).
- Sensitivity endpoint: **OS** (matching `immune_baseline`'s original endpoint, reported alongside).
- Fold-strict immune signature scoring: per-gene and per-signature z-scoring parameters
  (mean, SD) are fit strictly inside each training fold and applied to the held-out fold,
  preventing any cross-fold normalization leakage; also verified against the repository's
  `immune_baseline/results/luad_immune_scores.tsv`.
- Paired bootstrap C-index comparisons (`catfusion.metrics.paired_bootstrap`, 2,000 resamples)
  between CATfusion and each baseline Cox model (`Clinical`, `Clinical + cDC1`,
  `Clinical + 5 immune`, `5 immune only`).
- Within-fold percentile-rank disagreement `Delta_r = rank_CAT(i) - rank_ImmCox(i)` to avoid
  cross-fold hazard-scale drift (see `REPLICATION.md` Finding F11); characterizes discordant
  extremes (`CATfusion-high / Baseline-low`, `CATfusion-low / Baseline-high`, `Concordant`)
  on immune scores, clinical stage, outcomes, Analysis 1 TIL/attention features, and
  Analysis 2 pathway IG attributions.
- Stratified fusion-gain test across immune-hot vs immune-cold (`cDC1` and `TLS` median
  splits) and early (Stage I-II) vs late (Stage III-IV) disease.
- Emits unified `patient_master_table.tsv` and selects 3 concrete example patients for
  three-level tracing (slide attention & TILs -> cell infiltration -> gene programmes -> outcome).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

from catfusion.metrics import cindex, paired_bootstrap
from immune_baseline.immune_signatures import SIGNATURES

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIOR_IMMUNE_SCORES_PATH = REPO_ROOT / "immune_baseline" / "results" / "luad_immune_scores.tsv"
SIG_NAMES = list(SIGNATURES.keys())  # ['cDC1', 'Cytolytic', 'TLS', 'MHC-I', 'Treg']


def _score_signatures_fold_strict(
    expr_train: pd.DataFrame,
    expr_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit gene & signature z-score standardization strictly on train fold, apply to test."""
    all_genes = [g for gs in SIGNATURES.values() for g in gs if g in expr_train.columns]
    g_mean = expr_train[all_genes].mean(axis=0)
    g_std = expr_train[all_genes].std(axis=0, ddof=0).replace(0, 1.0)

    z_tr = (expr_train[all_genes] - g_mean) / g_std
    z_te = (expr_test[all_genes] - g_mean) / g_std

    raw_tr = pd.DataFrame({s: z_tr[[g for g in gs if g in z_tr]].mean(axis=1) for s, gs in SIGNATURES.items()})
    raw_te = pd.DataFrame({s: z_te[[g for g in gs if g in z_te]].mean(axis=1) for s, gs in SIGNATURES.items()})

    s_mean = raw_tr.mean(axis=0)
    s_std = raw_tr.std(axis=0, ddof=0).replace(0, 1.0)
    return (raw_tr - s_mean) / s_std, (raw_te - s_mean) / s_std


def _fit_cv_cox_identical_folds(
    df: pd.DataFrame,
    raw_expr: pd.DataFrame,
    time_col: str,
    event_col: str,
    covariates: list[str],
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Fit Efron Cox PH strictly inside each CATfusion fold; return OOF risks & fold C-indices."""
    n = len(df)
    oof_risk = np.full(n, np.nan, dtype=np.float64)
    oof_rank_pct = np.full(n, np.nan, dtype=np.float64)
    fold_cindices: list[float] = []

    pids = df["patient_id"].tolist()
    expr_aligned = raw_expr.loc[pids]

    for fold in range(5):
        te_mask = (df["fold_id"].to_numpy() == fold)
        tr_mask = ~te_mask
        tr_df = df.loc[tr_mask].copy()
        te_df = df.loc[te_mask].copy()

        # Fold-strict z-scoring of immune signatures and clinical covariates
        sig_tr, sig_te = _score_signatures_fold_strict(expr_aligned.loc[tr_df["patient_id"]], expr_aligned.loc[te_df["patient_id"]])
        for s in SIG_NAMES:
            tr_df[s] = sig_tr[s].to_numpy()
            te_df[s] = sig_te[s].to_numpy()

        # Standardize clinical covariates inside train fold for well-conditioned Cox fits
        for c in ("age", "stage"):
            if c in covariates:
                mu = float(tr_df[c].mean())
                sd = float(tr_df[c].std(ddof=0)) or 1.0
                tr_df[c] = (tr_df[c] - mu) / sd
                te_df[c] = (te_df[c] - mu) / sd

        model = PHReg(
            tr_df[time_col].to_numpy(dtype=np.float64),
            tr_df[covariates].to_numpy(dtype=np.float64),
            status=tr_df[event_col].to_numpy(dtype=np.float64),
            ties="efron",
        )
        beta = np.asarray(model.fit().params, dtype=np.float64)
        pred = te_df[covariates].to_numpy(dtype=np.float64) @ beta
        oof_risk[te_mask] = pred
        oof_rank_pct[te_mask] = stats.rankdata(pred) / len(pred)
        fold_cindices.append(
            cindex(te_df[time_col].to_numpy(), te_df[event_col].to_numpy(), pred)
        )

    return oof_risk, fold_cindices, oof_rank_pct


def _within_fold_percentile(values: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    """Rank values into (0, 1] percentiles strictly within each CV fold (avoids F11 scale drift)."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    for fold in range(5):
        m = fold_ids == fold
        if m.any():
            out[m] = stats.rankdata(values[m]) / m.sum()
    return out


def run_analysis3(
    meta: pd.DataFrame,
    xena_imm18_df: pd.DataFrame,
    analysis1_per_slide_df: pd.DataFrame,
    analysis2_pat_ig_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
    discordance_tail_frac: float = 0.15,
) -> dict[str, Any]:
    """Execute complete Analysis 3 (H3): identical-fold baseline comparison & patient divergence."""
    raw_expr = xena_imm18_df.copy()
    if "patient_id" in raw_expr.columns:
        raw_expr = raw_expr.set_index("patient_id")

    # Verify agreement of our full-LUAD z-scored immune scores against repo's luad_immune_scores.tsv
    prior_check: dict[str, float] = {}
    if PRIOR_IMMUNE_SCORES_PATH.exists():
        prior_df = pd.read_csv(PRIOR_IMMUNE_SCORES_PATH, sep="\t").set_index("patient")
        common_prior = sorted(set(prior_df.index) & set(raw_expr.index))
        # Compute full-cohort z-scores on the exact same patients as prior_df to verify reproducibility
        sub_e = raw_expr.loc[common_prior]
        gz = (sub_e - sub_e.mean()) / sub_e.std(ddof=0)
        recomp = pd.DataFrame({s: gz[gs].mean(axis=1) for s, gs in SIGNATURES.items()})
        recomp = (recomp - recomp.mean()) / recomp.std(ddof=0)
        for s in SIG_NAMES:
            if s in prior_df.columns:
                prior_check[f"pearson_r_{s}"] = float(
                    np.corrcoef(recomp[s].to_numpy(), prior_df.loc[common_prior, s].to_numpy())[0, 1]
                )
        prior_check["n_overlap_with_catfusion_luad"] = int(len(set(meta["patient_id"]) & set(prior_df.index)))

    # Assemble complete-case cohort for identical-fold Cox modelling (age, stage, PFI, OS, raw expression)
    base = meta.copy()
    base["has_xena_expr"] = base["patient_id"].isin(raw_expr.index)
    complete_mask = (
        base["has_xena_expr"]
        & base["age"].notna()
        & base["stage"].notna()
        & base["PFI"].notna()
        & (base["PFI.time"] > 0)
        & base["OS"].notna()
        & (base["OS.time"] > 0)
    )
    cohort = base[complete_mask].copy().reset_index(drop=True)
    n_excluded = int((~complete_mask).sum())

    # Full-cohort standardized immune scores (for descriptive group characterization & plotting)
    sub_expr = raw_expr.loc[cohort["patient_id"]]
    gene_z = (sub_expr - sub_expr.mean()) / sub_expr.std(ddof=0)
    for s, gs in SIGNATURES.items():
        raw_s = gene_z[gs].mean(axis=1)
        cohort[f"sig_{s}"] = ((raw_s - raw_s.mean()) / raw_s.std(ddof=0)).to_numpy()
    cohort["immune_composite"] = cohort[[f"sig_{s}" for s in SIG_NAMES]].mean(axis=1)

    # Identical 5-fold CV comparison on PFI (primary) and OS (sensitivity)
    model_specs = [
        ("Clinical (age + stage)", ["age", "stage"]),
        ("Clinical + cDC1", ["age", "stage", "cDC1"]),
        ("Clinical + all 5 immune", ["age", "stage", *SIG_NAMES]),
        ("All 5 immune only", list(SIG_NAMES)),
    ]

    comparison_rows: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}
    rank_store: dict[str, np.ndarray] = {}

    fold_ids = cohort["fold_id"].to_numpy(dtype=np.int32)
    cat_oof = cohort["oof_pred_hazard"].to_numpy(dtype=np.float64)
    cat_rank = _within_fold_percentile(cat_oof, fold_ids)
    cohort["catfusion_rank_pct"] = cat_rank

    for endpoint, t_col, e_col in [("PFI (primary)", "PFI.time", "PFI"), ("OS (sensitivity)", "OS.time", "OS")]:
        t_arr = cohort[t_col].to_numpy(dtype=np.float64)
        e_arr = cohort[e_col].to_numpy(dtype=np.float64)

        # CATfusion on exact same N complete-case patients
        cat_fold_cs = [cindex(t_arr[fold_ids == f], e_arr[fold_ids == f], cat_oof[fold_ids == f]) for f in range(5)]
        cat_pooled_c = cindex(t_arr, e_arr, cat_oof)
        cat_rank_c = cindex(t_arr, e_arr, cat_rank)
        comparison_rows.append(
            {
                "endpoint": endpoint,
                "model": "CATfusion (trained pan-cancer OOF)",
                "n_patients": len(cohort),
                "n_events": int(e_arr.sum()),
                "fold_mean_c": float(np.mean(cat_fold_cs)),
                "fold_sd_c": float(np.std(cat_fold_cs, ddof=1)),
                "pooled_raw_c": cat_pooled_c,
                "pooled_within_fold_rank_c": cat_rank_c,
                "delta_cat_minus_model_pooled": 0.0,
                "delta_ci_low": float("nan"),
                "delta_ci_high": float("nan"),
                "paired_boot_p": float("nan"),
                "spearman_with_catfusion": 1.0,
            }
        )

        for label, covs in model_specs:
            pred_oof, fold_cs, pred_rank = _fit_cv_cox_identical_folds(cohort, raw_expr, t_col, e_col, covs)
            key = f"{e_col}_{label}"
            oof_store[key] = pred_oof
            rank_store[key] = pred_rank

            pooled_c = cindex(t_arr, e_arr, pred_oof)
            rank_c = cindex(t_arr, e_arr, pred_rank)
            # Paired bootstrap on within-fold percentile-ranked scores (removes fold-scale drift)
            boot = paired_bootstrap(t_arr, e_arr, cat_rank, pred_rank, n_boot=n_boot, seed=seed)
            rho = float(stats.spearmanr(cat_rank, pred_rank).statistic)
            comparison_rows.append(
                {
                    "endpoint": endpoint,
                    "model": label,
                    "n_patients": len(cohort),
                    "n_events": int(e_arr.sum()),
                    "fold_mean_c": float(np.mean(fold_cs)),
                    "fold_sd_c": float(np.std(fold_cs, ddof=1)),
                    "pooled_raw_c": pooled_c,
                    "pooled_within_fold_rank_c": rank_c,
                    "delta_cat_minus_model_pooled": boot["diff"],
                    "delta_ci_low": boot["ci_low"],
                    "delta_ci_high": boot["ci_high"],
                    "paired_boot_p": boot["p_two_sided"],
                    "spearman_with_catfusion": rho,
                }
            )

    comparison_df = pd.DataFrame(comparison_rows)

    # Primary baseline comparator for patient-level disagreement:
    # `Clinical + all 5 immune` on PFI (matches CATfusion's training endpoint) + also store `All 5 immune only` & OS.
    cohort["imm_cox_pfi_risk"] = oof_store["PFI_Clinical + all 5 immune"]
    cohort["imm_cox_pfi_rank_pct"] = rank_store["PFI_Clinical + all 5 immune"]
    cohort["imm_only_pfi_risk"] = oof_store["PFI_All 5 immune only"]
    cohort["imm_only_pfi_rank_pct"] = rank_store["PFI_All 5 immune only"]
    cohort["clin_only_pfi_risk"] = oof_store["PFI_Clinical (age + stage)"]
    cohort["clin_only_pfi_rank_pct"] = rank_store["PFI_Clinical (age + stage)"]
    cohort["imm_cox_os_risk"] = oof_store["OS_Clinical + all 5 immune"]
    cohort["imm_cox_os_rank_pct"] = rank_store["OS_Clinical + all 5 immune"]

    # Join Analysis 1 per-slide TIL/attention features and Analysis 2 patient-level pathway IG
    a1_cols = [
        "patient_id", "has_frac_til", "slide_mean_til", "slide_sd_til",
        "trained_rollout_top10", "trained_rollout_bg90", "trained_rollout_diff",
        "trained_rollout_spearman", "trained_gen2img_diff",
    ]
    a1_avail = [c for c in a1_cols if c in analysis1_per_slide_df.columns]
    cohort = cohort.merge(analysis1_per_slide_df[a1_avail], on="patient_id", how="left")
    cohort = cohort.merge(analysis2_pat_ig_df, on="patient_id", how="left")

    # Within-fold percentile-rank disagreement: positive = CATfusion predicts higher risk than Immune+Clin Cox
    cohort["rank_disagreement"] = cohort["catfusion_rank_pct"] - cohort["imm_cox_pfi_rank_pct"]
    cohort["rank_disagreement_imm_only"] = cohort["catfusion_rank_pct"] - cohort["imm_only_pfi_rank_pct"]

    lo_cut = float(np.quantile(cohort["rank_disagreement"], discordance_tail_frac))
    hi_cut = float(np.quantile(cohort["rank_disagreement"], 1.0 - discordance_tail_frac))

    def _assign_group(val: float) -> str:
        if val >= hi_cut:
            return "CATfusion-high / Baseline-low"
        if val <= lo_cut:
            return "CATfusion-low / Baseline-high"
        return "Concordant"

    cohort["discordance_group"] = cohort["rank_disagreement"].map(_assign_group)

    # Characterize discordant extremes statistically (Kruskal-Wallis across 3 groups + Mann-Whitney extreme contrast)
    feature_specs = [
        ("age", "Age at diagnosis (years)"),
        ("stage", "AJCC pathologic stage (1-4)"),
        ("PFI", "PFI event rate"),
        ("PFI.time", "PFI time (days)"),
        ("OS", "OS death rate"),
        ("sig_cDC1", "cDC1 signature (z)"),
        ("sig_Cytolytic", "Cytolytic signature (z)"),
        ("sig_TLS", "TLS signature (z)"),
        ("sig_MHC-I", "MHC-I signature (z)"),
        ("sig_Treg", "Treg signature (z)"),
        ("immune_composite", "Mean 5-immune composite (z)"),
        ("slide_mean_til", "WSI mean TIL density (Abousamra)"),
        ("trained_rollout_top10", "Top-decile attention TIL density"),
        ("trained_rollout_diff", "Top-decile minus bg TIL diff"),
        ("ig_abs_immune_cytotoxicity", "Mean |IG| Cytotoxicity"),
        ("ig_abs_immune_tls", "Mean |IG| TLS"),
        ("ig_abs_control_proliferation", "Mean |IG| Proliferation"),
        ("ig_abs_control_stromal", "Mean |IG| Stromal / ECM"),
    ]
    groups_order = ["CATfusion-high / Baseline-low", "Concordant", "CATfusion-low / Baseline-high"]
    g_hi = cohort[cohort["discordance_group"] == groups_order[0]]
    g_con = cohort[cohort["discordance_group"] == groups_order[1]]
    g_lo = cohort[cohort["discordance_group"] == groups_order[2]]

    char_rows = []
    for col, label in feature_specs:
        if col not in cohort.columns:
            continue
        v_hi = g_hi[col].dropna().to_numpy(dtype=np.float64)
        v_con = g_con[col].dropna().to_numpy(dtype=np.float64)
        v_lo = g_lo[col].dropna().to_numpy(dtype=np.float64)
        if len(v_hi) < 3 or len(v_lo) < 3:
            continue
        kw_stat, kw_p = stats.kruskal(v_hi, v_con, v_lo)
        mw_stat, mw_p = stats.mannwhitneyu(v_hi, v_lo, alternative="two-sided")
        char_rows.append(
            {
                "feature": col,
                "label": label,
                "cat_high_mean": float(v_hi.mean()),
                "cat_high_median": float(np.median(v_hi)),
                "concordant_mean": float(v_con.mean()),
                "concordant_median": float(np.median(v_con)),
                "cat_low_mean": float(v_lo.mean()),
                "cat_low_median": float(np.median(v_lo)),
                "diff_cat_high_minus_cat_low": float(v_hi.mean() - v_lo.mean()),
                "kruskal_p": float(kw_p),
                "mannwhitney_extremes_p": float(mw_p),
            }
        )
    discordance_char_df = pd.DataFrame(char_rows)

    # Test stratified fusion gain: does an immune/stage stratum exist where the immune baseline suffices?
    strata_defs = [
        ("Stage: Early (I-II)", cohort["stage"].isin([1.0, 2.0])),
        ("Stage: Late (III-IV)", cohort["stage"].isin([3.0, 4.0])),
        ("cDC1: Immune-Hot (>= median)", cohort["sig_cDC1"] >= cohort["sig_cDC1"].median()),
        ("cDC1: Immune-Cold (< median)", cohort["sig_cDC1"] < cohort["sig_cDC1"].median()),
        ("TLS: High (>= median)", cohort["sig_TLS"] >= cohort["sig_TLS"].median()),
        ("TLS: Low (< median)", cohort["sig_TLS"] < cohort["sig_TLS"].median()),
        ("WSI TIL: High (>= median)", cohort["slide_mean_til"] >= cohort["slide_mean_til"].median()),
        ("WSI TIL: Low (< median)", cohort["slide_mean_til"] < cohort["slide_mean_til"].median()),
    ]
    strata_rows = []
    for s_label, mask in strata_defs:
        sub = cohort[mask.fillna(False)]
        t_pfi = sub["PFI.time"].to_numpy(dtype=np.float64)
        e_pfi = sub["PFI"].to_numpy(dtype=np.float64)
        c_cat = cindex(t_pfi, e_pfi, sub["catfusion_rank_pct"].to_numpy())
        c_imm_clin = cindex(t_pfi, e_pfi, sub["imm_cox_pfi_rank_pct"].to_numpy())
        c_imm_only = cindex(t_pfi, e_pfi, sub["imm_only_pfi_rank_pct"].to_numpy())
        c_clin_only = cindex(t_pfi, e_pfi, sub["clin_only_pfi_rank_pct"].to_numpy())
        boot_vs_imm_clin = paired_bootstrap(
            t_pfi, e_pfi,
            sub["catfusion_rank_pct"].to_numpy(),
            sub["imm_cox_pfi_rank_pct"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
        )
        boot_vs_imm_only = paired_bootstrap(
            t_pfi, e_pfi,
            sub["catfusion_rank_pct"].to_numpy(),
            sub["imm_only_pfi_rank_pct"].to_numpy(),
            n_boot=n_boot,
            seed=seed + 1,
        )
        strata_rows.append(
            {
                "stratum": s_label,
                "n_patients": int(len(sub)),
                "n_pfi_events": int(e_pfi.sum()),
                "c_catfusion": c_cat,
                "c_clin_plus_5immune": c_imm_clin,
                "c_5immune_only": c_imm_only,
                "c_clinical_only": c_clin_only,
                "delta_cat_minus_clin_immune": boot_vs_imm_clin["diff"],
                "delta_ci_low": boot_vs_imm_clin["ci_low"],
                "delta_ci_high": boot_vs_imm_clin["ci_high"],
                "p_cat_vs_clin_immune": boot_vs_imm_clin["p_two_sided"],
                "delta_cat_minus_immune_only": boot_vs_imm_only["diff"],
                "p_cat_vs_immune_only": boot_vs_imm_only["p_two_sided"],
            }
        )
    strata_df = pd.DataFrame(strata_rows)

    # Select 3 concrete example patients for 3-level tracing (must have matched TIL map):
    # 1) CATfusion-high / Baseline-low with an early PFI event (illustrates risk caught by CATfusion)
    # 2) CATfusion-low / Baseline-high with long event-free survival OR contrasting event (illustrates opposite extreme)
    # 3) Concordant patient (small |disagreement|, clear TIL & immune profile)
    til_ok = cohort[cohort["has_frac_til"] == True].copy()  # noqa: E712

    cand_hi = til_ok[til_ok["discordance_group"] == "CATfusion-high / Baseline-low"].copy()
    cand_hi_evt = cand_hi[cand_hi["PFI"] == 1].sort_values("rank_disagreement", ascending=False)
    ex_hi = (cand_hi_evt if len(cand_hi_evt) else cand_hi.sort_values("rank_disagreement", ascending=False)).iloc[0]

    cand_lo = til_ok[til_ok["discordance_group"] == "CATfusion-low / Baseline-high"].copy()
    cand_lo_noevt = cand_lo[(cand_lo["PFI"] == 0) & (cand_lo["PFI.time"] >= 365)].sort_values("rank_disagreement", ascending=True)
    ex_lo = (cand_lo_noevt if len(cand_lo_noevt) else cand_lo.sort_values("rank_disagreement", ascending=True)).iloc[0]

    cand_con = til_ok[til_ok["discordance_group"] == "Concordant"].copy()
    cand_con["abs_dis"] = cand_con["rank_disagreement"].abs()
    # Pick a concordant patient with strong non-trivial TIL density and clear rank agreement
    cand_con_mid = cand_con[(cand_con["catfusion_rank_pct"] >= 0.65) | (cand_con["catfusion_rank_pct"] <= 0.35)]
    ex_con = (cand_con_mid if len(cand_con_mid) else cand_con).sort_values("abs_dis", ascending=True).iloc[0]

    examples_df = pd.DataFrame([ex_hi, ex_lo, ex_con]).reset_index(drop=True)
    examples_df["case_role"] = [
        "CATfusion-high / Baseline-low",
        "CATfusion-low / Baseline-high",
        "Concordant reference",
    ]

    return {
        "patient_master_df": cohort,
        "comparison_df": comparison_df,
        "discordance_char_df": discordance_char_df,
        "strata_df": strata_df,
        "examples_df": examples_df,
        "cohort_audit": {
            "n_catfusion_luad_total": int(len(meta)),
            "n_complete_case_analysis3": int(len(cohort)),
            "n_excluded_missing_clinical_or_expr": n_excluded,
            "n_pfi_events": int(cohort["PFI"].sum()),
            "n_os_events": int(cohort["OS"].sum()),
            "discordance_tail_frac": float(discordance_tail_frac),
            "discordance_cut_low": lo_cut,
            "discordance_cut_high": hi_cut,
            "group_counts": cohort["discordance_group"].value_counts().to_dict(),
            "prior_baseline_reproducibility": prior_check,
        },
    }
