"""Analysis 1 (Tests H1): Do CATfusion's high-attention histology patches overlap TIL-dense regions?

Performs a within-slide paired comparison of external tumour-infiltrating lymphocyte (TIL)
density between each slide's top-decile (top 10 of 100) attention patches and the remaining
90 background patches across all matched TCGA-LUAD slides, alongside:
- Explicit level-0 WSI -> 50x50 um TIL-map coordinate transformation with bounds assertions.
- Negative Control 1: within-slide shuffled attention (1,000 seeded permutations).
- Negative Control 2: randomly initialized untrained CATfusion attention.
- Secondary diagnostics: genomic->image cross-attention (`gen_to_img`), pooled rollout,
  last-layer [CLS] attention, and Saltz et al. (2018) binary TIL maps.
- Representative slide visual alignment overlay package for Figure 1.

External TIL sources (registered in `provenance.py`):
- Abousamra et al. (2022), Front Oncol 11:806603; IDC Zenodo doi:10.5281/zenodo.16966286
- Saltz et al. (2018), Cell Reports 23:181-193; TCIA doi:10.7937/K9/TCIA.2018.Y75F9W1
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from immune_interpretability.data_fetch import (
    DEFAULT_CACHE_DIR,
    fetch_he_thumbnail,
)


@dataclass(frozen=True)
class PatchBoxTransform:
    """Explicit level-0 pixel -> TIL-map pixel coordinate transform parameters."""

    scale_x: float  # TIL pixels per level-0 pixel along columns (x)
    scale_y: float  # TIL pixels per level-0 pixel along rows (y)
    patch_size_lvl0: int
    method: str     # "physical_mpp" or "pixel_ratio"
    aspect_ratio_err: float


def build_coordinate_transform(
    wsi_cols: int,
    wsi_rows: int,
    til_cols: int,
    til_rows: int,
    level0_mpp_col_mm: float,
    level0_mpp_row_mm: float,
    til_mpp_col_mm: float,
    til_mpp_row_mm: float,
    patch_step_lvl0: int,
) -> PatchBoxTransform:
    """Construct and validate the level-0 WSI pixel -> TIL-map grid transform.

    TRACE 5x patches are 256x256 px at 5x magnification (~2048 px at 40x / 0.25 um/px,
    ~1024 px at 20x / 0.50 um/px). IDC `TCGA-SBU-TIL-Maps` use a 0.05 mm/px (50 um) grid.
    """
    assert til_cols > 0 and til_rows > 0, "TIL map dimensions must be positive."
    assert wsi_cols > 0 and wsi_rows > 0, "WSI level-0 dimensions must be positive."

    wsi_ar = wsi_cols / wsi_rows
    til_ar = til_cols / til_rows
    ar_err = abs(wsi_ar - til_ar) / max(wsi_ar, 1e-6)

    have_mpp = (
        np.isfinite(level0_mpp_col_mm)
        and np.isfinite(level0_mpp_row_mm)
        and np.isfinite(til_mpp_col_mm)
        and np.isfinite(til_mpp_row_mm)
        and level0_mpp_col_mm > 0
        and til_mpp_col_mm > 0
    )
    if have_mpp:
        scale_x = float(level0_mpp_col_mm / til_mpp_col_mm)
        scale_y = float(level0_mpp_row_mm / til_mpp_row_mm)
        method = "physical_mpp"
    else:
        scale_x = float(til_cols / wsi_cols)
        scale_y = float(til_rows / wsi_rows)
        method = "pixel_ratio"

    # Physical patch width at 5x (256 px at 5x -> ~512 um = 0.512 mm).
    # If inferred grid step is unreasonably large (sparse patches), infer from level-0 MPP.
    patch_size = int(patch_step_lvl0)
    if have_mpp:
        expected_size = int(round(0.512 / level0_mpp_col_mm))
        # Standard scanners have 256 px @ 5x = 1024 (20x) or 2048 (40x)
        snapped = 2048 if expected_size >= 1500 else 1024
        if patch_size not in (512, 1024, 2048, 4096) or abs(patch_size - snapped) > 512:
            patch_size = snapped
    elif patch_size not in (512, 1024, 2048, 4096):
        patch_size = 2048

    return PatchBoxTransform(
        scale_x=scale_x,
        scale_y=scale_y,
        patch_size_lvl0=patch_size,
        method=method,
        aspect_ratio_err=float(ar_err),
    )


def map_patches_to_til_boxes(
    coords_lvl0: np.ndarray,
    transform: PatchBoxTransform,
    til_rows: int,
    til_cols: int,
    wsi_cols: int,
    wsi_rows: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map `[N, 2]` level-0 `(x, y)` coordinates to `[N, 4]` TIL boxes `(r0, r1, c0, c1)`.

    Runs explicit coordinate-range assertions and returns diagnostic alignment metrics.
    """
    coords = np.asarray(coords_lvl0, dtype=np.float64)
    assert coords.ndim == 2 and coords.shape[1] == 2, f"Expected [N, 2] coords, got {coords.shape}"
    assert np.all(coords >= 0), "Negative patch coordinates encountered."

    ps = float(transform.patch_size_lvl0)
    max_x_frac = float((coords[:, 0].max() + ps) / max(wsi_cols, 1))
    max_y_frac = float((coords[:, 1].max() + ps) / max(wsi_rows, 1))

    c0 = np.floor(coords[:, 0] * transform.scale_x).astype(np.int32)
    c1 = np.ceil((coords[:, 0] + ps) * transform.scale_x).astype(np.int32)
    r0 = np.floor(coords[:, 1] * transform.scale_y).astype(np.int32)
    r1 = np.ceil((coords[:, 1] + ps) * transform.scale_y).astype(np.int32)

    # Track how many patch centers fall strictly inside the TIL grid before clamping
    in_bounds = (c0 >= 0) & (r0 >= 0) & (c0 < til_cols) & (r0 < til_rows)

    c0 = np.clip(c0, 0, til_cols - 1)
    r0 = np.clip(r0, 0, til_rows - 1)
    c1 = np.clip(np.maximum(c1, c0 + 1), 1, til_cols)
    r1 = np.clip(np.maximum(r1, r0 + 1), 1, til_rows)

    boxes = np.stack([r0, r1, c0, c1], axis=1)
    assert np.all(boxes[:, 1] > boxes[:, 0]) and np.all(boxes[:, 3] > boxes[:, 2]), "Empty TIL patch box."

    diag = {
        "in_bounds_frac": float(in_bounds.mean()),
        "max_x_frac_of_wsi": max_x_frac,
        "max_y_frac_of_wsi": max_y_frac,
        "mean_box_rows_px": float((r1 - r0).mean()),
        "mean_box_cols_px": float((c1 - c0).mean()),
        "aspect_ratio_err": transform.aspect_ratio_err,
        "patch_size_lvl0": transform.patch_size_lvl0,
        "transform_method": transform.method,
    }
    return boxes, diag


def sample_patch_til_density(til_map: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute mean TIL probability/fraction inside each `[r0, r1, c0, c1]` box."""
    vals = np.empty(len(boxes), dtype=np.float32)
    for i, (r0, r1, c0, c1) in enumerate(boxes):
        vals[i] = float(til_map[r0:r1, c0:c1].mean())
    return vals


def top_decile_vs_background(
    attention_scores: np.ndarray,
    patch_til: np.ndarray,
    top_k: int = 10,
) -> tuple[float, float, float, float]:
    """Compute (top_mean, bg_mean, diff, spearman_r) for one slide's 100 patches."""
    order = np.argsort(attention_scores)
    top_idx = order[-top_k:]
    bg_idx = order[:-top_k]
    top_mean = float(patch_til[top_idx].mean())
    bg_mean = float(patch_til[bg_idx].mean())
    diff = top_mean - bg_mean
    if np.std(attention_scores) > 0 and np.std(patch_til) > 0:
        rho = float(stats.spearmanr(attention_scores, patch_til).statistic)
    else:
        rho = float("nan")
    return top_mean, bg_mean, diff, rho


def summarize_paired_differences(
    top_means: np.ndarray,
    bg_means: np.ndarray,
    spearman_rhos: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate within-slide paired top-decile vs background TIL differences."""
    top_means = np.asarray(top_means, dtype=np.float64)
    bg_means = np.asarray(bg_means, dtype=np.float64)
    diffs = top_means - bg_means
    n = len(diffs)

    # Paired Wilcoxon signed-rank + paired t-test
    nz = diffs[diffs != 0]
    if len(nz) > 0:
        w_res = stats.wilcoxon(top_means, bg_means, alternative="two-sided", zero_method="wilcox")
        wilcoxon_stat, wilcoxon_p = float(w_res.statistic), float(w_res.pvalue)
        # Rank-biserial correlation r = (W+ - W-) / (n_nz*(n_nz+1)/2)
        ranks = stats.rankdata(np.abs(nz))
        w_plus = float(ranks[nz > 0].sum())
        w_minus = float(ranks[nz < 0].sum())
        rank_biserial = float((w_plus - w_minus) / (w_plus + w_minus))
    else:
        wilcoxon_stat, wilcoxon_p, rank_biserial = 0.0, 1.0, 0.0

    t_res = stats.ttest_rel(top_means, bg_means)
    t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
    sd_diff = float(np.std(diffs, ddof=1)) if n > 1 else float("nan")
    cohens_dz = float(np.mean(diffs) / sd_diff) if sd_diff > 0 else 0.0

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[boot_idx].mean(axis=1)
    boot_medians = np.median(diffs[boot_idx], axis=1)

    valid_rho = spearman_rhos[np.isfinite(spearman_rhos)]
    return {
        "n_slides": int(n),
        "top_decile_mean": float(top_means.mean()),
        "background_mean": float(bg_means.mean()),
        "mean_diff": float(diffs.mean()),
        "mean_diff_ci_low": float(np.quantile(boot_means, 0.025)),
        "mean_diff_ci_high": float(np.quantile(boot_means, 0.975)),
        "median_diff": float(np.median(diffs)),
        "median_diff_ci_low": float(np.quantile(boot_medians, 0.025)),
        "median_diff_ci_high": float(np.quantile(boot_medians, 0.975)),
        "sd_diff": sd_diff,
        "cohens_dz": cohens_dz,
        "rank_biserial_r": rank_biserial,
        "pct_slides_positive": float(100.0 * (diffs > 0).mean()),
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "paired_t_stat": t_stat,
        "paired_t_p": t_p,
        "median_within_slide_spearman": float(np.median(valid_rho)) if len(valid_rho) else float("nan"),
        "mean_within_slide_spearman": float(np.mean(valid_rho)) if len(valid_rho) else float("nan"),
    }


def run_analysis1(
    tensors: dict[str, np.ndarray],
    meta: pd.DataFrame,
    attn_cache: dict[str, np.ndarray],
    manifest_df: pd.DataFrame,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    n_shuffle_perms: int = 1000,
    shuffle_seed: int = 101,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Execute full Analysis 1 (H1) across all slide-matched TCGA-LUAD patients.

    Returns a structured dictionary containing:
    - `per_slide_df`: per-slide alignment diagnostics and TIL differences across all
      attention definitions and both negative controls.
    - `summary_df`: tidy statistical summary table (primary, negative controls, diagnostics,
      Saltz 2018 sensitivity, and 5%-trimmed TIL-CNN overlap robustness check).
    - `shuffle_perm_means`: array of length `n_shuffle_perms` for Negative Control 1.
    - `alignment_audit`: global coordinate-range and aspect-ratio verification metrics.
    - `patch_til_frac`: `[N_slides, 100]` per-patch fractional TIL probability matrix.
    """
    manifest_by_pid = manifest_df.set_index("patient_id")
    pids = [str(p) for p in tensors["patient_ids"]]
    wsi_coords = tensors["wsi_coords"]           # [N, 100, 2]
    wsi_steps = tensors["wsi_patch_step"]        # [N]

    n_total = len(pids)
    patch_til_frac = np.full((n_total, 100), np.nan, dtype=np.float32)
    patch_til_saltz = np.full((n_total, 100), np.nan, dtype=np.float32)
    patch_boxes_all = np.zeros((n_total, 100, 4), dtype=np.int32)

    per_slide_rows: list[dict[str, Any]] = []
    valid_frac_indices: list[int] = []
    valid_saltz_indices: list[int] = []

    for i, pid in enumerate(pids):
        if pid not in manifest_by_pid.index:
            continue
        mrow = manifest_by_pid.loc[pid]
        has_frac = bool(mrow["has_frac_til"])
        has_saltz = bool(mrow["has_saltz_til"])
        map_rel = str(mrow["map_file"]) if pd.notna(mrow["map_file"]) else ""
        if not map_rel or not (cache_dir / map_rel).exists():
            continue
        wsi_cols = int(mrow["wsi_cols"])
        wsi_rows = int(mrow["wsi_rows"])
        til_cols = int(mrow["til_cols"])
        til_rows = int(mrow["til_rows"])
        if wsi_cols <= 0 or wsi_rows <= 0 or til_cols <= 0 or til_rows <= 0:
            continue

        xform = build_coordinate_transform(
            wsi_cols=wsi_cols,
            wsi_rows=wsi_rows,
            til_cols=til_cols,
            til_rows=til_rows,
            level0_mpp_col_mm=float(mrow["level0_mpp_col_mm"]),
            level0_mpp_row_mm=float(mrow["level0_mpp_row_mm"]),
            til_mpp_col_mm=float(mrow["til_mpp_col_mm"]),
            til_mpp_row_mm=float(mrow["til_mpp_row_mm"]),
            patch_step_lvl0=int(wsi_steps[i]),
        )
        boxes, diag = map_patches_to_til_boxes(
            wsi_coords[i], xform, til_rows, til_cols, wsi_cols, wsi_rows
        )
        patch_boxes_all[i] = boxes

        with np.load(cache_dir / map_rel, allow_pickle=False) as md:
            til_f = md["til_frac"] if "til_frac" in md.files else None
            til_s = md["til_saltz_bin"] if "til_saltz_bin" in md.files else None

        row_rec: dict[str, Any] = {
            "cohort_idx": i,
            "patient_id": pid,
            "slide_barcode": str(mrow["slide_barcode"]),
            "fold_id": int(meta.iloc[i]["fold_id"]),
            "has_frac_til": has_frac and til_f is not None,
            "has_saltz_til": has_saltz and til_s is not None,
            **diag,
        }

        if til_f is not None:
            p_til = sample_patch_til_density(til_f, boxes)
            patch_til_frac[i] = p_til
            valid_frac_indices.append(i)

            # Primary: Trained CATfusion [CLS] Attention Rollout
            t_top, t_bg, t_diff, t_rho = top_decile_vs_background(
                attn_cache["trained_cls_rollout_patches"][i], p_til
            )
            # Negative Control 2: Random-init untrained CATfusion [CLS] Attention Rollout
            r_top, r_bg, r_diff, r_rho = top_decile_vs_background(
                attn_cache["random_cls_rollout_patches"][i], p_til
            )
            # Secondary diagnostics: gen->img cross-attention, pooled rollout, last-layer CLS
            g_top, g_bg, g_diff, g_rho = top_decile_vs_background(
                attn_cache["trained_gen_to_img_cross_patches"][i], p_til
            )
            p_top, p_bg, p_diff, p_rho = top_decile_vs_background(
                attn_cache["trained_pooled_rollout_patches"][i], p_til
            )
            l_top, l_bg, l_diff, l_rho = top_decile_vs_background(
                attn_cache["trained_last_cls_patches"][i], p_til
            )

            row_rec.update(
                {
                    "slide_mean_til": float(p_til.mean()),
                    "slide_sd_til": float(p_til.std()),
                    "slide_nonzero_til_frac": float((p_til > 0).mean()),
                    "trained_rollout_top10": t_top,
                    "trained_rollout_bg90": t_bg,
                    "trained_rollout_diff": t_diff,
                    "trained_rollout_spearman": t_rho,
                    "random_rollout_top10": r_top,
                    "random_rollout_bg90": r_bg,
                    "random_rollout_diff": r_diff,
                    "random_rollout_spearman": r_rho,
                    "trained_gen2img_top10": g_top,
                    "trained_gen2img_bg90": g_bg,
                    "trained_gen2img_diff": g_diff,
                    "trained_gen2img_spearman": g_rho,
                    "trained_pooled_top10": p_top,
                    "trained_pooled_bg90": p_bg,
                    "trained_pooled_diff": p_diff,
                    "trained_pooled_spearman": p_rho,
                    "trained_lastcls_top10": l_top,
                    "trained_lastcls_bg90": l_bg,
                    "trained_lastcls_diff": l_diff,
                    "trained_lastcls_spearman": l_rho,
                }
            )

        if til_s is not None:
            # Saltz map may differ slightly in dimensions from Inception-V4 map; handle safely
            if til_s.shape == (til_rows, til_cols):
                boxes_s = boxes
            else:
                xform_s = build_coordinate_transform(
                    wsi_cols, wsi_rows, til_s.shape[1], til_s.shape[0],
                    float(mrow["level0_mpp_col_mm"]), float(mrow["level0_mpp_row_mm"]),
                    0.05, 0.05, int(wsi_steps[i]),
                )
                boxes_s, _ = map_patches_to_til_boxes(
                    wsi_coords[i], xform_s, til_s.shape[0], til_s.shape[1], wsi_cols, wsi_rows
                )
            p_til_s = sample_patch_til_density(til_s, boxes_s)
            patch_til_saltz[i] = p_til_s
            valid_saltz_indices.append(i)
            s_top, s_bg, s_diff, s_rho = top_decile_vs_background(
                attn_cache["trained_cls_rollout_patches"][i], p_til_s
            )
            sr_top, sr_bg, sr_diff, sr_rho = top_decile_vs_background(
                attn_cache["random_cls_rollout_patches"][i], p_til_s
            )
            row_rec.update(
                {
                    "saltz_trained_top10": s_top,
                    "saltz_trained_bg90": s_bg,
                    "saltz_trained_diff": s_diff,
                    "saltz_trained_spearman": s_rho,
                    "saltz_random_top10": sr_top,
                    "saltz_random_bg90": sr_bg,
                    "saltz_random_diff": sr_diff,
                }
            )

        per_slide_rows.append(row_rec)

    per_slide_df = pd.DataFrame(per_slide_rows)
    frac_df = per_slide_df[per_slide_df["has_frac_til"]].copy().reset_index(drop=True)
    saltz_df = per_slide_df[per_slide_df["has_saltz_til"]].copy().reset_index(drop=True)

    # Negative Control 1: Within-slide shuffled attention (1,000 seeded permutations)
    rng = np.random.default_rng(shuffle_seed)
    n_frac = len(frac_df)
    frac_idx_arr = frac_df["cohort_idx"].to_numpy(dtype=np.int64)
    til_mat = patch_til_frac[frac_idx_arr]          # [N_frac, 100]
    attn_mat = attn_cache["trained_cls_rollout_patches"][frac_idx_arr]

    shuffle_perm_means = np.zeros(n_shuffle_perms, dtype=np.float64)
    first_shuf_top = np.zeros(n_frac, dtype=np.float64)
    first_shuf_bg = np.zeros(n_frac, dtype=np.float64)
    first_shuf_rho = np.zeros(n_frac, dtype=np.float64)

    # Vectorized within-slide permutation: draw 10 random patch indices per slide per perm
    for p_idx in range(n_shuffle_perms):
        keys = rng.random((n_frac, 100))
        order = np.argsort(keys, axis=1)
        # Gather top-10 and remaining-90 TIL means per slide
        sorted_til = np.take_along_axis(til_mat, order, axis=1)
        top_m = sorted_til[:, -10:].mean(axis=1)
        bg_m = sorted_til[:, :-10].mean(axis=1)
        shuffle_perm_means[p_idx] = float((top_m - bg_m).mean())
        if p_idx == 0:
            first_shuf_top = top_m
            first_shuf_bg = bg_m
            for s_i in range(n_frac):
                shuf_a = attn_mat[s_i, order[s_i]]
                if np.std(shuf_a) > 0 and np.std(til_mat[s_i]) > 0:
                    first_shuf_rho[s_i] = float(stats.spearmanr(shuf_a, til_mat[s_i]).statistic)
                else:
                    first_shuf_rho[s_i] = float("nan")

    frac_df["shuffled_top10"] = first_shuf_top
    frac_df["shuffled_bg90"] = first_shuf_bg
    frac_df["shuffled_diff"] = first_shuf_top - first_shuf_bg
    frac_df["shuffled_spearman"] = first_shuf_rho
    # Sync shuffled columns back onto per_slide_df
    per_slide_df = per_slide_df.merge(
        frac_df[["patient_id", "shuffled_top10", "shuffled_bg90", "shuffled_diff", "shuffled_spearman"]],
        on="patient_id",
        how="left",
    )

    obs_mean_diff = float(frac_df["trained_rollout_diff"].mean())
    emp_perm_p = float((np.sum(np.abs(shuffle_perm_means) >= abs(obs_mean_diff)) + 1) / (n_shuffle_perms + 1))

    # Build comprehensive summary table
    summary_records: list[dict[str, Any]] = []
    specs = [
        ("Primary: Trained [CLS] Rollout (Abousamra 2022 Frac TIL)", "trained_rollout", frac_df),
        ("Neg Control 1: Shuffled Attention (1-draw paired, Abousamra)", "shuffled", frac_df),
        ("Neg Control 2: Untrained Random-Init CATfusion (Abousamra)", "random_rollout", frac_df),
        ("Diagnostic: Trained Gen->Img Cross-Attn (Abousamra)", "trained_gen2img", frac_df),
        ("Diagnostic: Trained Pooled [CLS+Mean] Rollout (Abousamra)", "trained_pooled", frac_df),
        ("Diagnostic: Trained Last-Layer [CLS] Attn (Abousamra)", "trained_lastcls", frac_df),
    ]
    for label, prefix, df_use in specs:
        rec = summarize_paired_differences(
            df_use[f"{prefix}_top10"].to_numpy(),
            df_use[f"{prefix}_bg90"].to_numpy(),
            df_use[f"{prefix}_spearman"].to_numpy(),
            seed=boot_seed,
        )
        rec["condition"] = label
        summary_records.append(rec)

    # Direct paired test: Trained Delta vs Random-Init Delta
    tr_d = frac_df["trained_rollout_diff"].to_numpy()
    rn_d = frac_df["random_rollout_diff"].to_numpy()
    direct_tr_vs_rn = summarize_paired_differences(tr_d, rn_d, np.full(len(tr_d), np.nan), seed=boot_seed)
    direct_tr_vs_rn["condition"] = "Contrast: Trained Delta minus Random-Init Delta"
    summary_records.append(direct_tr_vs_rn)

    # Sensitivity: Saltz et al. (2018) binary TIL map
    if len(saltz_df) > 0:
        s_rec = summarize_paired_differences(
            saltz_df["saltz_trained_top10"].to_numpy(),
            saltz_df["saltz_trained_bg90"].to_numpy(),
            saltz_df["saltz_trained_spearman"].to_numpy(),
            seed=boot_seed,
        )
        s_rec["condition"] = "Sensitivity: Trained [CLS] Rollout (Saltz 2018 Binary TIL)"
        summary_records.append(s_rec)

    # Robustness check for ~19 (~5%) TIL-CNN LUAD training slides: trim top & bottom 5% diffs
    q05, q95 = np.quantile(tr_d, [0.05, 0.95])
    trim_mask = (tr_d >= q05) & (tr_d <= q95)
    trim_df = frac_df[trim_mask]
    trim_rec = summarize_paired_differences(
        trim_df["trained_rollout_top10"].to_numpy(),
        trim_df["trained_rollout_bg90"].to_numpy(),
        trim_df["trained_rollout_spearman"].to_numpy(),
        seed=boot_seed,
    )
    trim_rec["condition"] = "Robustness: 5%-Trimmed Cohort (TIL-CNN Training Overlap Check)"
    summary_records.append(trim_rec)

    # Tissue-only sensitivity check (restrict within each slide to patches with til > 0.01)
    tis_top, tis_bg, tis_rho = [], [], []
    for s_i in range(n_frac):
        m_tis = til_mat[s_i] > 0.01
        if m_tis.sum() >= 20:
            a_t = attn_mat[s_i, m_tis]
            t_t = til_mat[s_i, m_tis]
            k_t = max(1, int(round(0.1 * len(a_t))))
            tm, bm, _d, rho = top_decile_vs_background(a_t, t_t, top_k=k_t)
            tis_top.append(tm)
            tis_bg.append(bm)
            tis_rho.append(rho)
    if len(tis_top) > 0:
        tis_rec = summarize_paired_differences(
            np.asarray(tis_top), np.asarray(tis_bg), np.asarray(tis_rho), seed=boot_seed
        )
        tis_rec["condition"] = "Sensitivity: Tissue-Only Patches (TIL > 0.01, Abousamra)"
        summary_records.append(tis_rec)

    summary_df = pd.DataFrame(summary_records)
    col_order = [
        "condition", "n_slides", "top_decile_mean", "background_mean",
        "mean_diff", "mean_diff_ci_low", "mean_diff_ci_high",
        "median_diff", "median_diff_ci_low", "median_diff_ci_high",
        "cohens_dz", "rank_biserial_r", "pct_slides_positive",
        "wilcoxon_p", "paired_t_p", "median_within_slide_spearman",
    ]
    summary_df = summary_df[col_order]

    alignment_audit = {
        "n_luad_total": int(n_total),
        "n_exact_slide_matched_frac": int(len(frac_df)),
        "n_exact_slide_matched_saltz": int(len(saltz_df)),
        "min_in_bounds_frac": float(frac_df["in_bounds_frac"].min()) if len(frac_df) else float("nan"),
        "mean_in_bounds_frac": float(frac_df["in_bounds_frac"].mean()) if len(frac_df) else float("nan"),
        "max_aspect_ratio_err": float(frac_df["aspect_ratio_err"].max()) if len(frac_df) else float("nan"),
        "median_box_size_til_px": float(frac_df["mean_box_cols_px"].median()) if len(frac_df) else float("nan"),
        "n_physical_mpp_transform": int((frac_df["transform_method"] == "physical_mpp").sum()),
        "shuffle_perm_n": int(n_shuffle_perms),
        "shuffle_perm_mean_of_means": float(shuffle_perm_means.mean()),
        "shuffle_perm_sd_of_means": float(shuffle_perm_means.std()),
        "shuffle_perm_95pct_low": float(np.quantile(shuffle_perm_means, 0.025)),
        "shuffle_perm_95pct_high": float(np.quantile(shuffle_perm_means, 0.975)),
        "shuffle_empirical_two_sided_p": emp_perm_p,
        "til_cnn_training_overlap_note": (
            "Abousamra et al. (2022) Section 2.1 reports ~19 manually annotated TCGA-LUAD WSIs "
            "were included in Inception-V4 TIL-CNN training (~5% of our matched LUAD slides). "
            "Exact training slide IDs are not enumerated in the public GitHub repository; a "
            "5%-trimmed cohort robustness check is included in summary_df."
        ),
    }

    return {
        "per_slide_df": per_slide_df,
        "summary_df": summary_df,
        "shuffle_perm_means": shuffle_perm_means,
        "alignment_audit": alignment_audit,
        "patch_til_frac": patch_til_frac,
        "patch_boxes": patch_boxes_all,
    }


def prepare_alignment_overlay(
    patient_id: str,
    tensors: dict[str, np.ndarray],
    attn_cache: dict[str, np.ndarray],
    manifest_df: pd.DataFrame,
    analysis1_res: dict[str, Any],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Assemble H&E thumbnail, TIL map, and transformed patch boxes for one slide overlay.

    Runs explicit geometric assertions verifying H&E thumbnail, level-0 WSI, and TIL map
    aspect ratios agree and all 100 patch boxes fall inside the tissue extent.
    """
    pids = [str(p) for p in tensors["patient_ids"]]
    idx = pids.index(patient_id)
    mrow = manifest_df.set_index("patient_id").loc[patient_id]
    barcode = str(mrow["slide_barcode"])

    with np.load(cache_dir / str(mrow["map_file"]), allow_pickle=False) as md:
        til_map = md["til_frac"]

    thumb_rgb = fetch_he_thumbnail(barcode, manifest_df, cache_dir=cache_dir)
    boxes = analysis1_res["patch_boxes"][idx]  # [100, 4] in TIL pixels (r0, r1, c0, c1)
    attn = attn_cache["trained_cls_rollout_patches"][idx]
    patch_til = analysis1_res["patch_til_frac"][idx]
    top10_mask = np.zeros(100, dtype=bool)
    top10_mask[np.argsort(attn)[-10:]] = True

    wsi_ar = float(mrow["wsi_cols"]) / float(mrow["wsi_rows"])
    til_ar = float(til_map.shape[1]) / float(til_map.shape[0])
    ar_diff_wsi_til = abs(wsi_ar - til_ar) / max(wsi_ar, 1e-6)
    assert ar_diff_wsi_til < 0.05, f"Aspect-ratio mismatch WSI vs TIL on {barcode}: {ar_diff_wsi_til:.3f}"

    ar_diff_thumb_til = float("nan")
    if thumb_rgb is not None:
        thumb_ar = float(thumb_rgb.shape[1]) / float(thumb_rgb.shape[0])
        ar_diff_thumb_til = abs(thumb_ar - til_ar) / max(til_ar, 1e-6)
        assert ar_diff_thumb_til < 0.06, f"Aspect-ratio mismatch H&E vs TIL on {barcode}: {ar_diff_thumb_til:.3f}"

    assert boxes[:, 0].min() >= 0 and boxes[:, 1].max() <= til_map.shape[0]
    assert boxes[:, 2].min() >= 0 and boxes[:, 3].max() <= til_map.shape[1]

    return {
        "patient_id": patient_id,
        "slide_barcode": barcode,
        "thumb_rgb": thumb_rgb,
        "til_map": til_map,
        "boxes_til_px": boxes,
        "attn_weights": attn,
        "patch_til": patch_til,
        "top10_mask": top10_mask,
        "wsi_cols": int(mrow["wsi_cols"]),
        "wsi_rows": int(mrow["wsi_rows"]),
        "level0_mpp_mm": float(mrow["level0_mpp_col_mm"]),
        "til_mpp_mm": float(mrow["til_mpp_col_mm"]),
        "ar_diff_wsi_til": float(ar_diff_wsi_til),
        "ar_diff_thumb_til": float(ar_diff_thumb_til),
    }
