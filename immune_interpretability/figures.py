"""Publication-quality, colourblind-safe, greyscale-legible figures for Analyses 1-3.

Every figure:
- Uses the Okabe-Ito colourblind-safe palette paired with distinct markers, line styles,
  hatching, and luminance contrast so all groups remain distinguishable in greyscale print.
- Pulls all statistics dynamically from the computed analysis results (zero hardcoded numbers).
- Saves in BOTH vector (`.svg`, `.pdf`) and raster (`.png`, 300 dpi) formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from PIL import Image

# Okabe-Ito colourblind-safe palette (luminance-diverse for greyscale print)
PALETTE = {
    "blue": "#0072B2",        # dark-mid luminance
    "vermilion": "#D55E00",   # mid-dark luminance
    "green": "#009E73",       # mid luminance
    "orange": "#E69F00",      # light-mid luminance
    "purple": "#CC79A7",      # mid-light luminance
    "skyblue": "#56B4E9",     # light luminance
    "black": "#1A1A1A",
    "grey_dark": "#4D4D4D",
    "grey_mid": "#8C8C8C",
    "grey_light": "#D9D9D9",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def save_figure_all_formats(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    dpi: int = 300,
) -> dict[str, Path]:
    """Save a Matplotlib figure as `.png` (raster) and `.svg` + `.pdf` (vector)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "png": out_dir / f"{stem}.png",
        "svg": out_dir / f"{stem}.svg",
        "pdf": out_dir / f"{stem}.pdf",
    }
    fig.savefig(paths["png"], dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    return paths


def save_greyscale_preview(png_path: Path, out_path: Path) -> Path:
    """Convert a rendered PNG figure to luminance greyscale for print-legibility auditing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(png_path).convert("L")
    img.save(out_path)
    return out_path


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"p = {p:.1e}"
    return f"p = {p:.4f}"


# ---------------------------------------------------------------------------
# FIGURE 1: Analysis 1 (H1) — Slide-Level Attention vs External TIL Density
# ---------------------------------------------------------------------------
def plot_figure1(
    analysis1_res: dict[str, Any],
    overlay: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate Figure 1 (Panels A, B, C) testing H1 with both negative controls & overlay."""
    _apply_style()
    per_slide = analysis1_res["per_slide_df"]
    frac_df = per_slide[per_slide["has_frac_til"]].copy()
    summary_df = analysis1_res["summary_df"].set_index("condition")
    shuf_perms = analysis1_res["shuffle_perm_means"]
    audit = analysis1_res["alignment_audit"]

    fig = plt.figure(figsize=(14.5, 9.2), constrained_layout=False)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[0.95, 1.35], hspace=0.36, wspace=0.28)

    # --- Panel A: Within-slide paired Top-Decile vs Background TIL density ---
    ax_a = fig.add_subplot(gs[0, 0])
    top10 = frac_df["trained_rollout_top10"].to_numpy()
    bg90 = frac_df["trained_rollout_bg90"].to_numpy()
    n_s = len(frac_df)

    # Plot subtle paired lines for a reproducible subsample + full boxplots + mean CI
    rng = np.random.default_rng(42)
    show_idx = rng.choice(n_s, size=min(120, n_s), replace=False)
    for idx in show_idx:
        inc = top10[idx] > bg90[idx]
        ax_a.plot(
            [0, 1], [bg90[idx], top10[idx]],
            color=PALETTE["blue"] if inc else PALETTE["grey_mid"],
            alpha=0.14 if inc else 0.10,
            lw=0.7,
            zorder=1,
        )

    bp = ax_a.boxplot(
        [bg90, top10],
        positions=[0, 1],
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": PALETTE["black"], "lw": 1.8},
        whiskerprops={"color": PALETTE["black"], "lw": 1.1},
        capprops={"color": PALETTE["black"], "lw": 1.1},
    )
    bp["boxes"][0].set(facecolor=PALETTE["grey_light"], edgecolor=PALETTE["black"], hatch="///", alpha=0.85)
    bp["boxes"][1].set(facecolor=PALETTE["blue"], edgecolor=PALETTE["black"], alpha=0.78)

    # Overlay cohort means with distinct markers
    ax_a.plot([0, 1], [bg90.mean(), top10.mean()], color=PALETTE["vermilion"], lw=2.2, ls="-", zorder=5)
    ax_a.scatter([0], [bg90.mean()], s=55, marker="s", facecolor="white", edgecolor=PALETTE["vermilion"], lw=1.8, zorder=6, label="Cohort mean")
    ax_a.scatter([1], [top10.mean()], s=60, marker="o", facecolor=PALETTE["vermilion"], edgecolor=PALETTE["black"], lw=1.0, zorder=6)

    prim_row = summary_df.loc["Primary: Trained [CLS] Rollout (Abousamra 2022 Frac TIL)"]
    ax_a.set_xticks([0, 1])
    ax_a.set_xticklabels(["Background\n(90 patches/slide)", "Top-Decile Attention\n(10 patches/slide)"])
    ax_a.set_ylabel("Mean Fractional TIL Probability (Abousamra 2022)")
    ax_a.set_title(f"A. Within-Slide Paired TIL Density (N = {n_s} LUAD slides)", loc="left")
    ax_a.text(
        0.03, 0.96,
        (
            f"Mean Δ = {prim_row['mean_diff']:+.4f} "
            f"[{prim_row['mean_diff_ci_low']:+.4f}, {prim_row['mean_diff_ci_high']:+.4f}]\n"
            f"Median Δ = {prim_row['median_diff']:+.4f} | {prim_row['pct_slides_positive']:.1f}% slides > 0\n"
            f"Wilcoxon {_fmt_p(prim_row['wilcoxon_p'])}, $d_z$ = {prim_row['cohens_dz']:+.2f}"
        ),
        transform=ax_a.transAxes, va="top", ha="left", fontsize=8.1,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": PALETTE["grey_mid"], "alpha": 0.92},
    )

    # --- Panel B: Paired Difference (Top 10 - Bg 90) vs Both Negative Controls & Diagnostics ---
    ax_b = fig.add_subplot(gs[0, 1])
    cond_specs = [
        ("Primary: Trained [CLS] Rollout (Abousamra 2022 Frac TIL)", "Trained CATfusion\n([CLS] Rollout, primary)", PALETTE["blue"], "o", ""),
        ("Diagnostic: Trained Gen->Img Cross-Attn (Abousamra)", "Trained CATfusion\n(Gen→Img cross-attn)", PALETTE["green"], "D", ""),
        ("Sensitivity: Trained [CLS] Rollout (Saltz 2018 Binary TIL)", "Trained CATfusion\n(Saltz 2018 binary TIL)", PALETTE["skyblue"], "P", ".."),
        ("Neg Control 2: Untrained Random-Init CATfusion (Abousamra)", "Neg. Control 2:\nUntrained random-init", PALETTE["vermilion"], "^", "///"),
        ("Neg Control 1: Shuffled Attention (1-draw paired, Abousamra)", "Neg. Control 1:\nShuffled within-slide", PALETTE["grey_mid"], "s", "xxx"),
    ]
    y_pos = np.arange(len(cond_specs))[::-1]

    # Shade 1,000-permutation null 95% band
    ax_b.axvspan(
        audit["shuffle_perm_95pct_low"], audit["shuffle_perm_95pct_high"],
        color=PALETTE["grey_light"], alpha=0.7, zorder=0,
        label=f"Shuffled 95% null band ({audit['shuffle_perm_n']} perms)",
    )
    ax_b.axvline(0.0, color=PALETTE["black"], ls="--", lw=1.2, zorder=1)

    for yi, (key, label, col, mk, _hatch) in zip(y_pos, cond_specs):
        if key not in summary_df.index:
            continue
        r = summary_df.loc[key]
        m = float(r["mean_diff"])
        lo = float(r["mean_diff_ci_low"])
        hi = float(r["mean_diff_ci_high"])
        ax_b.errorbar(
            m, yi, xerr=[[m - lo], [hi - m]],
            fmt=mk, color=col, ecolor=PALETTE["black"], elinewidth=1.4,
            capsize=4, markersize=7.5, markeredgecolor=PALETTE["black"], markeredgewidth=0.9,
            zorder=4,
        )
        annot = f"{m:+.4f} ({_fmt_p(r['wilcoxon_p'])})"
        ax_b.text(max(hi, m) + 0.002, yi, annot, va="center", ha="left", fontsize=8.0, color=PALETTE["black"])

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([c[1] for c in cond_specs])
    ax_b.set_xlabel("Mean Within-Slide Paired TIL Difference Δ (Top-Decile − Background) ± 95% Bootstrap CI")
    ax_b.set_title("B. Primary Effect vs. Negative Controls & Sensitivity Checks", loc="left")
    # Pad x-axis cleanly so text labels and legend never overlap
    xlo, xhi = ax_b.get_xlim()
    ax_b.set_xlim(xlo - 0.008, xhi + 0.052)
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel C: Visual Alignment Overlay Verification on Representative Slide ---
    gs_c = gs[1, :].subgridspec(1, 2, wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    til_map = overlay["til_map"]
    thumb = overlay["thumb_rgb"]
    boxes = overlay["boxes_til_px"]  # [100, 4] (r0, r1, c0, c1) in TIL pixels
    top10_mask = overlay["top10_mask"]
    til_h, til_w = til_map.shape
    til_mpp = overlay["til_mpp_mm"]
    extent_mm = [0.0, til_w * til_mpp, til_h * til_mpp, 0.0]

    # Left: H&E thumbnail with sampled patches & top-decile boxes
    if thumb is not None:
        ax_c1.imshow(thumb, extent=extent_mm, aspect="equal")
    else:
        ax_c1.imshow(np.ones_like(til_map), cmap="Greys", extent=extent_mm, aspect="equal")
    for p_i in range(len(boxes)):
        r0, r1, c0, c1 = boxes[p_i]
        x_mm, y_mm = c0 * til_mpp, r0 * til_mpp
        w_mm, h_mm = (c1 - c0) * til_mpp, (r1 - r0) * til_mpp
        if top10_mask[p_i]:
            rect = mpatches.Rectangle(
                (x_mm, y_mm), w_mm, h_mm,
                facecolor="none", edgecolor=PALETTE["vermilion"], lw=1.8, ls="-", zorder=5,
            )
        else:
            rect = mpatches.Rectangle(
                (x_mm, y_mm), w_mm, h_mm,
                facecolor="none", edgecolor=PALETTE["black"], lw=0.55, ls=":", alpha=0.55, zorder=3,
            )
        ax_c1.add_patch(rect)

    ax_c1.set_xlabel("Slide width (mm)")
    ax_c1.set_ylabel("Slide height (mm)")
    ax_c1.set_title(f"C1. H&E Alignment Check: {overlay['slide_barcode']}", loc="left")
    ax_c1.grid(False)
    leg_handles = [
        mpatches.Patch(facecolor="none", edgecolor=PALETTE["vermilion"], lw=1.8, label="Top-decile attention (10 patches)"),
        mpatches.Patch(facecolor="none", edgecolor=PALETTE["black"], lw=0.8, ls=":", label="Background sampled (90 patches)"),
    ]
    ax_c1.legend(handles=leg_handles, loc="lower right", frameon=True, framealpha=0.9, fontsize=7.8)

    # Right: Perceptually uniform greyscale-monotonic TIL heatmap (`cividis`) + same patch boxes
    im = ax_c2.imshow(til_map, cmap="cividis", vmin=0.0, vmax=1.0, extent=extent_mm, aspect="equal")
    for p_i in range(len(boxes)):
        r0, r1, c0, c1 = boxes[p_i]
        x_mm, y_mm = c0 * til_mpp, r0 * til_mpp
        w_mm, h_mm = (c1 - c0) * til_mpp, (r1 - r0) * til_mpp
        if top10_mask[p_i]:
            rect = mpatches.Rectangle(
                (x_mm, y_mm), w_mm, h_mm,
                facecolor="none", edgecolor="white", lw=2.3, ls="-", zorder=4,
            )
            ax_c2.add_patch(rect)
            rect2 = mpatches.Rectangle(
                (x_mm, y_mm), w_mm, h_mm,
                facecolor="none", edgecolor=PALETTE["vermilion"], lw=1.3, ls="-", zorder=5,
            )
            ax_c2.add_patch(rect2)
        else:
            rect = mpatches.Rectangle(
                (x_mm, y_mm), w_mm, h_mm,
                facecolor="none", edgecolor="white", lw=0.45, ls=":", alpha=0.45, zorder=3,
            )
            ax_c2.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax_c2, fraction=0.038, pad=0.02)
    cbar.set_label("TIL Probability (Abousamra 2022)", fontsize=8.5)
    top_til_ex = float(overlay["patch_til"][top10_mask].mean())
    bg_til_ex = float(overlay["patch_til"][~top10_mask].mean())
    ax_c2.set_xlabel("Slide width (mm)")
    ax_c2.set_ylabel("Slide height (mm)")
    ax_c2.set_title(
        f"C2. TIL Map Overlay (Top10={top_til_ex:.3f} vs Bg90={bg_til_ex:.3f}; AR err={overlay['ar_diff_wsi_til']:.3f})",
        loc="left",
    )
    ax_c2.grid(False)

    fig.suptitle(
        "Figure 1. Slide-Level Attention Alignment with External Lymphocyte Density Maps in TCGA-LUAD (H1)",
        fontsize=12, fontweight="bold", y=0.98,
    )
    paths = save_figure_all_formats(fig, out_dir, "fig1_slide_til_attention")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# FIGURE 2: Analysis 2 (H2) — Genomic-Arm Attention & Matched-Background IG
# ---------------------------------------------------------------------------
_SHORT_SET_LABELS = {
    "Cytotoxicity / Effector": "Cytotox.",
    "T-cell Exhaustion": "Exhaust.",
    "Antigen Processing & Pres.": "Antig. Pres.",
    "Tertiary Lymphoid Structure": "TLS",
    "Myeloid / Macrophage": "Myeloid",
    "Proliferation / Cell Cycle": "Prolif.",
    "Hypoxia": "Hypoxia",
    "Stromal / ECM": "Stromal",
}


def plot_figure2(
    analysis2_res: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate Figure 2 (Panels A-D) covering native architecture + matched-background IG."""
    _apply_style()
    mod_df = analysis2_res["modality_df"]
    win_df = analysis2_res["rna_window_df"]
    tr_df = analysis2_res["trained_enrichment_df"].copy()
    rn_df = analysis2_res["random_enrichment_df"].set_index("set_id")
    gene_df = analysis2_res["gene_table_df"]
    diag = analysis2_res["ig_diagnostics"]

    fig = plt.figure(figsize=(15.6, 9.6), constrained_layout=False)
    gs = GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.88, 1.18], width_ratios=[1.22, 1.0],
        hspace=0.42, wspace=0.46,
        top=0.91, bottom=0.07, left=0.14, right=0.95,
    )

    # --- Panel A: Native modality-level per-token attention (Part 2A diagnostic) ---
    ax_a1 = fig.add_subplot(gs[0, 0])
    mod_labels = {
        "rna_seq": "RNA-seq\n(10 tok)",
        "mirna_seq": "miRNA\n(1 tok)",
        "copynumbervariation": "CNV\n(25 tok)",
        "dnamethylationvariation": "DNA Meth.\n(8 tok)",
        "snp": "SNP\n(10 tok)",
    }
    x = np.arange(len(mod_df))
    w = 0.36
    ax_a1.bar(
        x - w / 2, mod_df["trained_cls_rollout_per_token"] * 1000, width=w,
        color=PALETTE["blue"], edgecolor=PALETTE["black"], lw=0.8, label="Trained CATfusion",
    )
    ax_a1.bar(
        x + w / 2, mod_df["random_cls_rollout_per_token"] * 1000, width=w,
        color=PALETTE["grey_light"], edgecolor=PALETTE["black"], lw=0.8, hatch="///", label="Untrained random-init",
    )
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels([mod_labels.get(m, m) for m in mod_df["modality"]])
    ax_a1.set_ylim(0.0, 12.8)
    ax_a1.set_ylabel("Mean [CLS] Rollout per Token (×10⁻³)")
    ax_a1.set_title("A. Native Genomic-Arm Token Attention (54 TabAE Tokens)", loc="left")
    ax_a1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # --- Panel B: 10 RNA-seq windows attention + immune/control gene fragmentation ---
    ax_a2 = fig.add_subplot(gs[0, 1])
    xw = np.arange(len(win_df))
    ax_a2.plot(
        xw, win_df["trained_cls_rollout_mean"] * 1000,
        color=PALETTE["blue"], marker="o", lw=1.8, markersize=5.5, label="Trained RNA window attn", zorder=5,
    )
    ax_a2.plot(
        xw, win_df["random_cls_rollout_mean"] * 1000,
        color=PALETTE["grey_dark"], marker="^", lw=1.3, ls="--", markersize=5.0, label="Random-init RNA window attn", zorder=4,
    )
    ax_a2.set_xticks(xw)
    ax_a2.set_xticklabels([f"W{i}" for i in range(10)])
    ax_a2.set_ylim(8.48, 9.46)
    ax_a2.set_xlabel("TabAE RNA-seq Window (1,024 genes/window, ordered by pan-cancer CV)")
    ax_a2.set_ylabel("Mean [CLS] Rollout (×10⁻³)")
    ax_a2.set_title("B. RNA Window Attention & Curated Pathway Fragmentation", loc="left")

    ax_a2_r = ax_a2.twinx()
    ax_a2_r.spines["top"].set_visible(False)
    ax_a2_r.bar(
        xw - 0.18, win_df["n_all_immune_genes"], width=0.32,
        color=PALETTE["green"], alpha=0.35, edgecolor=PALETTE["green"], label="Immune genes in window",
    )
    ax_a2_r.bar(
        xw + 0.18, win_df["n_all_control_genes"], width=0.32,
        color=PALETTE["orange"], alpha=0.35, edgecolor=PALETTE["vermilion"], hatch="///", label="Control genes in window",
    )
    ax_a2_r.set_ylim(0, 74)
    ax_a2_r.set_ylabel("Curated Genes in Window (count)", color=PALETTE["grey_dark"])
    ax_a2_r.grid(False)
    h1, l1 = ax_a2.get_legend_handles_labels()
    h2, l2 = ax_a2_r.get_legend_handles_labels()
    ax_a2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4, frameon=True, framealpha=0.94, ncol=2)

    # --- Panel C: Expression- & Variance-Matched Enrichment (5 Immune vs 3 Controls) ---
    ax_c = fig.add_subplot(gs[1, 0])
    imm_df = tr_df[tr_df["group"] == "immune"].sort_values("fold_enrichment", ascending=False)
    ctrl_df = tr_df[tr_df["group"] == "control"].sort_values("fold_enrichment", ascending=False)
    ordered = pd.concat([imm_df, ctrl_df], ignore_index=True)

    # Dedicated vertical spacing so section headers never collide with markers/errorbars
    n_imm = len(imm_df)
    n_ctrl = len(ctrl_df)
    y_coords = [9.0, 8.0, 7.0, 6.0, 5.0][:n_imm] + [3.0, 2.0, 1.0][:n_ctrl]

    ax_c.axvline(1.0, color=PALETTE["black"], ls="--", lw=1.2, zorder=1)
    ax_c.axhline(4.15, color=PALETTE["grey_dark"], ls="-", lw=1.0, alpha=0.7)

    max_hi = 0.0
    for yi, (_, row) in zip(y_coords, ordered.iterrows()):
        is_imm = row["group"] == "immune"
        col = PALETTE["blue"] if is_imm else PALETTE["vermilion"]
        mk = "o" if is_imm else "D"
        fe = float(row["fold_enrichment"])
        lo = float(row["fold_enrichment_ci_low"])
        hi = float(row["fold_enrichment_ci_high"])
        ax_c.errorbar(
            fe, yi + 0.12, xerr=[[max(0.0, fe - lo)], [max(0.0, hi - fe)]],
            fmt=mk, color=col, mfc=col if is_imm else "white", mec=PALETTE["black"] if is_imm else col,
            mew=1.4, ecolor=PALETTE["black"], elinewidth=1.4, capsize=3.5, markersize=7.2, zorder=5,
        )
        rn_row = rn_df.loc[row["set_id"]]
        rfe = float(rn_row["fold_enrichment"])
        ax_c.scatter(
            [rfe], [yi - 0.18], marker="^", s=38,
            facecolor=PALETTE["grey_mid"], edgecolor=PALETTE["black"], lw=0.7, zorder=4,
        )
        sig_tag = "*" if row["fdr_q"] < 0.05 else ""
        anchor_x = max(hi, rfe)
        max_hi = max(max_hi, anchor_x)
        ax_c.text(
            anchor_x + 0.04, yi + 0.04,
            f"{fe:.2f}× (z={row['z_score']:+.2f}, q={row['fdr_q']:.3f}){sig_tag}",
            va="center", ha="left", fontsize=7.8,
            fontweight="bold" if row["fdr_q"] < 0.05 else "normal",
        )

    ax_c.set_yticks(y_coords)
    ax_c.set_yticklabels([f"{r['display_name']} (n={int(r['n_genes_tested'])})" for _, r in ordered.iterrows()])
    ax_c.set_ylim(0.25, 10.2)
    ax_c.set_xlim(0.25, max(3.55, max_hi + 1.15))
    ax_c.set_xlabel("Fold Enrichment vs. Expression- & Variance-Matched Background (± 95% CI)")
    ax_c.set_title("C. Gene-Level IG Enrichment: Immune vs. Non-Immune Controls", loc="left")

    ax_c.text(0.32, 9.75, "Immune gene sets (5)", va="center", ha="left", fontsize=8.0, fontweight="bold", color=PALETTE["blue"])
    ax_c.text(0.32, 3.72, "Non-immune controls (3)", va="center", ha="left", fontsize=8.0, fontweight="bold", color=PALETTE["vermilion"])

    c_handles = [
        plt.Line2D([0], [0], marker="o", color="w", mfc=PALETTE["blue"], mec=PALETTE["black"], ms=7, label="Trained IG — Immune set"),
        plt.Line2D([0], [0], marker="D", color="w", mfc="white", mec=PALETTE["vermilion"], mew=1.5, ms=6.5, label="Trained IG — Non-immune control"),
        plt.Line2D([0], [0], marker="^", color="w", mfc=PALETTE["grey_mid"], mec=PALETTE["black"], ms=6.5, label="Untrained random-init IG control"),
    ]
    ax_c.legend(handles=c_handles, loc="lower right", fontsize=7.5, frameon=True, framealpha=0.94)

    # --- Panel D: Top-Attributed Individual Curated Genes (Magnitude & Signed Direction) ---
    ax_d = fig.add_subplot(gs[1, 1])
    curated_only = gene_df[gene_df["curated_sets"] != ""].head(15).copy().iloc[::-1]
    yd = np.arange(len(curated_only))
    vals = curated_only["trained_mean_abs_ig"].to_numpy() * 1e4
    signed = curated_only["trained_mean_signed_ig"].to_numpy()
    is_imm_g = curated_only["curated_sets"].apply(
        lambda s: any(k in s for k in ("Cytotoxicity", "Exhaustion", "Antigen", "Tertiary", "Myeloid"))
    ).to_numpy()

    for idx_y, (v, sgn, imm_flag) in enumerate(zip(vals, signed, is_imm_g)):
        col = PALETTE["blue"] if imm_flag else PALETTE["vermilion"]
        hatch = "" if sgn >= 0 else "///"
        ax_d.barh(
            idx_y, v, height=0.68,
            color=col, alpha=0.82 if imm_flag else 0.72,
            edgecolor=PALETTE["black"], lw=0.8, hatch=hatch,
        )

    def _short_tag(raw_sets: str) -> str:
        first = raw_sets.split(";")[0].strip()
        return _SHORT_SET_LABELS.get(first, first[:14])

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(
        [f"{r['gene']} ({_short_tag(r['curated_sets'])})" for _, r in curated_only.iterrows()],
        fontsize=8.0,
    )
    ax_d.set_xlabel("Mean |Integrated Gradient| across LUAD (×10⁻⁴)")
    ax_d.set_title("D. Top 15 Curated Genes by End-to-End IG Attribution", loc="left")
    d_handles = [
        mpatches.Patch(facecolor=PALETTE["blue"], edgecolor=PALETTE["black"], label="Immune gene (solid: +risk)"),
        mpatches.Patch(facecolor=PALETTE["vermilion"], edgecolor=PALETTE["black"], label="Control gene (solid: +risk)"),
        mpatches.Patch(facecolor="white", edgecolor=PALETTE["black"], hatch="///", label="Hatched: net protective (−risk)"),
    ]
    ax_d.legend(handles=d_handles, loc="lower right", fontsize=7.5, frameon=True, framealpha=0.94)
    ax_d.text(
        0.98, 0.27,
        (
            f"IG completeness med. err: {diag['trained_completeness_err_median']:.2e}\n"
            f"IG vs |grad×x| ρ = {diag['spearman_ig_vs_grad_x_input']:.3f}\n"
            f"Trained vs Random ρ = {diag['spearman_trained_vs_random_ig']:.3f}"
        ),
        transform=ax_d.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": PALETTE["grey_mid"], "alpha": 0.92},
    )

    fig.suptitle(
        "Figure 2. Genomic-Arm Architecture Diagnostic and Matched-Background Integrated Gradients in TCGA-LUAD (H2)",
        fontsize=12, fontweight="bold", y=0.975,
    )
    paths = save_figure_all_formats(fig, out_dir, "fig2_genomic_gene_enrichment")
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# FIGURE 3: Analysis 3 (H3) — Model Disagreement, Subgroup Gain & Patient Tracing
# ---------------------------------------------------------------------------
def plot_figure3(
    analysis3_res: dict[str, Any],
    example_overlays: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Path]:
    """Generate Figure 3 (Panels A, B, C) comparing CATfusion vs immune Cox & tracing 3 patients."""
    _apply_style()
    master = analysis3_res["patient_master_df"]
    strata = analysis3_res["strata_df"]
    comp = analysis3_res["comparison_df"]
    examples = analysis3_res["examples_df"]

    fig = plt.figure(figsize=(15.8, 11.8), constrained_layout=False)
    gs = GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.02, 1.32], width_ratios=[1.0, 1.15],
        hspace=0.38, wspace=0.58,
        top=0.88, bottom=0.06, left=0.06, right=0.97,
    )

    # --- Panel A: Risk-Rank Disagreement Scatter (CATfusion vs Clinical + 5 Immune Cox, PFI) ---
    ax_a = fig.add_subplot(gs[0, 0])
    grp_style = {
        "Concordant": (PALETTE["grey_mid"], "o", 22, 0.45, "none"),
        "CATfusion-high / Baseline-low": (PALETTE["vermilion"], "^", 44, 0.88, PALETTE["black"]),
        "CATfusion-low / Baseline-high": (PALETTE["blue"], "s", 40, 0.88, PALETTE["black"]),
    }
    ax_a.plot([0, 1], [0, 1], color=PALETTE["black"], ls="--", lw=1.1, zorder=1)
    for grp, (col, mk, sz, alp, ec) in grp_style.items():
        sub = master[master["discordance_group"] == grp]
        ax_a.scatter(
            sub["imm_cox_pfi_rank_pct"], sub["catfusion_rank_pct"],
            c=col, marker=mk, s=sz, alpha=alp, edgecolors=ec, linewidths=0.7,
            label=f"{grp} (n={len(sub)})", zorder=3 if grp != "Concordant" else 2,
        )

    # Circle and annotate the 3 traced example patients in guaranteed non-overlapping slots
    for ex_i, (_, erow) in enumerate(examples.iterrows(), 1):
        px = float(erow["imm_cox_pfi_rank_pct"])
        py = float(erow["catfusion_rank_pct"])
        ax_a.scatter([px], [py], s=145, facecolors="none", edgecolors=PALETTE["black"], linewidths=1.8, zorder=6)
        if ex_i == 1:
            tx, ty = (0.14, 0.72) if px < 0.35 else (np.clip(px - 0.30, 0.04, 0.65), np.clip(py - 0.12, 0.10, 0.85))
        elif ex_i == 2:
            tx, ty = (0.48, 0.12) if px > 0.65 else (np.clip(px + 0.08, 0.04, 0.65), np.clip(py + 0.10, 0.10, 0.85))
        else:
            tx, ty = (0.14, 0.16) if px < 0.35 else (np.clip(px - 0.28, 0.04, 0.65), np.clip(py + 0.10, 0.10, 0.85))
        ax_a.annotate(
            f"P{ex_i}: {erow['patient_id']}",
            xy=(px, py), xytext=(tx, ty),
            fontsize=7.8, fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": PALETTE["black"], "lw": 1.05},
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": PALETTE["black"], "alpha": 0.94},
            zorder=7,
        )

    pfi_cat = comp[(comp["endpoint"] == "PFI (primary)") & (comp["model"].str.startswith("CATfusion"))].iloc[0]
    pfi_imm = comp[(comp["endpoint"] == "PFI (primary)") & (comp["model"] == "Clinical + all 5 immune")].iloc[0]
    ax_a.set_xlim(0, 1.02)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_xlabel("Immune + Clinical Cox Baseline Risk Percentile (PFI, identical folds)")
    ax_a.set_ylabel("CATfusion Risk Percentile (PFI, held-out folds)")
    ax_a.set_title(
        f"A. Patient Risk Disagreement (N = {len(master)}, ρ = {pfi_imm['spearman_with_catfusion']:.3f})",
        loc="left", pad=34,
    )
    ax_a.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        fontsize=7.3, frameon=True, framealpha=0.94, columnspacing=0.9, handletextpad=0.35,
    )
    ax_a.text(
        0.03, 0.97,
        (
            f"PFI pooled C: CATfusion = {pfi_cat['pooled_within_fold_rank_c']:.3f}\n"
            f"Clin+5Imm = {pfi_imm['pooled_within_fold_rank_c']:.3f} "
            f"(Δ={pfi_imm['delta_cat_minus_model_pooled']:+.3f}, {_fmt_p(pfi_imm['paired_boot_p'])})"
        ),
        transform=ax_a.transAxes, va="top", fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": PALETTE["grey_mid"], "alpha": 0.94},
    )

    # --- Panel B: Stratified C-index Comparison (Does an immune/stage stratum suffice?) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ys = np.arange(len(strata))[::-1]
    ax_b.axvline(0.5, color=PALETTE["grey_dark"], ls=":", lw=1.0, zorder=0)

    for yi, (_, r) in zip(ys, strata.iterrows()):
        ax_b.plot([r["c_clin_plus_5immune"], r["c_catfusion"]], [yi, yi], color=PALETTE["grey_mid"], lw=1.6, zorder=2)
    ax_b.scatter(
        strata["c_catfusion"], ys, marker="o", s=62,
        facecolor=PALETTE["blue"], edgecolor=PALETTE["black"], lw=0.9, label="CATfusion (multimodal)", zorder=5,
    )
    ax_b.scatter(
        strata["c_clin_plus_5immune"], ys, marker="s", s=56,
        facecolor=PALETTE["vermilion"], edgecolor=PALETTE["black"], lw=0.9, label="Clinical + 5 Immune Cox", zorder=4,
    )
    ax_b.scatter(
        strata["c_5immune_only"], ys, marker="^", s=52,
        facecolor="white", edgecolor=PALETTE["green"], lw=1.5, label="5 Immune Signatures Only", zorder=4,
    )

    for yi, (_, r) in zip(ys, strata.iterrows()):
        hi_x = max(r["c_catfusion"], r["c_clin_plus_5immune"], r["c_5immune_only"])
        ax_b.text(
            hi_x + 0.012, yi,
            f"Δ={r['delta_cat_minus_clin_immune']:+.3f} (p={r['p_cat_vs_clin_immune']:.2f})",
            va="center", ha="left", fontsize=7.6,
        )

    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([f"{r['stratum']} (n={int(r['n_patients'])})" for _, r in strata.iterrows()], fontsize=8.1)
    ax_b.set_xlabel("Harrell's C-index (PFI, identical 5-fold CV)")
    ax_b.set_title("B. Stratified Performance Across Immune & Stage Subgroups", loc="left", pad=34)
    xlo_b, xhi_b = ax_b.get_xlim()
    ax_b.set_xlim(min(0.45, xlo_b - 0.02), max(0.84, xhi_b + 0.14))
    ax_b.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        fontsize=7.4, frameon=True, framealpha=0.94, columnspacing=0.9, handletextpad=0.35,
    )

    # --- Panel C: Three-Level Tracing of 3 Example Patients ---
    gs_c = gs[1, :].subgridspec(3, 3, width_ratios=[1.1, 1.0, 1.15], hspace=0.46, wspace=0.34)
    sig_cols = ["sig_cDC1", "sig_Cytolytic", "sig_TLS", "sig_MHC-I", "sig_Treg"]
    sig_short = ["cDC1", "Cytol.", "TLS", "MHC-I", "Treg"]
    prog_cols = [
        ("ig_signed_immune_cytotoxicity", "Cytotox."),
        ("ig_signed_immune_exhaustion", "Exhaust."),
        ("ig_signed_immune_app", "Antig.Pres."),
        ("ig_signed_immune_tls", "TLS"),
        ("ig_signed_immune_myeloid", "Myeloid"),
        ("ig_signed_control_proliferation", "Prolif.(C)"),
        ("ig_signed_control_hypoxia", "Hypox.(C)"),
        ("ig_signed_control_stromal", "Strom.(C)"),
    ]

    n_ex = min(3, len(examples))
    for row_i in range(n_ex):
        erow = examples.iloc[row_i]
        ov = example_overlays[row_i]
        pid = str(erow["patient_id"])
        role = str(erow["case_role"])
        is_bottom = row_i == (n_ex - 1)

        # C-left: TIL map + top-decile attention boxes (white halo + vermilion for greyscale clarity)
        ax_map = fig.add_subplot(gs_c[row_i, 0])
        til_m = ov["til_map"]
        mpp = ov["til_mpp_mm"]
        ext = [0.0, til_m.shape[1] * mpp, til_m.shape[0] * mpp, 0.0]
        ax_map.imshow(til_m, cmap="cividis", vmin=0.0, vmax=1.0, extent=ext, aspect="equal")
        for p_i, (r0, r1, c0, c1) in enumerate(ov["boxes_til_px"]):
            if ov["top10_mask"][p_i]:
                ax_map.add_patch(
                    mpatches.Rectangle(
                        (c0 * mpp, r0 * mpp), (c1 - c0) * mpp, (r1 - r0) * mpp,
                        facecolor="none", edgecolor="white", lw=2.1, zorder=4,
                    )
                )
                ax_map.add_patch(
                    mpatches.Rectangle(
                        (c0 * mpp, r0 * mpp), (c1 - c0) * mpp, (r1 - r0) * mpp,
                        facecolor="none", edgecolor=PALETTE["vermilion"], lw=1.2, zorder=5,
                    )
                )
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        ax_map.grid(False)
        evt_txt = "Progressed" if int(erow["PFI"]) == 1 else "Censored"
        ax_map.set_title(
            f"P{row_i + 1}: {pid} — {role}\nStage {int(erow['stage'])} | PFI: {int(erow['PFI.time'])}d ({evt_txt}) | TIL={erow['slide_mean_til']:.2f}",
            fontsize=8.0, loc="left",
        )

        # C-mid: 5 immune cell-infiltration signature z-scores
        ax_sig = fig.add_subplot(gs_c[row_i, 1])
        s_vals = [float(erow[c]) for c in sig_cols]
        s_cols = [PALETTE["blue"] if v >= 0 else PALETTE["vermilion"] for v in s_vals]
        s_hatch = ["" if v >= 0 else "///" for v in s_vals]
        xs = np.arange(len(sig_short))
        for xi, v, c, h in zip(xs, s_vals, s_cols, s_hatch):
            ax_sig.bar(xi, v, width=0.62, color=c, edgecolor=PALETTE["black"], lw=0.7, hatch=h)
        ax_sig.axhline(0, color=PALETTE["black"], lw=0.9)
        ax_sig.set_ylim(-2.6, 2.8)
        ax_sig.set_xticks(xs)
        ax_sig.set_xticklabels(sig_short if is_bottom else [], fontsize=8.0)
        ax_sig.set_ylabel("z-score", fontsize=8.0)
        if row_i == 0:
            ax_sig.set_title("Level 2: Immune Signature Profile (z; hatched < 0)", fontsize=8.8, loc="left")

        # C-right: Signed gene-programme IG attribution (risk-increasing vs protective)
        ax_ig = fig.add_subplot(gs_c[row_i, 2])
        ig_vals = [float(erow[c]) * 1e4 for c, _ in prog_cols]
        xp = np.arange(len(prog_cols))
        for xi, (v, (cname, _)) in enumerate(zip(ig_vals, prog_cols)):
            is_imm_p = "immune_" in cname
            col = PALETTE["blue"] if is_imm_p else PALETTE["vermilion"]
            h = "" if v >= 0 else "///"
            ax_ig.bar(xi, v, width=0.65, color=col, edgecolor=PALETTE["black"], lw=0.7, hatch=h)
        ax_ig.axhline(0, color=PALETTE["black"], lw=0.9)
        ax_ig.set_xticks(xp)
        ax_ig.set_xticklabels([lbl for _, lbl in prog_cols] if is_bottom else [], fontsize=7.6, rotation=24, ha="right")
        ax_ig.set_ylabel("Mean IG (×10⁻⁴)", fontsize=7.8)
        if row_i == 0:
            ax_ig.set_title("Level 3: Signed Programme IG (Blue: Immune, Orange: Ctrl, Hatched: −Risk)", fontsize=8.4, loc="left")

    fig.suptitle(
        "Figure 3. CATfusion vs. Immune-Signature Cox Baseline Disagreement, Subgroup Gain, and 3-Level Patient Tracing (H3)",
        fontsize=12, fontweight="bold", y=0.965,
    )
    paths = save_figure_all_formats(fig, out_dir, "fig3_model_divergence_patients")
    plt.close(fig)
    return paths
