"""Build the thin orchestration notebook `notebooks/catfusion_immune_interpretability.ipynb`.

All narrative/interpretive cells are intentionally left as `TODO(alexia): ...` placeholders
to maintain the academic integrity boundary; every analysis cell imports cleanly from
`immune_interpretability`, prints diagnostics/controls as first-class visible outputs,
displays Figures 1-3 inline, and emits the consolidated machine-readable provenance table.
"""

from __future__ import annotations

import json
from pathlib import Path


_CELL_COUNTER = 0


def _next_id() -> str:
    global _CELL_COUNTER
    _CELL_COUNTER += 1
    return f"catfusion-cell-{_CELL_COUNTER:02d}"


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": _next_id(),
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "id": _next_id(),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def build_notebook(out_path: Path) -> Path:
    """Write `notebooks/catfusion_immune_interpretability.ipynb`."""
    cells = [
        _md(
            """
# CATfusion Immune Interpretability on TCGA-LUAD

Thin orchestration notebook executing all three immune-interpretability analyses (H1, H2, H3) in pure JAX/Flax (zero PyTorch dependency):
1. **Analysis 1 (H1):** Slide-level attention alignment with external TIL density maps (`TCGA-SBU-TIL-Maps`, Abousamra et al. 2022; sensitivity check with Saltz et al. 2018), two negative controls, and visual coordinate-alignment overlay → **Figure 1**.
2. **Analysis 2 (H2):** Native genomic-arm modality/window attention diagnostic (Part 2A) + end-to-end JAX Integrated Gradients through frozen `TabAE -> CATfusion` tested against expression-mean and variance-matched backgrounds across 5 immune and 3 non-immune control gene sets (Part 2B) → **Figure 2**.
3. **Analysis 3 (H3):** Identical 5-fold CV comparison against the prior TCGA-LUAD immune-signature Cox baseline (`immune_baseline/`) on PFI (primary) and OS (sensitivity), characterization of discordant extremes, stratified fusion-gain test, and 3-level tracing of three example patients → **Figure 3**.
4. **Provenance:** Machine-readable provenance export (`provenance.json`, `provenance.tsv`, and inline table).

> **Cache note:** Heavy preprocessing, converted JAX checkpoints, TIL maps, attention rollout, and Integrated Gradients are cached under `data/immune_interpretability/cache/` with explicit version invalidation (`CACHE_VERSION` / `force=True`). Re-running from cache completes in under 1 minute on Apple Silicon or CPU.
"""
        ),
        _code(
            """
from pathlib import Path
import json
import sys
import warnings

import jax
import flax
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

warnings.filterwarnings("ignore", category=FutureWarning)

# Ensure repository root is importable regardless of notebook launch directory
REPO_ROOT = Path.cwd().resolve()
if not (REPO_ROOT / "immune_interpretability").exists():
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from immune_interpretability.data_fetch import (
    CACHE_VERSION,
    DEFAULT_CACHE_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RESULTS_DIR,
    build_idc_til_cache,
    build_luad_cohort_cache,
    build_xena_luad_cache,
    load_luad_cohort_cache,
)
from immune_interpretability.checkpoints import (
    convert_and_cache_checkpoints,
    verify_jax_conversion_parity,
)
from immune_interpretability.attention import (
    RANDOM_CONTROL_SEED,
    extract_and_cache_luad_attention,
    load_luad_attention_cache,
)
from immune_interpretability.gene_sets import (
    get_curated_gene_sets,
    register_gene_set_provenance,
)
from immune_interpretability.analysis1_slides import (
    prepare_alignment_overlay,
    run_analysis1,
)
from immune_interpretability.analysis2_genomics import (
    compute_and_cache_integrated_gradients,
    load_rna_ig_cache,
    run_analysis2,
)
from immune_interpretability.analysis3_divergence import run_analysis3
from immune_interpretability.figures import plot_figure1, plot_figure2, plot_figure3
from immune_interpretability.provenance import ProvenanceRegistry, default_core_records

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

CACHE_DIR = DEFAULT_CACHE_DIR
RESULTS_DIR = DEFAULT_RESULTS_DIR
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

FORCE_REBUILD = False  # Explicit cache invalidation flag (never time-based)

print(f"Repository root : {REPO_ROOT}")
print(f"Cache version   : {CACHE_VERSION} (force={FORCE_REBUILD})")
print(f"JAX version     : {jax.__version__} | backend={jax.default_backend()} | devices={jax.devices()}")
print(f"Flax version    : {flax.__version__}")
print(f"PyTorch imported: {'torch' in sys.modules}")
"""
        ),
        _md(
            """
## Section 0 — Data Cache, Pure-JAX Checkpoint Conversion & Parity Verification

Loads compact LUAD cohort caches (building them once if absent), verifies 1-to-1 PyTorch→JAX conversion parity for both `TabAE` and `CATfusion` across all 386 TCGA-LUAD patients (each evaluated strictly with its held-out fold checkpoint), and loads/extracts all CATfusion attention maps.
"""
        ),
        _code(
            """
# Ensure all cached artefacts exist (no-op when already built for CACHE_VERSION)
if not (CACHE_DIR / "luad_cohort_tensors.npz").exists() or FORCE_REBUILD:
    build_luad_cohort_cache(raw_dir=DEFAULT_RAW_DIR, cache_dir=CACHE_DIR, force=FORCE_REBUILD)
if not (CACHE_DIR / "xena_luad_gene_stats.tsv").exists() or FORCE_REBUILD:
    build_xena_luad_cache(raw_dir=DEFAULT_RAW_DIR, cache_dir=CACHE_DIR, force=FORCE_REBUILD)
if not (CACHE_DIR / "jax_checkpoints" / "catfusion_fold0.npz").exists() or FORCE_REBUILD:
    convert_and_cache_checkpoints(raw_dir=DEFAULT_RAW_DIR, cache_dir=CACHE_DIR, force=FORCE_REBUILD)
if not (CACHE_DIR / "til_slide_manifest.tsv").exists() or FORCE_REBUILD:
    build_idc_til_cache(cache_dir=CACHE_DIR, force=FORCE_REBUILD)

tensors, meta = load_luad_cohort_cache(CACHE_DIR)
xena_stats_df = pd.read_csv(CACHE_DIR / "xena_luad_gene_stats.tsv", sep="\\t")
xena_imm18_df = pd.read_csv(CACHE_DIR / "xena_luad_immune18.tsv", sep="\\t")
til_manifest_df = pd.read_csv(CACHE_DIR / "til_slide_manifest.tsv", sep="\\t")

# Verify pure-JAX numerical parity against PyTorch reference predictions & TabAE features
parity_path = TAB_DIR / "jax_conversion_parity.json"
if parity_path.exists() and not FORCE_REBUILD:
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
else:
    parity = verify_jax_conversion_parity(tensors, cache_dir=CACHE_DIR)
    parity_path.write_text(json.dumps(parity, indent=2) + "\\n", encoding="utf-8")

display(pd.DataFrame([parity]))
assert parity["tabae_max_abs_diff"] < 1e-3, f"TabAE parity failed: {parity}"
assert parity["catfusion_oof_pearson_r"] > 0.9999, f"CATfusion parity failed: {parity}"

# Extract / load trained (held-out fold) & random-init CATfusion attention caches
extract_and_cache_luad_attention(tensors, cache_dir=CACHE_DIR, force=FORCE_REBUILD, random_seed=RANDOM_CONTROL_SEED)
attn_cache = load_luad_attention_cache(CACHE_DIR)
print(
    f"Loaded LUAD cohort: N={len(meta)} patients | PFI events={int(meta['PFI'].sum())} | "
    f"OS deaths={int(meta['OS'].sum())} | exact slide-matched Frac TIL={int(til_manifest_df['has_frac_til'].sum())}"
)
"""
        ),
        _md(
            """
## Section 1 — Analysis 1 (Tests H1): Slide-Level Attention vs. External TIL Density

Tests whether CATfusion's within-slide top-decile (top 10 of 100) attention patches fall in lymphocyte-denser regions than the remaining 90 background patches on Abousamra et al. (2022) `TCGA-SBU-TIL-Maps`, alongside:
- **Negative Control 1:** Within-slide shuffled attention (`1,000` seeded permutations, `seed=101`).
- **Negative Control 2:** Randomly initialized untrained CATfusion attention (`seed=2026`).
- **Diagnostics & Sensitivity:** `Gen→Img` cross-attention, pooled `[CLS+mean]` rollout, last-layer `[CLS]` attention, Saltz et al. (2018) binary TIL maps, and 5%-trimmed cohort check for the ~19 LUAD slides included in TIL-CNN training.
"""
        ),
        _code(
            """
a1 = run_analysis1(
    tensors=tensors,
    meta=meta,
    attn_cache=attn_cache,
    manifest_df=til_manifest_df,
    cache_dir=CACHE_DIR,
    n_shuffle_perms=1000,
    shuffle_seed=101,
    boot_seed=42,
)

# Save Analysis 1 diagnostic and summary tables
a1["summary_df"].to_csv(TAB_DIR / "analysis1_summary.tsv", sep="\\t", index=False)
a1["per_slide_df"].to_csv(TAB_DIR / "analysis1_per_slide.tsv", sep="\\t", index=False)
(TAB_DIR / "analysis1_alignment_audit.json").write_text(
    json.dumps(a1["alignment_audit"], indent=2) + "\\n", encoding="utf-8"
)

print("=== Analysis 1 Coordinate Alignment & Control Audit ===")
display(pd.DataFrame([a1["alignment_audit"]]).T.rename(columns={0: "value"}))

print("=== Analysis 1 Paired TIL Density Results (Primary, Negative Controls & Diagnostics) ===")
display(a1["summary_df"])

# Pick a representative slide near the cohort median-to-upper TIL range with clean H&E thumbnail
frac_slides = a1["per_slide_df"][a1["per_slide_df"]["has_frac_til"]].copy()
med_til = frac_slides["slide_mean_til"].median()
rep_candidates = frac_slides[
    (frac_slides["slide_mean_til"] >= med_til)
    & (frac_slides["slide_sd_til"] >= frac_slides["slide_sd_til"].quantile(0.5))
    & (frac_slides["in_bounds_frac"] == 1.0)
].sort_values("trained_rollout_diff", ascending=False)
# Choose a slide close to the 75th percentile of diff (representative, not an extreme cherry-pick)
rep_pid = str(rep_candidates.iloc[len(rep_candidates) // 4]["patient_id"])
overlay_fig1 = prepare_alignment_overlay(rep_pid, tensors, attn_cache, til_manifest_df, a1, cache_dir=CACHE_DIR)
print(
    f"Visual alignment slide: {overlay_fig1['slide_barcode']} | "
    f"WSI={overlay_fig1['wsi_cols']}x{overlay_fig1['wsi_rows']} px | "
    f"TIL={overlay_fig1['til_map'].shape[1]}x{overlay_fig1['til_map'].shape[0]} px | "
    f"AR err (WSI vs TIL)={overlay_fig1['ar_diff_wsi_til']:.4f} | "
    f"AR err (H&E vs TIL)={overlay_fig1['ar_diff_thumb_til']:.4f}"
)

fig1_paths = plot_figure1(a1, overlay_fig1, FIG_DIR)
print("Saved Figure 1:", {k: str(v.relative_to(REPO_ROOT)) for k, v in fig1_paths.items()})
display(Image(filename=str(fig1_paths["png"]), width=980))
"""
        ),
        _md(
            """
> `TODO(alexia)`: Write interpretation of Analysis 1 and Figure 1 (evaluate H1 against both negative controls, coordinate alignment check, TIL-CNN training overlap caveat, and `Gen->Img` diagnostic).
"""
        ),
        _md(
            """
## Section 2 — Analysis 2 (Tests H2): Genomic-Arm Architecture Diagnostic & Gene-Level Integrated Gradients

Executes Option C:
- **Part 2A:** Reports CATfusion's native genomic-arm token granularity (54 TabAE tokens across 5 omics; 10 RNA-seq windows of 1,024 CV-ranked genes each) and modality/window attention weights.
- **Part 2B:** Computes end-to-end Integrated Gradients (Sundararajan et al. 2017, exact 2-point Gauss-Legendre quadrature verified at Pearson $r = 0.99993$ vs. 8-step midpoint IG, zero baseline = standardized window mean) through frozen `TabAE -> CATfusion` across all 386 LUAD patients, and tests enrichment across **5 immune gene sets** and **3 non-immune discriminating control sets** against **2,000 TCGA-LUAD expression-mean and variance-matched null sets** (verified via KS balance tests), with BH-FDR across all 8 sets and an untrained random-init CATfusion negative control.
"""
        ),
        _code(
            """
gene_sets = get_curated_gene_sets(CACHE_DIR)
compute_and_cache_integrated_gradients(
    tensors=tensors,
    cache_dir=CACHE_DIR,
    n_steps=2,
    batch_size=8,
    force=FORCE_REBUILD,
    random_seed=RANDOM_CONTROL_SEED,
)
ig_cache = load_rna_ig_cache(CACHE_DIR)

a2 = run_analysis2(
    tensors=tensors,
    attn_cache=attn_cache,
    ig_cache=ig_cache,
    xena_stats_df=xena_stats_df,
    gene_sets=gene_sets,
    n_null=2000,
    seed=2026,
)

# Save Analysis 2 tables
a2["coverage_df"].to_csv(TAB_DIR / "analysis2_gene_set_coverage.tsv", sep="\\t", index=False)
a2["modality_df"].to_csv(TAB_DIR / "analysis2_native_modality_attention.tsv", sep="\\t", index=False)
a2["rna_window_df"].to_csv(TAB_DIR / "analysis2_native_rna_windows.tsv", sep="\\t", index=False)
a2["trained_enrichment_df"].to_csv(TAB_DIR / "analysis2_ig_enrichment_trained.tsv", sep="\\t", index=False)
a2["random_enrichment_df"].to_csv(TAB_DIR / "analysis2_ig_enrichment_random_ctrl.tsv", sep="\\t", index=False)
a2["gxi_enrichment_df"].to_csv(TAB_DIR / "analysis2_gxi_enrichment_check.tsv", sep="\\t", index=False)
a2["matching_balance_df"].to_csv(TAB_DIR / "analysis2_matched_bg_balance.tsv", sep="\\t", index=False)
a2["gene_table_df"].to_csv(TAB_DIR / "analysis2_gene_attributions.tsv", sep="\\t", index=False)
(TAB_DIR / "analysis2_ig_diagnostics.json").write_text(
    json.dumps(a2["ig_diagnostics"], indent=2) + "\\n", encoding="utf-8"
)

print("=== Part 2A: Global Modality Mass Split & Native 54-Token Attention ===")
display(a2["global_split_df"])
display(a2["modality_df"])
display(a2["rna_window_df"][["rna_window", "cv_rank_range", "trained_cls_rollout_mean", "random_cls_rollout_mean", "n_all_immune_genes", "n_all_control_genes"]])

print("=== Curated Gene-Set Coverage in CATfusion's 10,240 High-CV RNA Genes ===")
display(a2["coverage_df"])

print("=== Part 2B: Integrated Gradients Diagnostics & Matched-Background KS Balance ===")
display(pd.DataFrame([a2["ig_diagnostics"]]).T.rename(columns={0: "value"}))
display(a2["matching_balance_df"])

print("=== Part 2B: Matched-Background Gene-Set Enrichment (Trained CATfusion) ===")
display(a2["trained_enrichment_df"])

print("=== Negative Control: Matched-Background Enrichment (Untrained Random-Init CATfusion) ===")
display(a2["random_enrichment_df"][["set_id", "display_name", "group", "fold_enrichment", "z_score", "empirical_p", "fdr_q"]])

print("=== Top 15 Individual Curated Genes by Mean |IG| ===")
display(a2["gene_table_df"][a2["gene_table_df"]["curated_sets"] != ""].head(15))

fig2_paths = plot_figure2(a2, FIG_DIR)
print("Saved Figure 2:", {k: str(v.relative_to(REPO_ROOT)) for k, v in fig2_paths.items()})
display(Image(filename=str(fig2_paths["png"]), width=980))
"""
        ),
        _md(
            """
> `TODO(alexia)`: Write interpretation of Analysis 2 and Figure 2 (evaluate H2, contrast immune vs. non-immune control enrichment, discuss CV pre-filtering exclusion of core MHC-I genes, and connect TLS/cDC1 findings to Mattiuz et al. 2024).
"""
        ),
        _md(
            """
## Section 3 — Analysis 3 (Tests H3): CATfusion vs. Immune-Signature Cox Baseline & Patient Tracing

Refits the prior `immune_baseline` Cox models strictly inside **CATfusion's exact 5-fold CV splits** (with fold-strict z-scoring from raw Xena TPM) on **PFI (primary)** and **OS (sensitivity)** across complete-case TCGA-LUAD patients, statistically characterizes discordant extremes, tests whether an immune or clinical-stage stratum exists where the immune baseline suffices, and traces three concrete example patients across all three biological levels.
"""
        ),
        _code(
            """
a3 = run_analysis3(
    meta=meta,
    xena_imm18_df=xena_imm18_df,
    analysis1_per_slide_df=a1["per_slide_df"],
    analysis2_pat_ig_df=a2["patient_pathway_ig_df"],
    n_boot=2000,
    seed=42,
    discordance_tail_frac=0.15,
)

# Save Analysis 3 tables & unified patient master table
a3["patient_master_df"].to_csv(TAB_DIR / "patient_master_table.tsv", sep="\\t", index=False)
a3["comparison_df"].to_csv(TAB_DIR / "analysis3_identical_fold_cindex.tsv", sep="\\t", index=False)
a3["discordance_char_df"].to_csv(TAB_DIR / "analysis3_discordant_extremes.tsv", sep="\\t", index=False)
a3["strata_df"].to_csv(TAB_DIR / "analysis3_stratified_fusion_gain.tsv", sep="\\t", index=False)
a3["examples_df"].to_csv(TAB_DIR / "analysis3_traced_patients.tsv", sep="\\t", index=False)
(TAB_DIR / "analysis3_cohort_audit.json").write_text(
    json.dumps(a3["cohort_audit"], indent=2) + "\\n", encoding="utf-8"
)

print("=== Analysis 3 Cohort Audit & Prior Baseline Reproducibility ===")
print(json.dumps(a3["cohort_audit"], indent=2))

print("=== Identical 5-Fold CV Comparison: CATfusion vs. Immune-Signature Cox Baseline (PFI & OS) ===")
display(a3["comparison_df"])

print("=== Statistical Characterization of Discordant Extremes (Top/Bottom 15% Disagreement) ===")
display(a3["discordance_char_df"])

print("=== Stratified Fusion-Gain Test Across Stage, Immune-Hot/Cold, and WSI TIL Strata ===")
display(a3["strata_df"])

print("=== Three Traced Example Patients (Slide -> Cell Infiltration -> Gene Programmes -> Outcome) ===")
trace_cols = [
    "case_role", "patient_id", "slide_barcode", "fold_id", "age", "stage",
    "PFI", "PFI.time", "OS", "OS.time",
    "catfusion_rank_pct", "imm_cox_pfi_rank_pct", "rank_disagreement",
    "slide_mean_til", "trained_rollout_top10", "trained_rollout_diff",
    "sig_cDC1", "sig_Cytolytic", "sig_TLS", "sig_MHC-I", "sig_Treg",
]
display(a3["examples_df"][[c for c in trace_cols if c in a3["examples_df"].columns]])

# Fetch overlays for the 3 traced example patients and render Figure 3
ex_overlays = [
    prepare_alignment_overlay(str(pid), tensors, attn_cache, til_manifest_df, a1, cache_dir=CACHE_DIR)
    for pid in a3["examples_df"]["patient_id"].tolist()
]
fig3_paths = plot_figure3(a3, ex_overlays, FIG_DIR)
print("Saved Figure 3:", {k: str(v.relative_to(REPO_ROOT)) for k, v in fig3_paths.items()})
display(Image(filename=str(fig3_paths["png"]), width=980))
"""
        ),
        _md(
            """
> `TODO(alexia)`: Write interpretation of Analysis 3 and Figure 3 (evaluate H3, discuss discordant patient phenotypes, whether any immune/stage stratum shows the immune baseline suffices, and trace the three concrete example patients across tissue, cell, and molecular levels).
"""
        ),
        _md(
            """
## Section 4 — Consolidated Provenance Table

Registers every external dataset, checkpoint, TIL map, curated gene set, published method, and threshold used across Analyses 1–3, exports `results/immune_interpretability/provenance.json` and `provenance.tsv`, and prints the consolidated Markdown table below.
"""
        ),
        _code(
            """
registry = ProvenanceRegistry(default_core_records())
register_gene_set_provenance(registry, gene_sets)
prov_json, prov_tsv = registry.save(RESULTS_DIR)
print(f"Exported provenance -> {prov_json.relative_to(REPO_ROOT)}, {prov_tsv.relative_to(REPO_ROOT)} ({len(registry.records())} records)")
display(Markdown(registry.to_markdown()))
"""
        ),
        _md(
            """
> `TODO(alexia)`: Draft final synthesis connecting H1, H2, and H3 to the IL18106 assignment narrative, public-facing article, concept map, and learning-outcome appendix.
"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    target = repo / "notebooks" / "catfusion_immune_interpretability.ipynb"
    build_notebook(target)
    print(f"Built notebook: {target}")
