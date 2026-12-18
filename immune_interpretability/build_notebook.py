"""Build the thin orchestration notebook `notebooks/catfusion_immune_interpretability.ipynb`.

All four narrative/interpretive cells (Cells 07, 10, 13, 16) contain the completed
mechanistic interpretations of Analyses 1–3 and the final synthesis; every analysis cell imports cleanly from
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
### Interpretation of Analysis 1 and Figure 1 (Verdict on H1: Partially Supported / Nuanced)

**How we know (verification and controls before conclusions).** Before interpreting any attention map on whole-slide images (WSIs), we audited coordinate geometry and benchmarked CATfusion's held-out fold attention against two negative controls and three sensitivity checks. All `386/386` TCGA-LUAD patients matched by exact slide barcode to the Abousamra et al. (2022) Inception-V4 fractional TIL probability maps (`doi:10.3389/fonc.2021.806603`, 50×50 µm grid, CC BY 4.0) and `385/386` matched the Saltz et al. (2018) binary TIL maps (`doi:10.1016/j.celrep.2018.03.086`). Mapping CTransPath 5× patch coordinates (`IUCompPath/TRACE`; Wang et al., 2022) via exact level-0 DICOM `PixelSpacing` headers from NCI Imaging Data Commons (Fedorov et al., 2023, `doi:10.1148/rg.230180`) placed `100.0%` of patches strictly in-bounds across all 386 slides (maximum WSI-vs-TIL aspect-ratio error `0.0091`; median projected box `11.29` TIL pixels). Visual overlay verification on a representative non-cherry-picked slide (`TCGA-55-8208-01Z-00-DX1`, `77,698 × 62,157 px` WSI vs. `391 × 313 px` TIL grid, aspect-ratio error `0.0007`, H&E-vs-TIL error `0.0006`; **Figure 1C1–C2**) confirms that top-decile attention boxes land cleanly on lymphocyte-rich tumor-stroma interfaces (`Top-10 TIL = 0.359` vs. `Bg-90 = 0.260`) rather than glass background or tissue artifacts.

**What the primary test and negative controls show.** Using multi-layer residual-graph Attention Rollout from `[CLS]` across all 12 transformer blocks (Abnar & Zuidema, 2020, `doi:10.18653/v1/2020.acl-main.385`), CATfusion's top-decile patches (`10/100` per slide) exhibit higher fractional TIL probability than the remaining 90 background patches on `72.5%` of slides (`0.1970` vs. `0.1598`; paired mean `Δ = +0.0372`, 95% CI `[+0.0293, +0.0450]`, median `Δ = +0.0283`, Cohen's `d_z = +0.47`, rank-biserial `r = +0.54`, Wilcoxon `p = 4.23e-20`, median within-slide Spearman `ρ = +0.308`; **Figure 1A**). Both negative controls decisively separate from the trained model (**Figure 1B**):
1. *Negative Control 1 (within-slide shuffled attention):* 1-draw `Δ = -0.0012` (`p = 0.493`), with a 1,000-permutation 95% null band of `[-0.0046, +0.0047]` (empirical two-sided `p = 0.0010`), ruling out patch-sampling or spatial-grid bias.
2. *Negative Control 2 (untrained random-init CATfusion, `seed=2026`):* `Δ = -0.0683` (95% CI `[-0.0778, -0.0588]`, `p = 1.24e-39`, only `17.9%` of slides > 0). Mechanistically, CTransPath 5× embeddings already separate dense cellular/stromal morphologies from sparser alveolar or necrotic regions by feature norm and direction, so random Q/K projections systematically default *away* from lymphocyte-rich patches. Pan-cancer Cox training reverses that `-0.0683` architectural prior into `+0.0372`, yielding a paired contrast `Trained Δ − Random Δ = +0.1055` (95% CI `[+0.0927, +0.1177]`, `88.1%` of slides > 0, `d_z = +0.85`, Wilcoxon `p = 1.88e-47`).

**Sensitivity checks, mechanism, and why H1 is only partially supported.** Four diagnostics explain *how* this signal arises and prevent overstating it:
- *Not a glass-background artifact or TIL-CNN training leak:* Restricting strictly to tissue patches (`TIL > 0.01`, `N = 386`) retains the positive shift (`Δ = +0.0309`, `d_z = +0.38`, `p = 1.76e-13`). Because Abousamra et al. (2022, Section 2.1) trained Inception-V4 using ~19 manually annotated TCGA-LUAD WSIs (~5% of our slides), trimming the extreme 5% (`N = 346`) tests training-overlap leverage and actually *increases* standardized effect size (`Δ = +0.0331`, `d_z = +0.65`, `p = 2.87e-24`).
- *Continuous probability vs. binary lymphocyte-cluster disagreement:* On Saltz et al. (2018) binary TIL maps (`N = 385`), the paired shift turns slightly negative (`Δ = -0.0043`, 95% CI `[-0.0069, -0.0017]`, `p = 1.22e-6`). Saltz's harder binary threshold isolates dense core lymphoid aggregates, whereas Abousamra's continuous probability captures graded peri-tumoral and stromal-border lymphocytic infiltration—the exact spatial interface where Bargmann et al. (2025, `doi:10.1002/eji.70060`) show CD8⁺ T cells accumulate without necessarily controlling tumor growth.
- *Layer routing mechanism:* Pooled `[CLS+Mean]` rollout reproduces the primary shift (`Δ = +0.0375`, `p = 3.05e-20`), whereas **`Gen→Img` cross-attention (`Δ = -0.0470`, `p = 8.61e-32`)** and **last-layer `[CLS]` alone (`Δ = -0.0318`, `p = 2.43e-16`)** are negative. Thus, TIL prioritization is *not* driven by genomic tokens querying lymphocyte-rich image patches in the two early cross-attention blocks; it emerges through multi-layer joint self-attention mixing over CTransPath visual features.
- *Epistemic boundary:* Attention rollout quantifies correlational token routing, not causal feature reliance; moreover, a `+0.0372` fractional-TIL lift is statistically overwhelming (`p = 4.23e-20`) yet practically modest. **H1 is therefore partially supported / nuanced**: training genuinely shifts slide-level attention toward graded TIL-rich tumor-stroma regions relative to both null and untrained baselines, but with modest magnitude, sensitivity to TIL map thresholding, and no cross-modal genomic-to-TIL guidance.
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
### Interpretation of Analysis 2 and Figure 2 (Verdict on H2: Rejected)

**Part 2A — Architectural bottleneck and native 54-token diagnostic.** Before computing gene-level attributions, we audited CATfusion's native genomic-arm representation. Globally, trained `[CLS]` rollout splits `53.24%` of attention mass onto the 100 WSI patches, `46.20%` onto the 54 genomic tokens, and `0.56%` onto `[CLS]` itself—nearly indistinguishable from the untrained random-init control (`51.66% / 47.72% / 0.62%`). Across the 54 frozen `TabAE` tokens (`10` RNA-seq, `1` miRNA, `25` CNV, `8` DNA methylation, `10` SNP), trained `[CLS]` rollout is **completely flat** (`0.008554–0.008556` per token, `SD ≤ 1.3e-5`), and `Img→Gen` cross-attention collapses to uniform `1/54 = 0.01852` (`0.01851–0.01852` across all five modalities and all ten RNA windows `W0–W9`; **Figure 2A–B**). Mechanistically, two design choices explain this collapse: (i) CATfusion's official optimizer applies heavy Adam weight decay (`wd = 0.7`, `lr = 1e-5`, 50 epochs; `REPLICATION.md` F7), shrinking genomic query/key projections toward zero and pushing softmax attention to uniform entropy; and (ii) each RNA token compresses `1,024` consecutive pan-cancer coefficient-of-variation (CV)-ranked genes inside a frozen masked autoencoder (`TabAE`). Because curated biological pathways are shattered across `5–10` CV-ranked windows (e.g., Tertiary Lymphoid Structure spans 8 windows; Antigen Processing & Presentation and Myeloid Activation span all 10; **Figure 2B**), native token attention cannot selectively attend to any coherent immune pathway.

**Structural blinding by pan-cancer CV pre-filtering.** Auditing gene coverage across CATfusion's `10,240` top-CV pan-cancer RNA genes (`EBPlusPlusAdjustPANCAN`, Hoadley et al., 2018, `doi:10.1016/j.cell.2018.03.022`) reveals severe biology-blind preprocessing loss:
- All **5 core MHC Class I genes** from our prior TCGA-LUAD immune baseline (`HLA-A`, `HLA-B`, `HLA-C`, `B2M`, `TAP1`) are **absent** from the 10,240-gene vocabulary (`KEGG_ANTIGEN_PROCESSING_AND_PRESENTATION`, `MSigDB:M16004`, retains only `46/88 = 52.3%`, skewed toward polymorphic/variable MHC-II loci `HLA-DRB5`, `HLA-DPB1`, `HLA-DRA`, `HLA-DQB1`). Why? Because MHC-I is constitutively expressed across nearly all nucleated tissues, giving it lower pan-cancer CV than tissue-restricted lineage markers.
- Similarly, `HALLMARK_G2M_CHECKPOINT` (`MSigDB:M5901`) retains only `26/200 (13.0%)` genes, whereas `Cytotoxicity / Effector` (`10/10`, Danaher et al., 2017, `doi:10.1186/s40425-017-0215-8`) and `Tertiary Lymphoid Structure` (`27/29 = 93.1%`, Coppola et al., 2011 / Cabrita et al., 2020 / Mattiuz et al., 2024) survive well because immune infiltration varies sharply across solid tumors.
- Inspecting the **unfiltered global top-10 genes by trained `|IG|`** confirms the consequence of pan-cancer CV ranking: the highest-sensitivity genes are **lung alveolar and airway lineage markers** (`SFTA1P`, `PLUNC`, `SFTPC`, `SCGB3A2`, `TBX4`, `SFTA2`, `CHIA`, and `AGER`—the alveolar type I RAGE receptor that also appears in the Myeloid GO set), whose extreme expression contrast between lung and non-lung cancers dominates pan-cancer `TabAE` reconstruction.

**Part 2B — End-to-end Integrated Gradients and matched-background enrichment.** To resolve gene-level sensitivity despite `TabAE`'s 1,024-gene bottleneck, we computed exact 2-point Gauss-Legendre Integrated Gradients (Sundararajan et al., 2017; verified at Pearson `r = 0.99993` against 8-step midpoint IG) through frozen `TabAE → CATfusion` across all `386` LUAD patients (`median completeness error = 1.52e-4`, `median total RNA risk shift |Δf| = 0.0045`, gene-level `ρ(IG, |grad × x|) = 0.944`). Matching each of the 8 gene sets against `2,000` null sets drawn from the `8,654` Xena STAR-TPM-matched genes (Goldman et al., 2020, `doi:10.1038/s41587-020-0546-8`) achieved tight covariate balance (`|SMD_expr_mean| ≤ 0.032`, `|SMD_log_var| ≤ 0.029`, all `KS p ≥ 0.946`), eliminating expression-level confounding.

**Results and decisive negative control (**Figure 2C–D**).** Against these matched backgrounds (BH-FDR across all 8 sets; Benjamini & Hochberg, 1995):
- **All 5 immune gene sets are statistically null (`q ≥ 0.428`):** Antigen Processing & Presentation (`MSigDB:M16004`, `n = 46`) `1.23×` (`z = +1.58`, `p = 0.107`, `q = 0.428`); Cytotoxicity (`n = 10`) `1.07×` (`z = +0.26`, `q = 0.919`); Myeloid / Macrophage (`MSigDB:M13410`, `n = 63`) `1.04×` (`z = +0.27`, `q = 0.919`); T-cell Exhaustion (`n = 10`, Guo et al., 2018 / Zheng et al., 2017 / Danaher et al., 2017) `0.88×` (`z = -0.40`, `q = 0.919`); and Tertiary Lymphoid Structure (`n = 27`) `0.88×` (`z = -0.66`, `q = 0.919`).
- **Non-immune controls reveal the only FDR-significant shift—and the random-init control exposes its true cause:** Proliferation (`MSigDB:M5901`, `n = 26`, `1.01×`, `q = 0.956`) and Hypoxia (`MSigDB:M5891`, `n = 105`, `0.88×`, `q = 0.621`) are null, while **Stromal / ECM (`MSigDB:M5884`, Naba et al., 2012, `n = 233`) is significantly depleted at `0.75×` (95% CI `[0.60, 0.94]`, `z = -3.85`, `p = 0.0010`, `q = 0.0080`)**. Crucially, the **untrained random-init CATfusion** sitting atop the exact same frozen `TabAE` reproduces an almost identical Stromal/ECM depletion (`0.76×`, `z = -5.54`, `q = 0.0040`), produces an even stronger Antigen Processing elevation (`1.29×`, `z = +2.87`, `q = 0.0180`), and correlates strongly with trained gene attributions (`ρ = 0.613`; `grad × input` confirms the same pattern, Stromal `0.75×`, `q = 0.0040`).

**Biological implication and H2 verdict.** **H2 is decisively rejected.** CATfusion's genomic branch neither selectively routes attention to RNA tokens nor elevates immune gene-programme gradients above matched background—its tiny RNA risk shift (`|Δf| = 0.0045`) and Stromal/ECM depletion are largely inherited from frozen `TabAE` pan-cancer reconstruction geometry rather than survival-learned immune biology. Even though Mattiuz et al. (2024, `doi:10.1101/2024.12.27.628014`) and Ferris et al. (2020, `doi:10.1038/s41586-020-2611-3`) demonstrate that cDC1-orchestrated TLS formation and CD4⁺/CD8⁺ T-cell licensing are decisive drivers of antitumor immunity—and our prior Cox baseline confirmed cDC1 as the strongest single-signature prognostic signal in TCGA-LUAD—an unsupervised pan-cancer CV filter + frozen 1,024-gene autoencoder structurally blurs that cellular axis (fragmenting TLS across 8 windows and deleting `HLA-A/B/C`, `B2M`, `TAP1`, `CD40`, and `CD86`).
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
### Interpretation of Analysis 3 and Figure 3 (Verdict on H3: Supported)

**How we know (leak-free identical-fold comparison).** To compare CATfusion against our interpretable immune-signature Cox baseline (`immune_baseline/immune_signatures.py`; cDC1, Cytolytic, TLS, MHC-I, Treg) without split or preprocessing leakage, we refit every Cox model (`statsmodels` `PHReg`) strictly on CATfusion's exact 5-fold CV splits (`N = 371` complete-case LUAD patients; `150` PFI events, `131` OS deaths; `15/386` excluded for missing clinical/expression fields) with fold-strict training-only z-scoring from raw UCSC Xena STAR-TPM expression. All 5 recomputed signature scores reproduce `immune_baseline/results/luad_immune_scores.tsv` at Pearson `r > 0.99999999999998`, and we evaluate both **PFI** (CATfusion's actual training endpoint; `REPLICATION.md` F1) and **OS** (clinical sensitivity check) using pooled within-fold rank C-index and 2,000-draw paired bootstraps.

**Aggregate performance vs. patient-level orthogonality (**Figure 3A**).** On **PFI**, CATfusion (`C = 0.601`, fold mean `0.598 ± 0.079`) and `Clinical + all 5 immune` (`C = 0.608`, fold mean `0.612 ± 0.034`) achieve statistically indistinguishable overall discrimination (`Δ = -0.007`, 95% CI `[-0.070, +0.058]`, paired bootstrap `p = 0.848`), both modestly above `Clinical (age + stage)` (`0.580`) and `All 5 immune only` (`0.578`). On **OS**, however, CATfusion drops to `0.554` (fold mean `0.547 ± 0.101`), significantly trailing both `Clinical + cDC1` (`0.648`, `Δ = -0.094`, `p = 0.016`) and `Clinical + all 5 immune` (`0.640`, `Δ = -0.087`, `p = 0.025`). Mechanistically, CATfusion was trained on pan-cancer PFI without explicit clinical stage or age inputs (and under `CoxLoss2` batch-order risk sets; `REPLICATION.md` F1, F3), so it never learns the strong anatomic-stage-to-mortality gradient that governs overall survival. Crucially, even on PFI where aggregate C-indices match, patient risk rankings are **nearly orthogonal** (`Spearman ρ = 0.151`), confirming that the two models extract fundamentally different signals.

**Phenotypes of the discordant extremes (`56` vs. `56` patients at ±15% tail disagreement).** Comparing `CATfusion-high / Baseline-low` (`n = 56`) against `CATfusion-low / Baseline-high` (`n = 56`) exposes a sharp clinical and immunological split:
- `CATfusion-high / Baseline-low` patients are overwhelmingly **early-stage** (mean AJCC stage `1.20` vs. `2.48`, Mann-Whitney `p = 2.98e-12`), trend younger (`61.7` vs. `65.3` yr, `p = 0.072`), and show **significantly higher immune infiltration** across both RNA and histology: TLS (`+0.24` vs. `-0.45`, `p = 5.07e-4`), Treg (`+0.26` vs. `-0.38`, `p = 2.10e-3`), cDC1 (`+0.23` vs. `-0.16`, `p = 0.022`), WSI mean TIL (`0.199` vs. `0.163`, `p = 0.011`), and top-decile attention TIL (`0.252` vs. `0.174`, `p = 1.36e-4`). They experience lower OS mortality (`23.2%` vs. `44.6%`, `p = 0.017`) yet slightly higher PFI progression (`48.2%` vs. `42.9%`). Notably, their RNA `|IG|` magnitudes are 3–4× smaller across every pathway (e.g., Cytotoxicity `2.29e-5` vs. `9.67e-5`, `p = 3.21e-5`; TLS `2.00e-5` vs. `7.77e-5`, `p = 1.10e-6`), reflecting output-head gradient saturation in CATfusion's `ScaledSigmoidHead` (`sigmoid × 8 − 4`) at high predicted risk.
- Conversely, `CATfusion-low / Baseline-high` patients are **advanced-stage, immune-cold/desert** tumors (`stage 2.48`, negative TLS/Treg/cDC1, low TIL) whose metastatic mortality risk (`44.6%` OS deaths) is immediately captured by clinical stage + immune depletion in Cox but missed by stage-blind CATfusion.

**Where the immune baseline suffices vs. where multimodal fusion adds value (**Figure 3B**).** Stratifying PFI discrimination across stage, bulk immune, and WSI TIL subgroups answers the translational deployment question directly:
- **Immune-cold / low-TIL LUAD (baseline suffices):** When tumors lack substantial lymphocytic infiltration, `Clinical + 5 immune` matches or trends ahead of CATfusion across every cold stratum (`WSI TIL Low`: `0.618` vs. `0.535`, `Δ = -0.083`, `p = 0.055`; `TLS Low`: `0.611` vs. `0.558`, `p = 0.220`; `cDC1 Cold`: `0.625` vs. `0.582`, `p = 0.353`) and in early-stage tumors overall (`Stage I–II`: `0.611` vs. `0.602`, `p = 0.835`). Here, anatomic stage plus a transparent 18-gene immune panel suffices—heavy black-box multimodal inference adds zero net gain.
- **Immune-hot / TLS-high / high-TIL LUAD (multimodal histology adds discrimination):** Once bulk immune abundance is already high, `5 Immune Signatures Only` **saturates toward chance** (`C = 0.521` in `TLS High`, `0.534` in `cDC1 Hot`), whereas CATfusion achieves significantly higher PFI discrimination (`TLS High`: `0.645` vs. `0.521`, `Δ = +0.124`, `p = 0.005`; `cDC1 Hot`: `0.623` vs. `0.534`, `Δ = +0.089`, `p = 0.046`) and consistently trends above `Clinical + 5 immune` (`TLS High` `Δ = +0.056`, `p = 0.246`; `WSI TIL High` `0.656` vs. `0.601`, `Δ = +0.055`, `p = 0.235`; `Late Stage III–IV` `0.615` vs. `0.542`, `Δ = +0.072`, `p = 0.326`). Immunologically, this matches our course literature: bulk immune transcript abundance cannot distinguish whether dense infiltrate represents organized, cDC1-maintained, cytolytically active TLSs (Mattiuz et al., 2024; Ferris et al., 2020) versus spatially excluded border infiltrates or functionally adapted/exhausted T cells (Bargmann et al., 2025; Speiser et al., 2014, `doi:10.1038/nri3740`). Spatial tissue architecture from the WSI becomes informative precisely where bulk RNA counts hit their ceiling.

**Three-level patient tracing joining tissue → cell → gene → outcome (**Figure 3C**):**
1. **`P1: TCGA-49-AARE` (`CATfusion-high / Baseline-low`, Fold 3) — early-stage rapid progressor caught by CATfusion:** A 51-year-old female with Stage IA LUAD who progressed at `388 d` (OS death `1,229 d`). The baseline placed her at the **3rd percentile** (`2.7%`) because Stage IA and young age outweigh her depleted bulk immune profile (`cDC1 = -0.89`, `Cytolytic = -0.80`, `MHC-I = -1.62`, `Treg = -0.47`, `TLS = +0.08`). CATfusion placed her at the **87th percentile** (`86.7%`): at Level 1 (tissue), rollout localized tightly onto focal lymphocyte-dense tumor niches (`Top-10 TIL = 0.231` vs. `Bg-90 = 0.121`, `Δ = +0.110`, `ρ = +0.368`); at Level 3 (gene programmes), signed IG was driven strongly positive (+risk) by **Proliferation (`+8.79e-6`)** and **Hypoxia (`+2.71e-6`)** with negative Cytotoxicity (`-1.94e-6`), flagging aggressive tumor biology invisible to staging alone.
2. **`P2: TCGA-78-7156` (`CATfusion-low / Baseline-high`, Fold 0) — Stage IV immune-desert blind spot:** A 62-year-old male with Stage IV LUAD (PFI censored at `976 d`, OS death at `976 d`). The baseline ranked him at the **99th percentile** (`98.6%` PFI, `97.3%` OS) from concordant Stage IV disease and pan-signature immune collapse (`cDC1 = -1.18`, `Cytolytic = -0.53`, `TLS = -1.60`, `MHC-I = -1.26`, `Treg = -1.67`, composite `-1.25`). Stage-blind CATfusion placed him at the **4th percentile** (`4.1%`): on his immune-desert slide (`mean TIL = 0.047`), top-decile attention fell on even sparser patches (`Top-10 TIL = 0.017`, `Δ = -0.033`), and tiny mixed RNA IG terms (`Myeloid +3.85e-6`, `Stromal +3.35e-6`, `Cytotoxicity -2.46e-6`) failed to reflect metastatic burden—highlighting a major safety hazard of omitting clinical stage from multimodal predictors.
3. **`P3: TCGA-38-7271` (`Concordant reference`, Fold 2) — shared biological ceiling of both models:** A 72-year-old female with Stage IA LUAD whom *both* models placed at the **4th percentile** (`4.1%`, zero disagreement). Every biological level appeared favorable: focal histology TIL tracking across all three tissue fragments (`Top-10 TIL = 0.154` vs. `Bg-90 = 0.083`, `Δ = +0.071`, `ρ = +0.653`), strongly immune-hot Level 2 signatures (`cDC1 = +1.54`, `Cytolytic = +1.57`, `TLS = +2.70`, `MHC-I = +0.69`, `Treg = +1.20`), and high-magnitude Level 3 IG (`Cytotoxicity +1.64e-4`, `TLS +6.61e-5`, `Exhaustion -7.37e-5`). Yet P3 still experienced early PFI progression at `304 d` (OS death `800 d`), underscoring that neither bulk RNA abundance nor 5× H&E morphology alone resolves functional T-cell state, antigen-escape dynamics, or occult micrometastatic spread.

**H3 verdict:** **Supported.** CATfusion and the immune-signature Cox baseline produce nearly orthogonal patient risk rankings (`ρ = 0.151`), diverge systematically by anatomic stage and immune infiltration, identify a clear immune-cold/low-TIL regime where the interpretable baseline suffices, and demonstrate complementary multimodal histology value inside immune-hot/TLS-high LUAD where bulk immune signatures saturate.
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
### Final Synthesis — Connecting H1, H2, and H3 Across Levels of Analysis

Taken together, Analyses 1–3 replace an opaque "black-box fusion works" assumption with a mechanistic audit of **what CATfusion actually sees—and what it misses—in TCGA-LUAD**:

1. **Tissue level (H1 — Partially supported / nuanced):** After verifying `100%` in-bounds DICOM physical-coordinate alignment across all 386 LUAD slides, pan-cancer survival training reverses an untrained negative visual prior (`Δ = -0.0683`) into a modest, reproducible preference for graded lymphocyte-rich tumor-stroma regions on Abousamra et al. (2022) fractional TIL maps (`Δ = +0.0372`, `p = 4.23e-20`; `Trained − Random = +0.1055`, `p = 1.88e-47`), surviving tissue-only and 5%-trimmed TIL-CNN overlap checks. Yet this signal fails on Saltz et al. (2018) binary TIL clusters (`Δ = -0.0043`) and reverses in `Gen→Img` cross-attention (`Δ = -0.0470`), showing that visual self-attention—not genomics-guided cross-attention—drives TIL-proximal patch selection.
2. **Molecular / gene level (H2 — Rejected):** CATfusion's genomic branch is structurally bottlenecked. Heavy weight decay (`wd = 0.7`) flattens native 54-token attention to uniform `1/54`, while pan-cancer CV pre-filtering (`10,240` genes) drops all five core MHC-I genes (`HLA-A/B/C`, `B2M`, `TAP1`) and `87%` of `HALLMARK_G2M_CHECKPOINT`, shattering immune pathways across 5–10 frozen `TabAE` windows and concentrating global `|IG|` on lung-lineage markers (`SFTA1P`, `PLUNC`, `SFTPC`, `SCGB3A2`, `AGER`). Against tightly balanced (`KS p ≥ 0.946`) expression- and variance-matched nulls, all 5 immune gene sets are null (`q ≥ 0.428`), and the lone significant shift—Stromal/ECM depletion (`0.75×`, `q = 0.0080`)—is reproduced verbatim by the untrained random-init control (`0.76×`, `q = 0.0040`, `ρ = 0.613`), proving it is an artifact of frozen `TabAE` geometry rather than survival-learned immunity.
3. **Cellular & patient survival level (H3 — Supported):** On CATfusion's exact 5-fold CV splits (`N = 371`), a transparent 18-gene immune-signature + clinical Cox baseline matches CATfusion on PFI (`0.608` vs. `0.601`, `p = 0.848`), beats it significantly on OS (`0.648`/`0.640` vs. `0.554`, `p ≤ 0.025`), and suffices across immune-cold/low-TIL strata (`WSI TIL Low`: `0.618` vs. `0.535`). Yet the two models are nearly orthogonal (`ρ = 0.151`): when bulk immune transcripts saturate in immune-hot/TLS-high LUAD (`5 Immune Only` C = `0.521–0.534`), CATfusion recovers significant PFI discrimination (`+0.124`, `p = 0.005` in `TLS High`; `+0.089`, `p = 0.046` in `cDC1 Hot`) from WSI morphology—consistent with Ferris et al. (2020), Speiser et al. (2014), Mattiuz et al. (2024), and Bargmann et al. (2025), which show that *spatial organization* and *functional T-cell state* determine whether abundant immune cells actually control tumors.
4. **Translational & computational design takeaway:** Following the mechanistic-to-machine-learning philosophy of Cheemalavagu et al. (2024, `doi:10.1016/j.cels.2023.12.006`), next-generation multimodal oncology models should (a) incorporate clinical stage and age explicitly to eliminate Stage IV blind spots like `TCGA-78-7156`, (b) replace unsupervised pan-cancer CV + frozen 1,024-gene `TabAE` windows with pathway-structured genomic encoders that preserve constitutive MHC-I and cDC1–TLS axes, and (c) deploy WSI-based deep fusion selectively where spatial architecture resolves bulk-transcript saturation rather than replacing transparent baselines where simple models already suffice.

*These findings directly anchor all four IL18106 Final Assignment components: the 6-point bioinformatics analysis report, the ~500-word public-facing article, the integrated Fall 2026 Molecular Immunology course concept map, and the HC/LO self-evaluation appendix (`#levelsofanalysis`, `#comparisongroups`, `#significance`, `#modeling`; `#systemsimmunology`, `#researchmethods`, `#cellularimmunology`, `#translationalimmunology`).*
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
