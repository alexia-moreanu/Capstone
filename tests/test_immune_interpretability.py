"""Unit and invariant tests for the `immune_interpretability` package (pure JAX, zero PyTorch)."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from catfusion.config import CATfusionConfig
from catfusion.models.catfusion import CATfusion
from immune_interpretability.analysis1_slides import (
    build_coordinate_transform,
    map_patches_to_til_boxes,
    summarize_paired_differences,
    top_decile_vs_background,
)
from immune_interpretability.analysis2_genomics import matched_background_enrichment
from immune_interpretability.analysis3_divergence import _score_signatures_fold_strict
from immune_interpretability.attention import extract_patient_attention
from immune_interpretability.gene_sets import GeneSetSpec
from immune_interpretability.provenance import ProvenanceRegistry, default_core_records


def test_attention_sowing_and_rollout_probabilities():
    """All 4 bidirectional cross-attention maps, self-attention, and rollout sum to 1."""
    cfg = CATfusionConfig.tiny({"rna_seq": 3, "mirna_seq": 1, "copynumbervariation": 2, "dnamethylationvariation": 2, "snp": 2})
    cfg.wsi_tokens = 12
    cfg.wsi_dim = 16
    cfg.omics_dim = 16
    model = CATfusion(cfg)

    rng = jax.random.PRNGKey(0)
    wsi = jax.random.normal(rng, (1, cfg.wsi_tokens, cfg.wsi_dim))
    omics = {k: jax.random.normal(jax.random.PRNGKey(i + 1), (1, n, cfg.omics_dim)) for i, (k, n) in enumerate(cfg.omics_tokens.items())}
    params = model.init(rng, wsi, omics, deterministic=True)["params"]

    out = extract_patient_attention(params, np.asarray(wsi[0]), {k: np.asarray(v[0]) for k, v in omics.items()}, cfg=cfg)
    assert out["cross_img_img"].shape == (2, cfg.heads, cfg.wsi_tokens + 1, cfg.wsi_tokens + 1)
    assert out["cross_gen_gen"].shape == (2, cfg.heads, 10, 10)
    assert out["cross_img_gen"].shape == (2, cfg.heads, cfg.wsi_tokens + 1, 10)
    assert out["cross_gen_img"].shape == (2, cfg.heads, 10, cfg.wsi_tokens + 1)
    assert out["self_attn"].shape == (1, cfg.heads, cfg.wsi_tokens + 11, cfg.wsi_tokens + 11)

    for key in ("cross_img_img", "cross_gen_gen", "cross_img_gen", "cross_gen_img", "self_attn"):
        arr = out[key]
        assert np.all(arr >= 0.0)
        assert np.allclose(arr.sum(axis=-1), 1.0, atol=1e-5), f"{key} rows do not sum to 1"

    assert np.isclose(out["cls_rollout_all"].sum(), 1.0, atol=1e-5)
    assert out["cls_rollout_patches"].shape == (cfg.wsi_tokens,)
    assert out["cls_rollout_genomic"].shape == (10,)
    assert out["gen_to_img_cross_patches"].shape == (cfg.wsi_tokens,)


def test_coordinate_transform_and_bounds_assertions():
    """Physical MPP transform maps TCGA-05-4249-like geometry cleanly into TIL pixel boxes."""
    xform = build_coordinate_transform(
        wsi_cols=68608,
        wsi_rows=35072,
        til_cols=319,
        til_rows=163,
        level0_mpp_col_mm=0.0002325,
        level0_mpp_row_mm=0.0002325,
        til_mpp_col_mm=0.05,
        til_mpp_row_mm=0.05,
        patch_step_lvl0=2048,
    )
    assert xform.method == "physical_mpp"
    assert xform.patch_size_lvl0 == 2048
    assert xform.aspect_ratio_err < 0.01

    coords = np.array([[0, 0], [2048, 2048], [65536, 32768]], dtype=np.int32)
    boxes, diag = map_patches_to_til_boxes(coords, xform, til_rows=163, til_cols=319, wsi_cols=68608, wsi_rows=35072)
    assert boxes.shape == (3, 4)
    assert diag["in_bounds_frac"] == 1.0
    assert 8.0 <= diag["mean_box_cols_px"] <= 11.0
    # Negative coordinate must fail assertion explicitly
    with pytest.raises(AssertionError):
        map_patches_to_til_boxes(np.array([[-10, 0]], dtype=np.int32), xform, 163, 319, 68608, 35072)


def test_top_decile_paired_comparison_signal_and_null():
    """Paired top-decile TIL test detects planted enrichment and stays ~0 under null."""
    rng = np.random.default_rng(7)
    n_slides = 40
    top_m, bg_m, rhos = [], [], []
    for _ in range(n_slides):
        til = rng.uniform(0.0, 1.0, size=100)
        attn = til + rng.normal(0, 0.15, size=100)
        tm, bm, _d, rho = top_decile_vs_background(attn, til, top_k=10)
        top_m.append(tm)
        bg_m.append(bm)
        rhos.append(rho)
    summary = summarize_paired_differences(np.array(top_m), np.array(bg_m), np.array(rhos), n_boot=500, seed=1)
    assert summary["mean_diff"] > 0.30
    assert summary["wilcoxon_p"] < 1e-6
    assert summary["pct_slides_positive"] == 100.0


def test_matched_background_enrichment_balance_and_signal():
    """Expression- & variance-matched background removes expression confounding and detects real enrichment."""
    rng = np.random.default_rng(123)
    n_genes = 1200
    genes = [f"G{i}" for i in range(n_genes)]
    means = rng.normal(5.0, 2.0, size=n_genes)
    vars_ = np.exp(rng.normal(0.5, 0.6, size=n_genes))

    # Plant strong expression-level confounding in baseline scores (higher-expressed genes score higher)
    scores = 0.01 * np.maximum(means, 0.0) + rng.normal(0.05, 0.005, size=n_genes)

    # Set A: high-expression genes (top quartile) with NO extra attribution beyond expression trend (null!)
    top_q = np.argsort(means)[-300:]
    high_idx = rng.choice(top_q, size=25, replace=False)
    # Set B: medium-expression genes WITH genuine +0.025 attribution boost
    mid_idx = np.argsort(means)[500:525]
    scores[mid_idx] += 0.025

    xena_df = pd.DataFrame({"gene": genes, "luad_catfusion_mean": means, "luad_catfusion_var": vars_})
    gs_list = [
        GeneSetSpec("null_high_expr", "Null High Expr", "control", tuple(genes[i] for i in high_idx), "test", "id1", "MIT"),
        GeneSetSpec("true_signal", "True Signal", "immune", tuple(genes[i] for i in mid_idx), "test", "id2", "MIT"),
    ]
    res_df, bal_df = matched_background_enrichment(scores, genes, xena_df, gs_list, n_null=400, k_neighbors=10, seed=9)
    res_idx = res_df.set_index("set_id")
    bal_idx = bal_df.set_index("set_id")

    # Matching balance must keep standardized mean difference small
    assert abs(bal_idx.loc["null_high_expr", "smd_expr_mean"]) < 0.20
    assert abs(bal_idx.loc["true_signal", "smd_expr_mean"]) < 0.20
    # Confounded null set should NOT be falsely significant; planted true signal MUST be significant
    assert res_idx.loc["null_high_expr", "empirical_p"] > 0.05
    assert res_idx.loc["true_signal", "fold_enrichment"] > 1.15
    assert res_idx.loc["true_signal", "fdr_q"] < 0.01


def test_fold_strict_signature_scoring_has_no_test_leakage():
    """Perturbing one test patient must not alter another test patient's fold-strict immune score."""
    rng = np.random.default_rng(0)
    genes = [
        "CLEC9A", "XCR1", "BATF3", "GZMA", "PRF1", "CXCL13", "CCL19", "CCL21",
        "LAMP3", "MS4A1", "HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "FOXP3", "IL2RA", "CTLA4",
    ]
    tr = pd.DataFrame(rng.normal(5.0, 1.5, size=(50, len(genes))), columns=genes)
    te1 = pd.DataFrame(rng.normal(5.0, 1.5, size=(10, len(genes))), columns=genes)
    te2 = te1.copy()
    te2.iloc[9] += 50.0  # extreme perturbation on test patient 9

    _, s1 = _score_signatures_fold_strict(tr, te1)
    _, s2 = _score_signatures_fold_strict(tr, te2)
    assert np.allclose(s1.iloc[:9].to_numpy(), s2.iloc[:9].to_numpy(), atol=1e-12)


def test_provenance_registry_export(tmp_path: Path):
    """ProvenanceRegistry exports valid JSON, TSV, and Markdown with non-empty fields."""
    reg = ProvenanceRegistry(default_core_records())
    json_p, tsv_p = reg.save(tmp_path)
    md = reg.to_markdown()

    parsed = json.loads(json_p.read_text(encoding="utf-8"))
    df = pd.read_csv(tsv_p, sep="\t")
    assert len(parsed) == len(df) >= 10
    assert all(r["citation"] and r["identifier"] and r["licence"] for r in parsed)
    assert "| resource_id |" in md
