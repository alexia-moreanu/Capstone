"""Immune interpretability analysis suite for CATfusion on TCGA-LUAD.

Modules:
    provenance           Machine-readable citation and external-resource registry.
    checkpoints          Pure-NumPy PyTorch .pth reader and verified JAX/Flax converter.
    attention            Per-patch and per-token attention extraction and rollout in JAX.
    data_fetch           Explicit-invalidation cache manager and LUAD cohort assembly.
    analysis1_slides     H1: slide patch attention vs external TIL probability maps.
    analysis2_genomics   H2: genomic attention diagnostic and TabAE->CATfusion gene attribution.
    analysis3_divergence H3: identical-fold CATfusion vs immune-Cox divergence and tracing.
    figures              Publication-quality, greyscale-legible Figures 1-3 (vector + raster).
"""

from __future__ import annotations

__all__ = [
    "provenance",
    "checkpoints",
    "attention",
    "data_fetch",
    "analysis1_slides",
    "analysis2_genomics",
    "analysis3_divergence",
    "figures",
]
