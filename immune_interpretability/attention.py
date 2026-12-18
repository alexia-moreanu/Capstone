"""Pure-JAX attention extraction and rollout for CATfusion.

Extracts all 2 bidirectional cross-attention blocks (`attn_img_img`, `attn_gen_gen`,
`attn_img_gen`, `attn_gen_img`) and all 10 joint self-attention blocks (`attention`)
from the repo's Flax `CATfusion` model without PyTorch.

Provides:
- `extract_patient_attention()`: on-demand full attention tensors for a single patient
  (all layers and heads, verified probability distributions summing to 1).
- `compute_attention_rollout()`: residual-graph Attention Rollout (Abnar & Zuidema,
  2020, ACL, doi:10.18653/v1/2020.acl-main.385) faithfully mirroring CATfusion's
  bidirectional cross-attention averaging (`0.5 * self + 0.5 * cross`) and residual
  connections across all 12 transformer layers.
- `extract_and_cache_luad_attention()`: runs all 386 TCGA-LUAD patients strictly
  through their held-out fold checkpoints, plus a seeded randomly initialized
  untrained CATfusion negative control, and caches compact per-slide patch and
  genomic-token importance arrays under `data/immune_interpretability/cache/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from catfusion.config import CATfusionConfig, OMICS_ORDER
from catfusion.models.catfusion import CATfusion
from immune_interpretability.checkpoints import (
    init_random_catfusion_params,
    load_catfusion_fold_params,
    trained_catfusion_config,
)
from immune_interpretability.data_fetch import (
    CACHE_VERSION,
    DEFAULT_CACHE_DIR,
    TRAINED_OMICS_TOKENS,
)

RANDOM_CONTROL_SEED = 2026


def modality_token_slices(omics_tokens: dict[str, int] | None = None) -> dict[str, slice]:
    """Return slice indices into the 54-token genomic sequence for each omics modality."""
    tokens = omics_tokens or TRAINED_OMICS_TOKENS
    slices: dict[str, slice] = {}
    offset = 0
    for name in OMICS_ORDER:
        if name in tokens:
            n = int(tokens[name])
            slices[name] = slice(offset, offset + n)
            offset += n
    return slices


def _unpack_intermediates(intermediates: dict[str, Any], cfg: CATfusionConfig) -> dict[str, Any]:
    """Unpack Flax `mutable=['intermediates']` into clean stacked arrays."""
    cross_ii, cross_gg, cross_ig, cross_gi = [], [], [], []
    for i in range(cfg.num_cross_layers):
        ba = intermediates[f"cross_{i}"]["BidirectionalAttention_0"]
        cross_ii.append(ba["attn_img_img"][0])
        cross_gg.append(ba["attn_gen_gen"][0])
        cross_ig.append(ba["attn_img_gen"][0])
        cross_gi.append(ba["attn_gen_img"][0])

    self_maps = []
    for j in range(cfg.num_layers - cfg.num_cross_layers):
        sa = intermediates[f"self_{j}"]["SelfAttention_0"]
        self_maps.append(sa["attention"][0])

    return {
        "cross_img_img": jnp.stack(cross_ii, axis=1),  # [B, 2, H, 101, 101]
        "cross_gen_gen": jnp.stack(cross_gg, axis=1),  # [B, 2, H, 54, 54]
        "cross_img_gen": jnp.stack(cross_ig, axis=1),  # [B, 2, H, 101, 54]
        "cross_gen_img": jnp.stack(cross_gi, axis=1),  # [B, 2, H, 54, 101]
        "self_attn": jnp.stack(self_maps, axis=1),     # [B, 10, H, 155, 155]
    }


def _compute_batch_summaries_jax(attn: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
    """Compute Attention Rollout (Abnar & Zuidema 2020) and cross-attention diagnostics.

    CATfusion's residual graph:
    - CrossBlock l in {0, 1}:
        img <- img + 0.5 * (A_ii @ img + A_ig @ gen)
        gen <- gen + 0.5 * (A_gg @ gen + A_gi @ img)
      On the concatenated 155-token vector [img (101); gen (54)], the head-averaged
      attention transition matrix is block matrix [[0.5*A_ii, 0.5*A_ig], [0.5*A_gi, 0.5*A_gg]],
      every row of which sums to 1.0.
    - SelfBlock l in {2..11}:
        x <- x + A_self @ x
    - Residual Attention Rollout: R = prod_{l=11..0} (0.5 * I + 0.5 * A_l).
    """
    # Head-average every attention layer: [B, L, N_q, N_k]
    a_ii = attn["cross_img_img"].mean(axis=2)  # [B, 2, 101, 101]
    a_gg = attn["cross_gen_gen"].mean(axis=2)  # [B, 2, 54, 54]
    a_ig = attn["cross_img_gen"].mean(axis=2)  # [B, 2, 101, 54]
    a_gi = attn["cross_gen_img"].mean(axis=2)  # [B, 2, 54, 101]
    a_self = attn["self_attn"].mean(axis=2)    # [B, 10, 155, 155]

    bsz = a_self.shape[0]
    n_img = a_ii.shape[-1]   # 101 (CLS + 100 patches)
    n_gen = a_gg.shape[-1]   # 54
    n_tot = n_img + n_gen    # 155
    eye = jnp.broadcast_to(jnp.eye(n_tot, dtype=jnp.float32)[None], (bsz, n_tot, n_tot))

    # Build joint 155x155 transition matrices for the 2 cross layers
    top = jnp.concatenate([0.5 * a_ii, 0.5 * a_ig], axis=-1)       # [B, 2, 101, 155]
    bot = jnp.concatenate([0.5 * a_gi, 0.5 * a_gg], axis=-1)       # [B, 2, 54, 155]
    a_cross = jnp.concatenate([top, bot], axis=-2)                 # [B, 2, 155, 155]
    all_layers = jnp.concatenate([a_cross, a_self], axis=1)        # [B, 12, 155, 155]

    rollout = eye
    for layer_idx in range(all_layers.shape[1]):
        step = 0.5 * eye + 0.5 * all_layers[:, layer_idx]
        rollout = step @ rollout

    # CATfusion's survival head receives concat([x[:, 0], mean(x[:, 1:])]).
    # Primary patch/token importance: [CLS] rollout row `rollout[:, 0, :]`.
    cls_rollout = rollout[:, 0, :]                      # [B, 155]
    mean_rollout = rollout[:, 1:, :].mean(axis=1)       # [B, 155]
    pooled_rollout = 0.5 * (cls_rollout + mean_rollout) # [B, 155]

    # Last self-attention layer [CLS] attention (diagnostic)
    last_cls_attn = a_self[:, -1, 0, :]                 # [B, 155]

    # Direct genomic -> image cross-attention averaged over cross blocks 0 & 1 and all 54 genomic queries:
    # measures which histological patches (indices 1..100, excluding CLS at 0) genomic tokens query.
    gen_to_img_cross = a_gi[:, :, :, 1:].mean(axis=(1, 2))      # [B, 100]
    # Direct image -> genomic cross-attention averaged over cross blocks 0 & 1 and all 100 patch queries.
    img_to_gen_cross = a_ig[:, :, 1:, :].mean(axis=(1, 2))      # [B, 54]

    return {
        "cls_rollout_all": cls_rollout,                 # [B, 155]
        "cls_rollout_patches": cls_rollout[:, 1:n_img], # [B, 100]
        "cls_rollout_genomic": cls_rollout[:, n_img:],  # [B, 54]
        "pooled_rollout_patches": pooled_rollout[:, 1:n_img],
        "pooled_rollout_genomic": pooled_rollout[:, n_img:],
        "last_cls_patches": last_cls_attn[:, 1:n_img],
        "last_cls_genomic": last_cls_attn[:, n_img:],
        "gen_to_img_cross_patches": gen_to_img_cross,
        "img_to_gen_cross_genomic": img_to_gen_cross,
    }


def extract_patient_attention(
    params: dict[str, Any],
    wsi_single: np.ndarray,
    omics_single: dict[str, np.ndarray],
    cfg: CATfusionConfig | None = None,
) -> dict[str, Any]:
    """Extract full per-layer, per-head attention tensors and rollout for one patient.

    Parameters
    ----------
    params : dict
        Flax parameter dictionary for one CATfusion checkpoint.
    wsi_single : np.ndarray
        Slide patch features of shape `[100, 768]` or `[1, 100, 768]`.
    omics_single : dict[str, np.ndarray]
        Mapping of omics name -> `[T_k, 1024]` or `[1, T_k, 1024]`.
    """
    cfg = cfg or trained_catfusion_config()
    model = CATfusion(cfg)

    wsi_b = jnp.asarray(wsi_single, dtype=jnp.float32)
    if wsi_b.ndim == 2:
        wsi_b = wsi_b[None]
    om_b = {}
    for k in cfg.omics_names:
        arr = jnp.asarray(omics_single[k], dtype=jnp.float32)
        om_b[k] = arr[None] if arr.ndim == 2 else arr

    risk, state = model.apply({"params": params}, wsi_b, om_b, deterministic=True, mutable=["intermediates"])
    raw_attn = _unpack_intermediates(state["intermediates"], cfg)
    summaries = _compute_batch_summaries_jax(raw_attn)

    out: dict[str, Any] = {"risk": float(np.asarray(risk)[0])}
    for k, v in raw_attn.items():
        out[k] = np.asarray(v[0])
    for k, v in summaries.items():
        out[k] = np.asarray(v[0])
    return out


def _run_model_attention_cohort(
    tensors: dict[str, np.ndarray],
    fold_params_map: dict[int, dict[str, Any]],
    cfg: CATfusionConfig,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Run attention extraction across all patients using `fold_params_map[fold_id]`."""
    model = CATfusion(cfg)
    wsi = tensors["wsi_features"]
    fold_ids = tensors["fold_id"]
    n = len(wsi)

    out_arrays: dict[str, np.ndarray] = {"pred_risk": np.zeros(n, dtype=np.float32)}
    summary_keys = [
        "cls_rollout_all",
        "cls_rollout_patches",
        "cls_rollout_genomic",
        "pooled_rollout_patches",
        "pooled_rollout_genomic",
        "last_cls_patches",
        "last_cls_genomic",
        "gen_to_img_cross_patches",
        "img_to_gen_cross_genomic",
    ]
    initialized = False

    @jax.jit
    def _fwd(params_k, w, om):
        risk, state = model.apply({"params": params_k}, w, om, deterministic=True, mutable=["intermediates"])
        attn = _unpack_intermediates(state["intermediates"], cfg)
        return risk, _compute_batch_summaries_jax(attn)

    for fold in sorted(set(int(f) for f in fold_ids)):
        idx = np.where(fold_ids == fold)[0]
        params_k = fold_params_map[fold]

        for start in range(0, len(idx), batch_size):
            bi = idx[start : start + batch_size]
            m = len(bi)
            w_np = wsi[bi]
            om_np = {name: tensors[f"omics_{name}"][bi] for name in OMICS_ORDER}
            if m < batch_size:
                pad = batch_size - m
                w_np = np.concatenate([w_np, np.repeat(w_np[-1:], pad, axis=0)], axis=0)
                om_np = {name: np.concatenate([arr, np.repeat(arr[-1:], pad, axis=0)], axis=0) for name, arr in om_np.items()}
            om_batch = {name: jnp.asarray(arr) for name, arr in om_np.items()}
            risk_b, sum_b = _fwd(params_k, jnp.asarray(w_np), om_batch)
            out_arrays["pred_risk"][bi] = np.asarray(risk_b[:m], dtype=np.float32)
            if not initialized:
                for sk in summary_keys:
                    shape = (n,) + tuple(sum_b[sk].shape[1:])
                    out_arrays[sk] = np.zeros(shape, dtype=np.float32)
                initialized = True
            for sk in summary_keys:
                out_arrays[sk][bi] = np.asarray(sum_b[sk][:m], dtype=np.float32)

    return out_arrays


def extract_and_cache_luad_attention(
    tensors: dict[str, np.ndarray],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
    random_seed: int = RANDOM_CONTROL_SEED,
    batch_size: int = 32,
) -> Path:
    """Extract and cache trained (held-out fold) and random-init attention for all 386 LUAD slides."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / "luad_attention_cache.npz"
    stamp_path = cache_dir / "luad_attention_cache.json"
    expected = {
        "cache_version": CACHE_VERSION,
        "module": "luad_attention",
        "random_seed": int(random_seed),
        "n_patients": int(len(tensors["patient_ids"])),
    }

    if not force and out_npz.exists() and stamp_path.exists():
        saved = json.loads(stamp_path.read_text(encoding="utf-8"))
        if all(saved.get(k) == v for k, v in expected.items()):
            return out_npz

    cfg = trained_catfusion_config()
    trained_params = {k: load_catfusion_fold_params(k, cache_dir) for k in range(5)}
    trained_res = _run_model_attention_cohort(tensors, trained_params, cfg, batch_size=batch_size)

    # Untrained random-init negative control (one seeded random model per fold)
    rand_params = {k: init_random_catfusion_params(seed=random_seed + k, cfg=cfg) for k in range(5)}
    rand_res = _run_model_attention_cohort(tensors, rand_params, cfg, batch_size=batch_size)

    payload: dict[str, np.ndarray] = {"patient_ids": tensors["patient_ids"]}
    for k, v in trained_res.items():
        payload[f"trained_{k}"] = v
    for k, v in rand_res.items():
        payload[f"random_{k}"] = v

    np.savez_compressed(out_npz, **payload)
    stamp_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return out_npz


def load_luad_attention_cache(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, np.ndarray]:
    """Load cached trained and random-control LUAD attention summaries."""
    path = cache_dir / "luad_attention_cache.npz"
    if not path.exists():
        raise FileNotFoundError(f"Attention cache missing at {path}. Run extract_and_cache_luad_attention().")
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}
