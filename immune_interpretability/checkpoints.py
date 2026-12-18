"""Pure-NumPy PyTorch `.pth` reader and verified PyTorch -> Flax weight conversion.

Reads PyTorch ZIP checkpoints directly via Python's stdlib `zipfile` + a minimal
`pickle.Unpickler` (zero PyTorch dependency at runtime), maps every active tensor
1-to-1 into the repo's Flax `CATfusion` and `TabAE` parameter trees, caches compact
JAX-ready `.npz` parameter bundles, and verifies exact numerical agreement against
the reference out-of-fold predictions and TabAE feature matrices.
"""

from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from catfusion.config import CATfusionConfig, OMICS_ORDER, TabAEConfig
from catfusion.models.catfusion import CATfusion
from catfusion.models.tabae import TabAE
from immune_interpretability.data_fetch import (
    CACHE_VERSION,
    DEFAULT_CACHE_DIR,
    DEFAULT_RAW_DIR,
    TRAINED_OMICS_TOKENS,
)

# Official PyTorch omics prefix -> Flax omics key name in CATfusionConfig.
_PT_OMICS_KEY = {
    "rna_seq": "rnaseq",
    "mirna_seq": "mirnaseq",
    "copynumbervariation": "copynumbervariation",
    "dnamethylationvariation": "dnamethylationvariation",
    "snp": "snp",
}

_TORCH_STORAGE_DTYPE = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "BFloat16Storage": np.uint16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def load_torch_state_dict_numpy(pth_path: str | Path) -> dict[str, np.ndarray]:
    """Load a PyTorch ZIP `.pth` state_dict as `{name: np.ndarray}` without PyTorch."""
    path = Path(pth_path)
    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        storage_cache: dict[str, bytes] = {}

        class _Storage:
            def __init__(self, key: str, dtype: np.dtype, numel: int) -> None:
                self.key = key
                self.dtype = dtype
                self.numel = numel

        def _rebuild_tensor_v2(
            storage: _Storage,
            storage_offset: int,
            size: tuple[int, ...],
            stride: tuple[int, ...],
            requires_grad: bool,
            backward_hooks: Any,
            metadata: Any = None,
        ) -> np.ndarray:
            raw = storage_cache.get(storage.key)
            if raw is None:
                raw = zf.read(f"{prefix}data/{storage.key}")
                storage_cache[storage.key] = raw
            arr = np.frombuffer(raw, dtype=storage.dtype)
            if len(size) == 0:
                return np.array(arr[storage_offset], copy=True)
            itemsize = np.dtype(storage.dtype).itemsize
            byte_strides = tuple(int(s) * itemsize for s in stride)
            view = np.lib.stride_tricks.as_strided(
                arr[storage_offset:], shape=tuple(size), strides=byte_strides
            )
            return np.array(view, copy=True)

        def _rebuild_parameter(data: np.ndarray, requires_grad: bool, backward_hooks: Any) -> np.ndarray:
            return data

        class _OrderedDict(dict):
            pass

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch._utils" and name == "_rebuild_parameter":
                    return _rebuild_parameter
                if module == "collections" and name == "OrderedDict":
                    return _OrderedDict
                if module == "torch" and name in _TORCH_STORAGE_DTYPE:
                    return _TORCH_STORAGE_DTYPE[name]
                raise pickle.UnpicklingError(f"Unsupported checkpoint symbol: {module}.{name}")

            def persistent_load(self, pid: tuple[Any, ...]) -> _Storage:
                if pid[0] != "storage":
                    raise pickle.UnpicklingError(f"Unsupported persistent id: {pid}")
                _, storage_type, key, _location, numel = pid
                return _Storage(str(key), storage_type, int(numel))

        loaded = _Unpickler(io.BytesIO(zf.read(pkl_name))).load()

    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], dict):
        loaded = loaded["model"]
    return {str(k): np.asarray(v) for k, v in loaded.items()}


def trained_catfusion_config() -> CATfusionConfig:
    """Return the exact `CATfusionConfig` matching the 31-cancer trained checkpoints."""
    return CATfusionConfig(omics_tokens=dict(TRAINED_OMICS_TOKENS))


def pytorch_catfusion_to_flax(
    sd: dict[str, np.ndarray],
    cfg: CATfusionConfig | None = None,
) -> dict[str, Any]:
    """Map an official PyTorch CATfusion `state_dict` into a Flax parameter tree."""
    cfg = cfg or trained_catfusion_config()
    t = lambda key: np.asarray(sd[key], dtype=np.float32)
    linear = lambda prefix: {"kernel": t(f"{prefix}.weight").T, "bias": t(f"{prefix}.bias")}
    ln = lambda prefix: {"scale": t(f"{prefix}.weight"), "bias": t(f"{prefix}.bias")}

    # Verify fixed risk-head bounds match CATfusionConfig
    if "output_range" in sd:
        assert np.isclose(float(sd["output_range"].reshape(-1)[0]), cfg.output_range), "output_range mismatch"
    if "output_shift" in sd:
        assert np.isclose(float(sd["output_shift"].reshape(-1)[0]), cfg.output_shift), "output_shift mismatch"

    gen_emb: dict[str, Any] = {}
    for omic in cfg.omics_names:
        pt_name = _PT_OMICS_KEY[omic]
        n_tok = cfg.omics_tokens[omic]
        gen_emb[f"embed_{omic}"] = linear(f"transformer.embeddings.{pt_name}_embeddings")
        gen_emb[f"pos_{omic}"] = t(f"transformer.embeddings.pe_{pt_name}")
        # Unused when genomics_present=True (Extension A parameter in Flax port).
        gen_emb[f"missing_{omic}"] = np.zeros((n_tok, cfg.hidden), dtype=np.float32)

    params: dict[str, Any] = {
        "cls_token": t("transformer.embeddings.cls_token"),
        "pos_img": t("transformer.embeddings.position_embeddings"),
        "patch_embed": linear("transformer.embeddings.patch_embeddings"),
        "GenomicEmbedding_0": gen_emb,
        "encoder_norm": ln("transformer.encoder.encoder_norm"),
        "ScaledSigmoidHead_0": {
            "Dense_0": linear("mlp.0"),
            "Dense_1": linear("mlp.3"),
            "Dense_2": linear("head.0"),
        },
    }

    for i in range(cfg.num_cross_layers):
        p = f"transformer.encoder.layer.{i}"
        params[f"cross_{i}"] = {
            "norm_img": ln(f"{p}.attention_norm"),
            "norm_gen": ln(f"{p}.att_norm_text"),
            "ffn_norm_img": ln(f"{p}.ffn_norm"),
            "ffn_norm_gen": ln(f"{p}.ffn_norm_text"),
            "mlp_img": {"Dense_0": linear(f"{p}.ffn.fc1"), "Dense_1": linear(f"{p}.ffn.fc2")},
            "mlp_gen": {"Dense_0": linear(f"{p}.ffn_text.fc1"), "Dense_1": linear(f"{p}.ffn_text.fc2")},
            "BidirectionalAttention_0": {
                "query": linear(f"{p}.attn.query"),
                "key": linear(f"{p}.attn.key"),
                "value": linear(f"{p}.attn.value"),
                "query_text": linear(f"{p}.attn.query_text"),
                "key_text": linear(f"{p}.attn.key_text"),
                "value_text": linear(f"{p}.attn.value_text"),
                # Official PyTorch BidirectionalAttention uses `attn.out` for both modalities
                # (`attn.out_text` is allocated in __init__ but unused in forward).
                "out": linear(f"{p}.attn.out"),
            },
        }

    for j in range(cfg.num_layers - cfg.num_cross_layers):
        p = f"transformer.encoder.layer.{cfg.num_cross_layers + j}"
        params[f"self_{j}"] = {
            "LayerNorm_0": ln(f"{p}.attention_norm"),
            "LayerNorm_1": ln(f"{p}.ffn_norm"),
            "Mlp_0": {"Dense_0": linear(f"{p}.ffn.fc1"), "Dense_1": linear(f"{p}.ffn.fc2")},
            "SelfAttention_0": {
                "query": linear(f"{p}.attn.query"),
                "key": linear(f"{p}.attn.key"),
                "value": linear(f"{p}.attn.value"),
                "out": linear(f"{p}.attn.out"),
            },
        }

    return jax.tree_util.tree_map(jnp.asarray, params)


def _map_timm_block_to_flax(
    sd: dict[str, np.ndarray],
    prefix: str,
    dim: int,
    heads: int,
) -> dict[str, Any]:
    """Map one timm-style TabAE Transformer block into Flax `Block` parameters."""
    head_dim = dim // heads
    t = lambda key: np.asarray(sd[key], dtype=np.float32)

    qkv_w = t(f"{prefix}.attn.qkv.weight")  # [3*D, D]
    qkv_b = t(f"{prefix}.attn.qkv.bias")  # [3*D]
    qw, kw, vw = np.split(qkv_w, 3, axis=0)
    qb, kb, vb = np.split(qkv_b, 3, axis=0)

    def _proj_qkv(w: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
        # PyTorch [D_out, D_in] -> [heads, head_dim, D_in] -> Flax [D_in, heads, head_dim]
        kernel = w.reshape(heads, head_dim, dim).transpose(2, 0, 1)
        bias = b.reshape(heads, head_dim)
        return {"kernel": kernel, "bias": bias}

    proj_w = t(f"{prefix}.attn.proj.weight")  # [D_out, D_in]
    proj_b = t(f"{prefix}.attn.proj.bias")  # [D_out]
    # Flax MultiHeadDotProductAttention out kernel has shape [heads, head_dim, D_out]
    out_kernel = proj_w.T.reshape(heads, head_dim, dim)

    return {
        "LayerNorm_0": {"scale": t(f"{prefix}.norm1.weight"), "bias": t(f"{prefix}.norm1.bias")},
        "LayerNorm_1": {"scale": t(f"{prefix}.norm2.weight"), "bias": t(f"{prefix}.norm2.bias")},
        "MultiHeadDotProductAttention_0": {
            "query": _proj_qkv(qw, qb),
            "key": _proj_qkv(kw, kb),
            "value": _proj_qkv(vw, vb),
            "out": {"kernel": out_kernel, "bias": proj_b},
        },
        "Dense_0": {"kernel": t(f"{prefix}.mlp.fc1.weight").T, "bias": t(f"{prefix}.mlp.fc1.bias")},
        "Dense_1": {"kernel": t(f"{prefix}.mlp.fc2.weight").T, "bias": t(f"{prefix}.mlp.fc2.bias")},
    }


def pytorch_tabae_to_flax(
    sd: dict[str, np.ndarray],
    cfg: TabAEConfig | None = None,
) -> dict[str, Any]:
    """Map an official PyTorch TabAE `state_dict` into a Flax `TabAE` parameter tree."""
    cfg = cfg or TabAEConfig()
    t = lambda key: np.asarray(sd[key], dtype=np.float32)

    params: dict[str, Any] = {
        "cls_token": t("cls_token"),
        "mask_token": t("mask_token"),
        "norm": {"scale": t("norm.weight"), "bias": t("norm.bias")},
        "decoder_embed": {"kernel": t("decoder_embed.weight").T, "bias": t("decoder_embed.bias")},
        "decoder_norm": {"scale": t("decoder_norm.weight"), "bias": t("decoder_norm.bias")},
        "decoder_pred": {"kernel": t("decoder_pred.weight").T, "bias": t("decoder_pred.bias")},
    }
    for i in range(cfg.depth):
        params[f"blocks_{i}"] = _map_timm_block_to_flax(sd, f"blocks.{i}", cfg.embed_dim, cfg.heads)
    for i in range(cfg.decoder_depth):
        params[f"decoder_blocks_{i}"] = _map_timm_block_to_flax(
            sd, f"decoder_blocks.{i}", cfg.decoder_dim, cfg.decoder_heads
        )
    return jax.tree_util.tree_map(jnp.asarray, params)


def _save_flax_npz(params: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flat = traverse_util.flatten_dict(params, sep="/")
    np.savez(out_path, **{k: np.asarray(v, dtype=np.float32) for k, v in flat.items()})


def _load_flax_npz(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        flat = {k: jnp.asarray(d[k]) for k in d.files}
    return traverse_util.unflatten_dict(flat, sep="/")


def convert_and_cache_checkpoints(
    raw_dir: Path = DEFAULT_RAW_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force: bool = False,
) -> dict[str, Path]:
    """Convert all 5 CATfusion folds + RNA-seq TabAE `.pth` weights to JAX `.npz`."""
    out_dir = cache_dir / "jax_checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = out_dir / "checkpoint_cache.json"
    expected = {"cache_version": CACHE_VERSION, "module": "jax_checkpoints"}

    paths: dict[str, Path] = {f"fold{k}": out_dir / f"catfusion_fold{k}.npz" for k in range(5)}
    paths["tabae_rna"] = out_dir / "tabae_rna_seq.npz"

    if not force and all(p.exists() for p in paths.values()) and stamp_path.exists():
        saved = json.loads(stamp_path.read_text(encoding="utf-8"))
        if all(saved.get(k) == v for k, v in expected.items()):
            return paths

    import gc

    cfg = trained_catfusion_config()
    for k in range(5):
        sd = load_torch_state_dict_numpy(raw_dir / "catfusion_folds" / f"fold{k}_best.pth")
        flax_params = pytorch_catfusion_to_flax(sd, cfg)
        _save_flax_npz(flax_params, paths[f"fold{k}"])
        del sd, flax_params
        gc.collect()

    sd_tabae = load_torch_state_dict_numpy(raw_dir / "tabae" / "rna_seq_tabae_best.pth")
    flax_tabae = pytorch_tabae_to_flax(sd_tabae, TabAEConfig())
    _save_flax_npz(flax_tabae, paths["tabae_rna"])
    del sd_tabae, flax_tabae
    gc.collect()

    stamp_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return paths


def load_catfusion_fold_params(fold: int, cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    """Load converted Flax parameters for CATfusion fold `0..4`."""
    return _load_flax_npz(cache_dir / "jax_checkpoints" / f"catfusion_fold{fold}.npz")


def load_tabae_rna_params(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    """Load converted Flax parameters for RNA-seq TabAE encoder."""
    return _load_flax_npz(cache_dir / "jax_checkpoints" / "tabae_rna_seq.npz")


def init_random_catfusion_params(
    seed: int = 2026,
    cfg: CATfusionConfig | None = None,
) -> dict[str, Any]:
    """Initialise an untrained CATfusion model for the Analysis 1 & 2 negative control.

    Note: `ScaledSigmoidHead` uses `zero_head=True` (`Dense_2/kernel = 0`) at training
    init; for gradient-based attribution controls (Analysis 2 IG) we replace only that
    final scalar projection with seeded Xavier uniform weights so gradients through the
    untrained transformer are non-zero (transformer attention weights are unaffected).
    """
    import flax.linen as nn

    cfg = cfg or trained_catfusion_config()
    model = CATfusion(cfg)
    wsi = jnp.zeros((1, cfg.wsi_tokens, cfg.wsi_dim), dtype=jnp.float32)
    omics = {k: jnp.zeros((1, n, cfg.omics_dim), dtype=jnp.float32) for k, n in cfg.omics_tokens.items()}
    params = dict(model.init(jax.random.PRNGKey(seed), wsi, omics, deterministic=True)["params"])
    head = dict(params["ScaledSigmoidHead_0"])
    dense2 = dict(head["Dense_2"])
    dense2["kernel"] = nn.initializers.xavier_uniform()(
        jax.random.PRNGKey(seed + 999), dense2["kernel"].shape, jnp.float32
    )
    head["Dense_2"] = dense2
    params["ScaledSigmoidHead_0"] = head
    return params


def verify_jax_conversion_parity(
    tensors: dict[str, np.ndarray],
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = 32,
) -> dict[str, float]:
    """Verify converted JAX TabAE and CATfusion match PyTorch reference outputs.

    Checks:
    1. JAX `TabAE.features(rna_windows)` vs reference `omics_rna_seq` (`max |diff|`).
    2. JAX `CATfusion` OOF risk predictions (using each patient's held-out fold
       checkpoint) vs reference `oof_pred_hazard` (`max |diff|` and Pearson r).
    """
    # 1. Verify TabAE RNA-seq encoder parity
    tabae_cfg = TabAEConfig()
    tabae = TabAE(tabae_cfg, seq_len=TRAINED_OMICS_TOKENS["rna_seq"])
    tabae_params = load_tabae_rna_params(cache_dir)
    tabae_fn = jax.jit(lambda x: tabae.apply({"params": tabae_params}, x, method=tabae.features))

    rna_win = tensors["rna_windows"]
    ref_rna = tensors["omics_rna_seq"]
    n = len(rna_win)
    got_rna_parts = []
    for start in range(0, n, batch_size):
        got_rna_parts.append(np.asarray(tabae_fn(jnp.asarray(rna_win[start : start + batch_size]))))
    got_rna = np.concatenate(got_rna_parts, axis=0)
    tabae_max_diff = float(np.max(np.abs(got_rna - ref_rna)))
    tabae_mean_diff = float(np.mean(np.abs(got_rna - ref_rna)))

    # 2. Verify CATfusion held-out fold risk parity across all 386 LUAD patients
    cfg = trained_catfusion_config()
    model = CATfusion(cfg)
    fold_ids = tensors["fold_id"]
    wsi = tensors["wsi_features"]
    ref_oof = tensors["oof_pred_hazard"]
    got_oof = np.zeros(n, dtype=np.float32)

    for k in range(5):
        mask = fold_ids == k
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        params_k = load_catfusion_fold_params(k, cache_dir)
        fwd = jax.jit(lambda w, om: model.apply({"params": params_k}, w, om, deterministic=True))
        for start in range(0, len(idx), batch_size):
            bi = idx[start : start + batch_size]
            om_batch = {name: jnp.asarray(tensors[f"omics_{name}"][bi]) for name in OMICS_ORDER}
            got_oof[bi] = np.asarray(fwd(jnp.asarray(wsi[bi]), om_batch))

    oof_abs_diff = np.abs(got_oof - ref_oof)
    oof_max_diff = float(np.max(oof_abs_diff))
    oof_mean_diff = float(np.mean(oof_abs_diff))
    oof_pearson_r = float(np.corrcoef(got_oof, ref_oof)[0, 1])

    return {
        "n_luad_patients": int(n),
        "tabae_max_abs_diff": tabae_max_diff,
        "tabae_mean_abs_diff": tabae_mean_diff,
        "catfusion_oof_max_abs_diff": oof_max_diff,
        "catfusion_oof_mean_abs_diff": oof_mean_diff,
        "catfusion_oof_pearson_r": oof_pearson_r,
    }
