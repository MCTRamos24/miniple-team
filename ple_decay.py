"""Decoupled weight decay on the static PLE table, plus weight-only PLE diagnostics."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MODES = ("off", "eager", "lazy")


@torch.no_grad()
def apply_ple_decay(weight: torch.Tensor, grad: torch.Tensor | None,
                    lr: float, weight_decay: float, mode: str) -> int:
    """Decay rows of the static PLE table in place; return the number of rows decayed.

    off (or weight_decay == 0): no row is touched, not even rewritten, returns 0.
    eager: every row is multiplied by (1 - lr * weight_decay).
    lazy: only rows with at least one non-zero gradient element are multiplied.
    """
    if mode not in MODES:
        raise ValueError(f"unknown PLE decay mode {mode!r}; expected one of {MODES}")
    if not weight_decay >= 0:  # also rejects NaN
        raise ValueError(f"ple weight decay must be >= 0, got {weight_decay}")
    if weight.ndim != 2:
        raise ValueError("the PLE table must be a 2-D [vocab, width] tensor")
    if grad is not None and grad.shape != weight.shape:
        raise ValueError(f"grad shape {tuple(grad.shape)} != weight shape {tuple(weight.shape)}")
    if mode == "off" or weight_decay == 0:
        return 0

    factor = 1.0 - lr * weight_decay
    if not factor >= 0:  # a negative factor would flip the sign of the rows; also rejects NaN
        raise ValueError(f"1 - lr * weight_decay must be >= 0, got 1 - {lr} * {weight_decay} = {factor}")
    if mode == "eager":
        weight.mul_(factor)
        return weight.shape[0]

    if grad is None:
        return 0
    rows = (grad != 0).any(dim=1)  # full row: all values, not just a sample of them
    count = int(rows.sum())  # one device sync per optimizer step
    if count:
        # Untouched rows are multiplied by exactly 1.0, which leaves every bit unchanged.
        one = torch.ones((), dtype=weight.dtype, device=weight.device)
        scale = torch.where(rows, one * factor, one)
        weight.mul_(scale.unsqueeze(1))
    return count


DEFAULT_WEIGHT_DECAY = 0.1  # keep equal to the --ple-weight-decay default in train.py


def validate_settings(mode: str, weight_decay: float) -> None:
    """Start-up check for --ple-decay / --ple-weight-decay (T2)."""
    if mode not in MODES:
        raise ValueError(f"--ple-decay must be one of {MODES}, got {mode!r}")
    if not (math.isfinite(weight_decay) and weight_decay >= 0):
        raise ValueError(f"--ple-weight-decay must be finite and >= 0, got {weight_decay}")


def summary_line(mode: str, weight_decay: float) -> str:
    """The one start-up line printed next to the optimizer summary (spec 10.1)."""
    return "ple decay: off" if mode == "off" else f"ple decay: {mode}, lambda={weight_decay}"


def adamw_lr(optimizer, weight: torch.Tensor) -> float:
    """Current LR of the auxiliary AdamW group, which must own the PLE table."""
    groups = [g for g in optimizer.param_groups if g.get("kind") == "adamw"]
    if len(groups) != 1:
        raise RuntimeError(f"expected exactly one 'adamw' param group, found {len(groups)}")
    if not any(p is weight for p in groups[0]["params"]):
        raise RuntimeError("ple_embedding.weight is not in the 'adamw' param group")
    return float(groups[0]["lr"])


@torch.no_grad()
def decay_after_optimizer_step(model: nn.Module, optimizer, mode: str, weight_decay: float) -> int:
    """T3 hook: call after scaler.step/update and before zero_grad; returns rows decayed.

    `model` must be the raw (uncompiled) MiniPLE. The lazy mask reads the gradient
    accumulated over all microbatches and clipped, i.e. the one the optimizer just used.
    """
    weight = model.ple_embedding.weight
    return apply_ple_decay(weight, weight.grad, adamw_lr(optimizer, weight), weight_decay, mode)


def check_resume_compatible(saved_args: dict, mode: str, weight_decay: float) -> None:
    """T4: refuse to resume under a different PLE decay mode or lambda.

    Missing keys mean the checkpoint predates this option, i.e. "off" / the default
    lambda. Falling back to the *current* value instead would silently accept a change.
    """
    saved_mode = saved_args.get("ple_decay", "off")
    saved_wd = float(saved_args.get("ple_weight_decay", DEFAULT_WEIGHT_DECAY))
    if saved_mode != mode:
        raise ValueError(f"Resume PLE decay mode mismatch: checkpoint={saved_mode}, current={mode}. "
                         "Keep --ple-decay unchanged when resuming.")
    if mode != "off" and saved_wd != float(weight_decay):
        raise ValueError(f"Resume PLE weight decay mismatch: checkpoint={saved_wd}, current={weight_decay}. "
                         "Keep --ple-weight-decay unchanged when resuming.")


def rows_decayed_fraction(rows_decayed: int, steps: int, vocab_size: int) -> float:
    """Spec 10.4: decayed rows / (optimizer steps * V) since the last log; 0.0 if no steps."""
    return rows_decayed / (steps * vocab_size) if steps else 0.0


def load_token_counts(path: Path, vocab_size: int) -> torch.Tensor:
    """Read a per-token-id count file (.npy) for the frequency buckets of ple_component_stats.

    Checked at start-up so a bad file fails before training, not at the first validation.
    Returns a CPU int64 tensor of shape (vocab_size,).
    """
    array = np.load(path, allow_pickle=False)
    if array.ndim != 1 or array.shape[0] != vocab_size or array.dtype.kind not in "iu":
        raise ValueError(f"--ple-token-counts must be an integer array of shape ({vocab_size},), "
                         f"got {array.dtype} {array.shape}")
    counts = torch.from_numpy(array.astype(np.int64))
    if (counts < 0).any():
        raise ValueError("--ple-token-counts must be non-negative")
    return counts


_COUNT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


BUCKET_NAMES = ("rare", "medium", "frequent")


def _checked_counts(token_counts: torch.Tensor, vocab: int) -> torch.Tensor:
    if token_counts.dtype not in _COUNT_DTYPES or token_counts.shape != (vocab,):
        raise ValueError(f"token_counts must be an integer tensor of shape ({vocab},)")
    counts = token_counts.to(dtype=torch.int64)
    if (counts < 0).any():
        raise ValueError("token_counts must be non-negative")
    return counts


def frequency_buckets(counts: torch.Tensor) -> tuple[list, dict[str, torch.Tensor]]:
    """Training-frequency buckets of token ids from a non-negative int64 count vector.

    Thresholds are the 33rd and 67th percentiles ("lower" interpolation, so they are
    actual counts) over SEEN tokens only. rare: 0 < count <= lo; medium: lo < count <= hi;
    frequent: count > hi; unseen: count == 0. The four masks partition the vocabulary.
    With no seen token the thresholds are [None, None] and the three buckets are empty.
    """
    seen = counts > 0
    if seen.any():
        # "lower" returns an actual count, so the reported thresholds are integers; since
        # counts are integers, "<= 33rd percentile" selects the same tokens as interpolating.
        lo, hi = (int(torch.quantile(counts[seen].double(), p, interpolation="lower")) for p in (0.33, 0.67))
        masks = {"rare": seen & (counts <= lo), "medium": (counts > lo) & (counts <= hi), "frequent": counts > hi}
        thresholds = [lo, hi]
    else:
        masks = {name: seen for name in BUCKET_NAMES}
        thresholds = [None, None]
    masks["unseen"] = ~seen
    return thresholds, masks


@torch.no_grad()
def ple_component_stats(model: nn.Module, token_counts: torch.Tensor | None = None) -> dict:
    """Norms of the static and contextual PLE parts for all tokens, from weights only.

    ratio[v, l] = ||S[v, l]|| / max(||C[v, l]||, 1e-12), taken before the 1/sqrt(2) and
    before ple_norm (spec 10.2). Everything is float32 on copies of the weights, so the
    model, its RNG state, gradients and train/eval modes are left alone.
    """
    layers = model.cfg.n_layers
    static = model.ple_embedding.weight.detach().float()
    vocab = static.shape[0]
    static = static.reshape(vocab, layers, -1)
    # The contextual part depends only on the token id, so it needs no data.
    norm, proj = model.ple_context_norm, model.ple_context_proj
    tokens = model.token_embedding.weight.detach().float()
    normed = F.rms_norm(tokens, (tokens.shape[-1],), norm.weight.detach().float(), norm.eps)
    context = F.linear(normed, proj.weight.detach().float()).reshape(vocab, layers, -1)

    ratio = torch.linalg.vector_norm(static, dim=-1) / torch.linalg.vector_norm(context, dim=-1).clamp_min(1e-12)
    q = torch.tensor([0.1, 0.5, 0.9], device=ratio.device)
    p10, median, p90 = torch.quantile(ratio.flatten(), q).tolist()
    stats = {
        "static_rms": static.pow(2).mean().sqrt().item(),
        "context_rms": context.pow(2).mean().sqrt().item(),
        "ratio_median": median, "ratio_p10": p10, "ratio_p90": p90,
        "ratio_median_by_layer": torch.quantile(ratio, 0.5, dim=0).tolist(),
    }
    if token_counts is None:
        return stats

    counts = _checked_counts(token_counts, vocab).to(ratio.device)
    thresholds, all_masks = frequency_buckets(counts)
    masks = {name: all_masks[name] for name in BUCKET_NAMES}
    stats["unseen_tokens"] = int(all_masks["unseen"].sum())
    stats["bucket_thresholds"] = thresholds
    stats["bucket_sizes"] = {name: int(mask.sum()) for name, mask in masks.items()}
    for name, mask in masks.items():  # bucket median over its tokens and all layers
        stats[f"ratio_median_{name}"] = torch.quantile(ratio[mask].flatten(), 0.5).item() if mask.any() else None
    return stats
