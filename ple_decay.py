"""Decoupled weight decay on the static PLE table, plus weight-only PLE diagnostics."""
from __future__ import annotations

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


_COUNT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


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

    if token_counts.dtype not in _COUNT_DTYPES or token_counts.shape != (vocab,):
        raise ValueError(f"token_counts must be an integer tensor of shape ({vocab},)")
    counts = token_counts.to(device=ratio.device, dtype=torch.int64)
    if (counts < 0).any():
        raise ValueError("token_counts must be non-negative")
    seen = counts > 0
    stats["unseen_tokens"] = int((~seen).sum())
    if seen.any():
        # "lower" returns an actual count, so the reported thresholds are integers; since
        # counts are integers, "<= 33rd percentile" selects the same tokens as interpolating.
        lo, hi = (int(torch.quantile(counts[seen].double(), p, interpolation="lower")) for p in (0.33, 0.67))
        masks = {"rare": seen & (counts <= lo), "medium": (counts > lo) & (counts <= hi), "frequent": counts > hi}
        stats["bucket_thresholds"] = [lo, hi]
    else:
        masks = {name: seen for name in ("rare", "medium", "frequent")}
        stats["bucket_thresholds"] = [None, None]
    stats["bucket_sizes"] = {name: int(mask.sum()) for name, mask in masks.items()}
    for name, mask in masks.items():  # bucket median over its tokens and all layers
        stats[f"ratio_median_{name}"] = torch.quantile(ratio[mask].flatten(), 0.5).item() if mask.any() else None
    return stats
