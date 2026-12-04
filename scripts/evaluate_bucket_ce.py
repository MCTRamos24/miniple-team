"""Validation CE grouped by the training frequency of each TARGET token (strategy S16, P3/P5).

This only groups the same per-target losses that scripts/evaluate_loss.py averages: same frozen
validation stream, same 128 x 2048 targets, full-vocabulary CE, mean over all 262,144 targets.
It also recomputes the official number with train.evaluate() and checks the two agree.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_loss import SEQUENCES, SEQ_LEN, validation_files
from model import MiniPLE, MiniPLEConfig
from ple_decay import frequency_buckets, load_token_counts
from train import MemmapTokenLoader, autocast_context, choose_device, choose_dtype, evaluate, sha256_file
from validation_reference import TOKENIZER_SHA256

VOCAB = 32768
BUCKETS = ("rare", "medium", "frequent", "unseen")
FP32_CPU_TOLERANCE = 1e-6
ROW_CHUNK = 2048  # rows of hidden states per logits chunk: 2048 x 32768 fp32 = 256 MiB


@torch.no_grad()
def bucket_losses(model, loader, counts: torch.Tensor, sequences: int, device, dtype,
                  row_chunk: int = ROW_CHUNK) -> dict:
    """Per-target full-vocabulary CE summed (float64) per frequency bucket of the target token."""
    if sequences * loader.seq_len + 1 > len(loader.tokens):
        raise ValueError("Validation file is too short for the requested sequences")
    thresholds, masks = frequency_buckets(counts.to(torch.int64))
    bucket_of = torch.full((counts.numel(),), -1, dtype=torch.int64)
    for index, name in enumerate(BUCKETS):
        if (bucket_of[masks[name]] != -1).any():
            raise AssertionError("frequency buckets overlap")
        bucket_of[masks[name]] = index
    if (bucket_of < 0).any():
        raise AssertionError("frequency buckets do not cover the vocabulary")
    bucket_of = bucket_of.to(device)

    loss_sum = torch.zeros(len(BUCKETS), dtype=torch.float64, device=device)
    targets = torch.zeros(len(BUCKETS), dtype=torch.int64, device=device)
    nb = len(BUCKETS)
    seq_loss = torch.zeros(sequences * nb, dtype=torch.float64, device=device)  # [sequence, bucket]
    seq_targets = torch.zeros(sequences * nb, dtype=torch.int64, device=device)
    was_training = model.training
    model.eval()
    old_state = loader.state_dict()
    loader.reset(0)
    remaining = sequences
    offset = 0  # index of the first sequence of the current batch
    try:
        while remaining > 0:
            take = min(remaining, loader.batch_size)
            x, y = loader.next_batch(batch_size=take)
            with autocast_context(device, dtype):
                hidden = model._decoder(x)
                h = hidden.reshape(-1, model.cfg.d_model)
                weight = model.token_embedding.weight
                if torch.is_autocast_enabled(h.device.type):  # as _chunked_linear_cross_entropy
                    cast = torch.get_autocast_dtype(h.device.type)
                    h, weight = h.to(cast), weight.to(cast)
                flat_y = y.reshape(-1)
                for start in range(0, h.size(0), row_chunk):
                    yy = flat_y[start:start + row_chunk]
                    ce = F.cross_entropy(F.linear(h[start:start + row_chunk], weight).float(), yy,
                                         reduction="none")
                    ids = bucket_of[yy]  # bucket of the TARGET token
                    loss_sum.index_add_(0, ids, ce.double())
                    targets += torch.bincount(ids, minlength=len(BUCKETS))
                    rows = torch.arange(start, start + yy.numel(), device=device)
                    cell = (offset + rows // loader.seq_len) * nb + ids  # sequence of each row
                    seq_loss.index_add_(0, cell, ce.double())
                    seq_targets += torch.bincount(cell, minlength=sequences * nb)
            offset += take
            remaining -= take
    finally:
        loader.load_state_dict(old_state)
        model.train(was_training)

    loss_sum, targets = loss_sum.cpu().tolist(), targets.cpu().tolist()
    per_sequence = {"buckets": list(BUCKETS),
                    "loss_sum": seq_loss.reshape(sequences, nb).cpu().tolist(),
                    "targets": seq_targets.reshape(sequences, nb).cpu().tolist()}
    total_targets = sum(targets)
    report = {"bucket_thresholds": thresholds, "buckets": {}, "per_sequence": per_sequence}
    for name, s, n in zip(BUCKETS, loss_sum, targets):
        report["buckets"][name] = {"targets": n, "ce": s / n if n else None, "loss_sum": s}
    report["total"] = {"targets": total_targets, "loss_sum": sum(loss_sum),
                       "ce": sum(loss_sum) / total_targets}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--token-counts", type=Path, default=Path("analysis/token_counts_3b.npy"))
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--out", type=Path, default=Path("runs/validation_buckets.json"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    counts = load_token_counts(args.token_counts, VOCAB)  # rejected before any model work
    val_path, val_sha = validation_files(args.data_dir)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        parser.error("CPU evaluation supports --dtype auto or fp32")
    torch.set_float32_matmul_precision("high")
    # Only load instructor or self-produced checkpoints: full training states use pickle.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.vocab_size != VOCAB or cfg.max_seq_len != SEQ_LEN:
        raise ValueError("Course scoring requires vocabulary 32768 and context 2048")
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    stored_step = int(state["step"])
    del state
    model.to(device).eval()
    batch_size = min(args.batch_size, SEQUENCES)
    loader = MemmapTokenLoader(val_path, batch_size, SEQ_LEN, device, seed=1387)

    report = bucket_losses(model, loader, counts, SEQUENCES, device, dtype)
    official = evaluate(model, loader, SEQUENCES, device, dtype)
    if report["total"]["targets"] != SEQUENCES * SEQ_LEN:
        raise ValueError(f"Expected {SEQUENCES * SEQ_LEN} targets, got {report['total']['targets']}")
    if not (math.isfinite(official) and math.isfinite(report["total"]["ce"])):
        raise ValueError("Non-finite validation loss")
    diff = report["total"]["ce"] - official
    exact = device.type == "cpu" and dtype == torch.float32
    print(f"total CE {report['total']['ce']:.10f} vs train.evaluate() {official:.10f} (diff {diff:+.3e})")
    if exact and abs(diff) > FP32_CPU_TOLERANCE:
        raise AssertionError(f"bucketed total differs from train.evaluate() by {diff:.3e} > {FP32_CPU_TOLERANCE}")

    out = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "step": stored_step, "completed_steps": stored_step + 1,
        "torch_version": torch.__version__, "device": str(device), "dtype": str(dtype),
        "token_counts": str(args.token_counts), "token_counts_sha256": sha256_file(args.token_counts),
        "thresholds": report["bucket_thresholds"],
        "buckets": report["buckets"], "total": report["total"], "per_sequence": report["per_sequence"],
        "official_ce": official, "total_minus_official": diff,
        "official_check": "asserted <= 1e-6 (fp32 cpu)" if exact else "recorded only (non-fp32/cpu numerics)",
        "sequences": SEQUENCES, "sequence_length": SEQ_LEN, "batch_size": batch_size,
        "validation_sha256": val_sha, "tokenizer_sha256": TOKENIZER_SHA256,
        "loss_backend_official": cfg.loss_backend, "full_vocabulary": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
