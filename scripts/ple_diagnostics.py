"""Offline static-vs-contextual PLE norm diagnostics (CPU, weights only).

Source is either a trusted MiniPLE checkpoint (--checkpoint PATH) or a freshly
initialised, untrained model (--fresh-init [--seed N], default seed 1337) built in
train.py's order: torch.manual_seed(seed), then MiniPLE(cfg) on CPU. --fresh-init
never loads a checkpoint; its report is the step-0 reference for a trained one.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from ple_decay import ple_component_stats


def build_fresh_model(seed, cfg=None):
    """Seed, then construct on CPU, exactly as train.py does before any training step."""
    torch.manual_seed(seed)
    cfg = MiniPLEConfig() if cfg is None else cfg
    model_config = asdict(cfg)  # recorded before the inert overrides below
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False  # never run forward
    return MiniPLE(cfg), model_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--fresh-init", action="store_true",
                        help="diagnose an untrained model built in train.py's seed-then-construct order")
    parser.add_argument("--seed", type=int, default=None, help="--fresh-init seed (default 1337)")
    parser.add_argument("--token-counts", type=Path, default=None,
                        help=".npy integer array of shape (vocab,): training-stream count per token id")
    parser.add_argument("--out", type=Path, default=None, help="write JSON here instead of stdout")
    args = parser.parse_args(argv)
    if args.seed is not None and not args.fresh_init:
        parser.error("--seed is only valid with --fresh-init")

    if args.fresh_init:
        seed = 1337 if args.seed is None else args.seed
        model, model_config = build_fresh_model(seed)
        cfg = model.cfg  # the token-counts check below needs cfg.vocab_size
        report = {"checkpoint": None, "init": "fresh", "seed": seed, "model_config": model_config}
    else:
        # Only load instructor or self-produced checkpoints: full training states use pickle.
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
        cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False  # never run forward
        model = MiniPLE(cfg)
        model.load_state_dict(state["model"], strict=True)
        report = {"checkpoint": str(args.checkpoint)}
        if "step" in state:
            report["step"] = state["step"]  # as stored by save_checkpoint (evaluate_loss reports step + 1)
        report["model_config"] = state["model_config"]

    counts = None
    if args.token_counts is not None:
        array = np.load(args.token_counts)
        if array.ndim != 1 or array.shape[0] != cfg.vocab_size or array.dtype.kind not in "iu":
            raise ValueError(f"token counts must be an integer array of shape ({cfg.vocab_size},), "
                             f"got {array.dtype} {array.shape}")
        counts = torch.from_numpy(array.astype(np.int64))

    report.update(ple_component_stats(model, counts))
    write_report(report, args.out)


def write_report(report, out):
    text = json.dumps(report, indent=2) + "\n"
    if out is None:
        print(text, end="")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)


if __name__ == "__main__":
    main()
