"""Offline static-vs-contextual PLE norm diagnostics for a trusted MiniPLE checkpoint (CPU, weights only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from ple_decay import ple_component_stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--token-counts", type=Path, default=None,
                        help=".npy integer array of shape (vocab,): training-stream count per token id")
    parser.add_argument("--out", type=Path, default=None, help="write JSON here instead of stdout")
    args = parser.parse_args(argv)

    # Only load instructor or self-produced checkpoints: full training states use pickle.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False  # never run forward
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)

    counts = None
    if args.token_counts is not None:
        array = np.load(args.token_counts)
        if array.ndim != 1 or array.shape[0] != cfg.vocab_size or array.dtype.kind not in "iu":
            raise ValueError(f"token counts must be an integer array of shape ({cfg.vocab_size},), "
                             f"got {array.dtype} {array.shape}")
        counts = torch.from_numpy(array.astype(np.int64))

    report = {"checkpoint": str(args.checkpoint)}
    if "step" in state:
        report["step"] = state["step"]  # as stored by save_checkpoint (evaluate_loss reports step + 1)
    report["model_config"] = state["model_config"]
    report.update(ple_component_stats(model, counts))
    text = json.dumps(report, indent=2) + "\n"
    if args.out is None:
        print(text, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
